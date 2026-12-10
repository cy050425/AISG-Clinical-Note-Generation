"""Read completed D3-A/D3-B only. Join reference-end EOS choice with free-generation EOS.
No model imports, new generation, training, Test1 access, or existing-artifact writes.
Run only after D3-B completion: python summarize_crossstage.py --summarize-complete
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

RUN = Path(__file__).resolve().parent
D3A = RUN.parent / 'D3A_EOS_prefix_diagnostics_20261121_004012'
MODELS = ['Base', 'E1-134', 'E2-67', 'E2-134', 'E2-201']
EOS_IDS = {151643, 151645}
SOURCE_HASHES = {}

def read_bytes(path):
    path = Path(path).resolve()
    assert 'test1' not in str(path).lower()
    assert path.is_relative_to(RUN) or path.is_relative_to(D3A)
    value = path.read_bytes()
    SOURCE_HASHES[str(path)] = hashlib.sha256(value).hexdigest()
    return value

def read_json(path):
    return json.loads(read_bytes(path))

def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()

def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summarize-complete', action='store_true')
    args = parser.parse_args()
    assert args.summarize_complete, 'Explicit completed-run summary flag required.'
    outputs = [RUN / n for n in [
        'D3B_crossstage_case_join.csv',
        'D3B_crossstage_referenceEOS_vs_generationEOS.csv',
        'D3B_crossstage_summary.json',
    ]]
    assert all(not p.exists() for p in outputs), 'Outputs exist; never overwrite.'
    bdone = read_json(RUN / 'completion.json')
    adone = read_json(D3A / 'completion.json')
    assert bdone['status'] == adone['status'] == 'complete'
    assert bdone['new_attempts'] == 69 and bdone['reused_attempts'] == 46
    assert bdone['retry_attempts'] == bdone['optimizer_updates'] == 0
    assert adone['reference_scores'] == 115 and adone['prefix_scores'] == 120
    preservation = read_json(RUN / 'final_preservation.json')
    assert preservation['all_unchanged'] and not preservation['changed']
    assert not preservation['blocked_accesses']
    refs = [json.loads(line) for line in read_bytes(D3A / 'reference_scores.jsonl').splitlines() if line.strip()]
    gens = read_json(RUN / 'all_model_results.json')
    inputs = read_json(D3A / 'inputs_manifest.json')
    assert len(refs) == len(gens) == 115
    assert {x['model'] for x in refs} == {x['model'] for x in gens} == set(MODELS)
    refmap = {(x['model'], x['encounter_id']): x for x in refs}
    genmap = {(x['model'], x['encounter_id']): x for x in gens}
    assert len(refmap) == len(genmap) == 115 and refmap.keys() == genmap.keys()
    frozen = {x['encounter_id']: x for x in inputs['reference_cases']}
    assert len(frozen) == 23
    joined = []
    for model in MODELS:
        for cid in sorted(frozen):
            ref = refmap[(model, cid)]
            gen = genmap[(model, cid)]
            frozen_ref = frozen[cid]
            assert ref['split'] == gen['split'] == frozen_ref['split']
            assert ref['serialization_sha256'] == token_hash(frozen_ref['ids'])
            prompt_hash = token_hash(frozen_ref['ids'][:frozen_ref['offset']])
            assert gen['input_ids_sha256'] == prompt_hash
            greedy = ref['terminal']['historical_greedy_id'] in EOS_IDS
            assert greedy == ref['terminal']['historical_greedy_is_EOS']
            assert isinstance(gen['EOS'], bool)
            assert gen['finish_reason'] in ['stop', 'length']
            assert gen['EOS'] == (gen['finish_reason'] == 'stop')
            assert (gen['terminal_token_id'] in EOS_IDS) == gen['EOS']
            if not gen['EOS']:
                assert gen['output_tokens'] == 4096
            joined.append({
                'model': model,
                'encounter_id': cid,
                'split': ref['split'],
                'reference_terminal_historical_greedy_EOS': greedy,
                'reference_terminal_EOS_probability': ref['terminal']['target_probability'],
                'reference_terminal_joint_EOS_probability': ref['terminal']['joint_EOS_probability'],
                'reference_terminal_EOS_NLL_fp32': ref['terminal']['target_NLL_fp32'],
                'reference_terminal_target_rank': ref['terminal']['target_rank'],
                'free_generation_EOS_at4096': gen['EOS'],
                'free_generation_finish_reason': gen['finish_reason'],
                'free_generation_output_tokens': gen['output_tokens'],
                'free_generation_empty': gen['empty'],
                'free_generation_short_under4tokens': gen['short_under4tokens'],
                'free_generation_rep4': gen['rep4'],
                'generation_origin': gen['origin'],
                'input_token_ids_sha256': prompt_hash,
            })
    counts = []
    detailed = []
    for model in MODELS:
        for split, expected in [('valid', 20), ('train', 3)]:
            selected = [x for x in joined if x['model'] == model and x['split'] == split]
            assert len(selected) == expected
            cells = {}
            for reference_choice in [True, False]:
                for generation_eos in [True, False]:
                    key = f"reference_{'EOS' if reference_choice else 'nonEOS'}_generation_{'EOS' if generation_eos else 'length'}"
                    cells[key] = [x['encounter_id'] for x in selected if x['reference_terminal_historical_greedy_EOS'] == reference_choice and x['free_generation_EOS_at4096'] == generation_eos]
            assert sum(map(len, cells.values())) == expected
            row = {'model': model, 'split': split, 'n_cases': expected,
                   **{k + '_count': len(v) for k, v in cells.items()},
                   'reference_greedy_EOS_count': sum(x['reference_terminal_historical_greedy_EOS'] for x in selected),
                   'free_generation_EOS_count': sum(x['free_generation_EOS_at4096'] for x in selected),
                   'generation_empty_count': sum(x['free_generation_empty'] for x in selected),
                   'generation_under4_count': sum(x['free_generation_short_under4tokens'] for x in selected)}
            counts.append(row)
            detailed.append({**row, 'cell_encounter_ids': cells})
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in SOURCE_HASHES.items())
    assert unchanged, 'Source changed while summarizing.'
    summary = {
        'created_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
        'join_key': ['model', 'encounter_id'],
        'verified_same_split_and_prompt_token_hash': True,
        'reference_rows': 115,
        'generation_rows': 115,
        'case_join_rows': len(joined),
        'group_rows': len(counts),
        'definitions': {
            'reference_EOS': 'At the exact end of the fixed human-reference note under teacher forcing, native-dtype historical greedy selects either allowed EOS ID. This is not an observed free-generation stopping event.',
            'generation_EOS': 'Observed finish_reason=stop and terminal token in allowed EOS IDs within the4096 returned-token budget. Empty/under4 outputs are reported separately; EOS alone is not clinical completeness.',
            'reference_nonEOS': 'At that particular human-reference boundary, native greedy chooses a non-EOS continuation. It does not imply inability to stop on a model-generated note.',
            'rank': 'Use actual historical greedy ID, not rank1, since ties may receive rank1 without being selected.',
            'comparison': 'Descriptive paired cross-tabulation only, with Validation20 primary and Train3 separate. No sensitivity, causal inference, or clinical-performance interpretation.',
            'origin': 'Base/E2-67/E2-201 are new first attempts; E1-134/E2-134 are exactly validated historical first attempts.'
        },
        'two_by_two_counts': detailed,
        'source_sha256': SOURCE_HASHES,
        'sources_unchanged_after_summary_reads': unchanged,
        'new_generation_or_training': False,
    }
    write_csv(outputs[0], joined)
    write_csv(outputs[1], counts)
    with outputs[2].open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'created': [str(p) for p in outputs], 'case_rows': len(joined), 'group_rows': len(counts), 'sources_unchanged': unchanged}, ensure_ascii=False))

if __name__ == '__main__':
    main()
