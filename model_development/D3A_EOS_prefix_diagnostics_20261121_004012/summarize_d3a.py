"""Summarize completed D3-A only. Standard-library reads, exclusive new outputs, no model code."""
import csv
import hashlib
import io
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

RUN = Path(__file__).resolve().parent
MODELS = ('Base', 'E1-134', 'E2-67', 'E2-134', 'E2-201')
SPLITS = ('valid', 'train')
EOS = (151643, 151645)
OUTPUTS = (
    'D3A_reference_case_metrics.csv',
    'D3A_reference_group_summary.csv',
    'D3A_premature_EOS_group_summary.csv',
    'D3A_reference_paired_E2_minus_E1.csv',
    'D3A_reference_paired_summary.csv',
    'D3A_prefix_case_metrics.csv',
    'D3A_prefix_group_summary.csv',
    'D3A_prefix_paired_E2_minus_E1.csv',
    'D3A_prefix_paired_summary.csv',
    'D3A_summary.json',
    'D3A_summary_manifest.json',
)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def checked_float(value):
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    assert math.isfinite(value)
    return float(value)


def describe(values, prefix):
    values = [checked_float(v) for v in values]
    assert values
    return {prefix + '_mean': statistics.mean(values),
            prefix + '_median': statistics.median(values),
            prefix + '_min': min(values), prefix + '_max': max(values)}


def change_summary(rows, key, lower_is_better=None):
    values = [r[key] for r in rows]
    out = {'metric': key, 'n_pairs': len(values), **describe(values, 'delta'),
           'increased': sum(v > 0 for v in values),
           'decreased': sum(v < 0 for v in values),
           'unchanged': sum(v == 0 for v in values)}
    if lower_is_better is not None:
        out.update(lower_is_better=lower_is_better,
                   improved=out['decreased'] if lower_is_better else out['increased'],
                   worsened=out['increased'] if lower_is_better else out['decreased'])
    return out


SCORE_KEYS = (
    'target_probability', 'target_NLL_fp32', 'target_rank',
    'joint_EOS_probability', 'joint_EOS_NLL',
    'EOS151643_probability', 'EOS151645_probability',
    'EOS151643_rank', 'EOS151645_rank',
    'best_nonEOS_minus_best_EOS_logit',
    'top1_minus_top2_logit', 'raw_top1_probability', 'entropy_nats',
)


def check_score(score):
    for key in SCORE_KEYS:
        checked_float(score[key])
    for key in ('target_probability', 'joint_EOS_probability',
                'EOS151643_probability', 'EOS151645_probability', 'raw_top1_probability'):
        assert 0 <= score[key] <= 1.00001
    assert abs(score['joint_EOS_probability'] - score['EOS151643_probability']
               - score['EOS151645_probability']) <= 1e-5
    assert score['historical_greedy_is_EOS'] == (score['historical_greedy_id'] in EOS)
    assert score['target_rank'] >= 1


def summarize_scores(rows, score_getter):
    scores = [score_getter(r) for r in rows]
    out = {'n_positions': len(scores),
           'greedy_EOS_count': sum(s['historical_greedy_is_EOS'] for s in scores),
           'target_greedy_count': sum(s['historical_greedy_id'] == s['target_id'] for s in scores)}
    for key in SCORE_KEYS:
        out.update(describe([s[key] for s in scores], key))
    return out


def main():
    # Refuse partial runs before reading result JSONL files.
    completion_bytes = (RUN / 'completion.json').read_bytes()
    completion = json.loads(completion_bytes)
    assert completion['status'] == 'complete'
    assert completion['reference_scores'] == 115 and completion['prefix_scores'] == 120
    assert completion['E2_134_replay_matches'] == 24
    assert completion['all5_validation_losses_reproduced'] is True
    assert completion['new_notes'] == 0 and completion['optimizer_updates'] == 0
    assert completion['Test1_opened'] is False and completion['stage2_started'] is False
    source_bytes = {'completion.json': completion_bytes}
    for name in ('inputs_manifest.json', 'reference_scores.jsonl', 'prefix_scores.jsonl',
                 'final_preservation.json'):
        source_bytes[name] = (RUN / name).read_bytes()
    inp = json.loads(source_bytes['inputs_manifest.json'])
    refs = [json.loads(line) for line in source_bytes['reference_scores.jsonl'].splitlines() if line.strip()]
    prefixes = [json.loads(line) for line in source_bytes['prefix_scores.jsonl'].splitlines() if line.strip()]
    preservation = json.loads(source_bytes['final_preservation.json'])
    assert preservation['all_unchanged'] is True and not preservation['blocked_accesses']
    assert preservation['Test1_opened'] is False
    assert inp['expected_reference_rows'] == len(refs) == 115
    assert inp['expected_prefix_rows'] == len(prefixes) == 120
    assert {m['label'] for m in inp['models']} == set(MODELS)
    input_refs = {r['encounter_id']: r for r in inp['reference_cases']}
    input_replays = {r['encounter_id']: r for r in inp['replay_cases']}
    assert len(input_refs) == 23 and len(input_replays) == 8
    assert sum(r['split'] == 'valid' for r in input_refs.values()) == 20
    assert sum(r['split'] == 'train' for r in input_refs.values()) == 3
    ref_index = {(r['model'], r['encounter_id']): r for r in refs}
    prefix_index = {(r['model'], r['encounter_id'], r['prefix_length']): r for r in prefixes}
    assert len(ref_index) == 115 and len(prefix_index) == 120
    assert set(ref_index) == {(m, c) for m in MODELS for c in input_refs}
    expected_prefix_keys = {(m, c, k) for m in MODELS for c, r in input_replays.items() for k in r['positions']}
    assert set(prefix_index) == expected_prefix_keys
    for r in refs:
        original = input_refs[r['encounter_id']]
        for key in ('split', 'serialization_sha256', 'supervised_tokens', 'body_tokens', 'suffix_tokens'):
            assert r[key] == original[key], (r['model'], r['encounter_id'], key)
        assert r['supervised_tokens'] == r['body_tokens'] + 1 + r['suffix_tokens']
        assert r['body_tokens'] > 0
        for key in ('total_NLL_sum_native', 'body_NLL_sum_native', 'body_NLL_mean_native',
                    'terminal_EOS_NLL_native', 'suffix_NLL_sum_native'):
            checked_float(r[key])
        assert abs(r['total_NLL_sum_native'] - r['body_NLL_sum_native']
                   - r['terminal_EOS_NLL_native'] - r['suffix_NLL_sum_native']) < 0.001
        assert abs(r['body_NLL_mean_native'] - r['body_NLL_sum_native'] / r['body_tokens']) < 1e-10
        assert r['terminal']['target_id'] == 151645
        check_score(r['terminal'])
        assert len(r['premature_positions']) == 3
        assert {q['fraction'] for q in r['premature_positions']} == {0.25, 0.5, 0.75}
        for q in r['premature_positions']:
            j = original['offset'] + math.floor(q['fraction'] * original['body_tokens'])
            assert q['sequence_target_index'] == j
            assert original['offset'] <= j < original['terminal_EOS_index']
            assert q['target_id'] == original['ids'][j]
            check_score(q)
    for r in prefixes:
        original = input_replays[r['encounter_id']]
        k = r['prefix_length']
        assert r['split'] == original['split'] and r['group'] == original['group']
        assert r['position_label'] == original['position_labels'][original['positions'].index(k)]
        assert r['exact_context_sha256'] == original['context_hashes'][str(k)]
        assert r['target_id'] == original['generated_ids'][k]
        assert r['matches_saved_greedy'] == (r['historical_greedy_id'] == r['target_id'])
        if r['model'] == 'E2-134':
            assert r['matches_saved_greedy']
        check_score(r)

    reference_case_rows, reference_groups, premature_groups = [], [], []
    for r in refs:
        reference_case_rows.append({k: v for k, v in r.items() if k not in ('terminal', 'premature_positions')}
                                   | {'terminal_' + k: v for k, v in r['terminal'].items()})
    for model in MODELS:
        for split in SPLITS:
            rows = [r for r in refs if r['model'] == model and r['split'] == split]
            assert len(rows) == (20 if split == 'valid' else 3)
            body_n = sum(r['body_tokens'] for r in rows)
            total_n = sum(r['supervised_tokens'] for r in rows)
            if split == 'valid':
                assert total_n == 12419
            group = {'model': model, 'split': split, 'n_cases': len(rows),
                     'body_tokens': body_n, 'supervised_tokens': total_n,
                     'body_NLL_tokenweighted_native': sum(r['body_NLL_sum_native'] for r in rows) / body_n,
                     'total_NLL_tokenweighted_native': sum(r['total_NLL_sum_native'] for r in rows) / total_n,
                     **describe([r['body_NLL_mean_native'] for r in rows], 'body_NLL_encounter'),
                     **describe([r['terminal_EOS_NLL_native'] for r in rows], 'terminal_EOS_NLL_native'),
                     **summarize_scores(rows, lambda r: r['terminal'])}
            reference_groups.append(group)
            for fraction in (0.25, 0.5, 0.75):
                points = [next(q for q in r['premature_positions'] if q['fraction'] == fraction) for r in rows]
                premature_groups.append({'model': model, 'split': split, 'fraction': fraction,
                                         **summarize_scores(points, lambda r: r)})

    reference_pairs = []
    delta_specs = {
        'body_NLL_mean_native': True, 'terminal_EOS_NLL_native': True,
        'target_NLL_fp32': True, 'target_probability': False,
        'joint_EOS_NLL': True, 'joint_EOS_probability': False,
        'best_nonEOS_minus_best_EOS_logit': True, 'target_rank': True,
    }
    for cid, original in sorted(input_refs.items()):
        a, b = ref_index[('E1-134', cid)], ref_index[('E2-134', cid)]
        row = {'encounter_id': cid, 'split': original['split'],
               'serialization_sha256': original['serialization_sha256']}
        for key in delta_specs:
            av = a[key] if key in a else a['terminal'][key]
            bv = b[key] if key in b else b['terminal'][key]
            row.update({key + '_E1': av, key + '_E2': bv, 'delta_' + key: bv - av})
        row.update(E1_greedy_EOS=a['terminal']['historical_greedy_is_EOS'],
                   E2_greedy_EOS=b['terminal']['historical_greedy_is_EOS'])
        reference_pairs.append(row)
    reference_pair_summaries = []
    for split in SPLITS:
        rows = [r for r in reference_pairs if r['split'] == split]
        for key, direction in delta_specs.items():
            reference_pair_summaries.append({'split': split,
                **change_summary(rows, 'delta_' + key, lower_is_better=direction)})

    prefix_groups = []
    for model in MODELS:
        for group in ('failure', 'control'):
            for split in ('all_selected', *SPLITS):
                rows = [r for r in prefixes if r['model'] == model and r['group'] == group
                        and (split == 'all_selected' or r['split'] == split)]
                for stage in sorted({r['position_label'] for r in rows}):
                    selected = [r for r in rows if r['position_label'] == stage]
                    prefix_groups.append({'model': model, 'group': group, 'split': split,
                        'position_label': stage, 'n_cases': len(selected),
                        'saved_next_argmax_match_count': sum(r['matches_saved_greedy'] for r in selected),
                        **summarize_scores(selected, lambda r: r)})
    prefix_pairs = []
    prefix_delta_metrics = ('target_probability', 'target_NLL_fp32', 'target_rank',
        'joint_EOS_probability', 'joint_EOS_NLL', 'best_nonEOS_minus_best_EOS_logit',
        'entropy_nats', 'top1_minus_top2_logit')
    for cid, original in sorted(input_replays.items()):
        for k in original['positions']:
            a, b = prefix_index[('E1-134', cid, k)], prefix_index[('E2-134', cid, k)]
            assert a['exact_context_sha256'] == b['exact_context_sha256']
            row = {'encounter_id': cid, 'split': original['split'], 'group': original['group'],
                   'prefix_length': k, 'position_label': a['position_label'],
                   'exact_context_sha256': a['exact_context_sha256'], 'saved_next_token': a['target_id'],
                   'E1_saved_next_argmax_match': a['matches_saved_greedy'],
                   'E2_saved_next_argmax_match': b['matches_saved_greedy'],
                   'E1_greedy_EOS': a['historical_greedy_is_EOS'],
                   'E2_greedy_EOS': b['historical_greedy_is_EOS']}
            for key in prefix_delta_metrics:
                row.update({key + '_E1': a[key], key + '_E2': b[key], 'delta_' + key: b[key] - a[key]})
            prefix_pairs.append(row)
    prefix_pair_summaries = []
    for group in ('failure', 'control'):
        for split in ('all_selected', *SPLITS):
            rows = [r for r in prefix_pairs if r['group'] == group
                    and (split == 'all_selected' or r['split'] == split)]
            for stage in sorted({r['position_label'] for r in rows}):
                selected = [r for r in rows if r['position_label'] == stage]
                for key in prefix_delta_metrics:
                    prefix_pair_summaries.append({'group': group, 'split': split,
                        'position_label': stage, **change_summary(selected, 'delta_' + key)})

    csv_rows = {
        OUTPUTS[0]: reference_case_rows, OUTPUTS[1]: reference_groups,
        OUTPUTS[2]: premature_groups, OUTPUTS[3]: reference_pairs,
        OUTPUTS[4]: reference_pair_summaries, OUTPUTS[5]: prefixes,
        OUTPUTS[6]: prefix_groups, OUTPUTS[7]: prefix_pairs,
        OUTPUTS[8]: prefix_pair_summaries,
    }
    sources = {name: {'sha256': sha_bytes(data), 'bytes': len(data)} for name, data in source_bytes.items()}
    summary = {
        'stage': 'D3-A only', 'created_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
        'validation': {'reference_rows': 115, 'prefix_rows': 120, 'models': list(MODELS),
            'reference_cases_per_model': {'valid': 20, 'train': 3},
            'prefixes_per_model': 24, 'E2_134_saved_next_argmax_matches': 24,
            'source_preservation_passed': True, 'all_unique_keys_complete': True},
        'definitions': {
            'body_NLL': 'Reference assistant content before terminal EOS; excludes terminal EOS and structural suffix newline.',
            'native_vs_fp32': 'Native CE reproduces archived loss; fp32 log-softmax provides diagnostic probabilities/NLL. They are reported separately.',
            'delta': 'E2-134 minus E1-134 on exactly paired reference/prefix inputs; probability delta is 0..1 units, not percentage points.',
            'EOS_margin': 'max(non-EOS logit) minus max(allowed EOS logits); positive means the best non-EOS exceeds both EOS logits.',
            'prefix_matches': 'Agreement with saved E2 next token; not correctness or clinical accuracy. Lower or higher values are not labelled improvement.',
            'reference_improvement': 'Directional metric change under teacher forcing only; not a clinical or free-running improvement claim.',
            'rank': 'One plus count of strictly greater logits; ties can have rank 1 without historical greedy selection.',
            'all_selected': 'Descriptive outcome-selected probe aggregation only; Train/Validation splits are also reported separately.',
            'equality': 'Increased/decreased/unchanged use exact stored numeric comparisons; no significance threshold.',
        },
        'reference_group_summary': reference_groups,
        'reference_E2_minus_E1_summary': reference_pair_summaries,
        'premature_EOS_group_summary': premature_groups,
        'prefix_group_summary': prefix_groups,
        'prefix_E2_minus_E1_summary': prefix_pair_summaries,
        'source_files': sources, 'csv_row_counts': {name: len(rows) for name, rows in csv_rows.items()},
        'new_generated_notes': 0, 'optimizer_updates': 0, 'stage2_started': False,
    }
    # Render all outputs in memory and validate numeric JSON before writing any file.
    payloads = {}
    for name, rows in csv_rows.items():
        assert rows
        fields = list(dict.fromkeys(key for row in rows for key in row))
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
        payloads[name] = stream.getvalue().encode('utf-8')
    payloads['D3A_summary.json'] = (json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    for name, data in source_bytes.items():
        assert (RUN / name).read_bytes() == data, 'Source changed during summarization: ' + name
    assert not any((RUN / name).exists() for name in OUTPUTS), 'Refuse to overwrite any prior summary output'
    manifest = {'created_at': summary['created_at'], 'summarizer_sha256': sha_bytes(Path(__file__).read_bytes()),
                'sources': sources,
                'outputs': {name: {'sha256': sha_bytes(data), 'bytes': len(data)} for name, data in payloads.items()},
                'write_policy': 'Exclusive-create new files in this run only; input artifacts unchanged.'}
    payloads['D3A_summary_manifest.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    assert set(payloads) == set(OUTPUTS)
    for name in OUTPUTS:
        with (RUN / name).open('xb') as handle:
            handle.write(payloads[name])
    print(json.dumps({'status': 'summary_complete', 'new_files': len(payloads),
                      'reference_rows': len(refs), 'prefix_rows': len(prefixes)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
