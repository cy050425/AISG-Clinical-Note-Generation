"""Generate only E3 notes at 4096 tokens; preserved E2 controls are verified and reused."""
from common_e3 import *
import argparse, gc, math, statistics, time
import numpy as np
import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

EOS_IDS = {151643, 151645}
BUDGET = 4096

def case_key(c):
    return c['split'], c['jsonl_row_index_zero_based']

def require_settings(g):
    expected = {'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0,
        'seed_per_encounter': 0, 'max_output_tokens': BUDGET, 'prefill_step_size': 512,
        'max_kv_size': None, 'kv_bits': None, 'repetition_penalty': None,
        'presence_penalty': 0.0, 'frequency_penalty': 0.0, 'extra_stop_strings': []}
    for key, value in expected.items():
        assert g[key] == value, (key, g[key], value)
    assert set(g['eos_token_ids']) == EOS_IDS

def token_metrics(ids, raw, finish_reason, budget, tags):
    assert ids and len(ids) <= budget
    assert not any(x in EOS_IDS for x in ids[:-1]), 'EOS occurred before terminal token'
    eos = finish_reason == 'stop' and ids[-1] in EOS_IDS
    assert eos or (finish_reason == 'length' and len(ids) == budget and ids[-1] not in EOS_IDS), 'Unexpected stopping condition'
    content = ids[:-1] if eos else ids
    grams = [tuple(content[i:i + 4]) for i in range(max(0, len(content) - 3))]
    return {'EOS': eos, 'empty': not raw.strip(), 'short_under4tokens': len(content) < 4,
        'output_tokens': len(ids), 'finish_reason': finish_reason, 'terminal_token_id': ids[-1],
        'rep4': 1 - len(set(grams)) / len(grams) if grams else 0.0,
        'unique_token_ratio': len(set(content)) / len(content) if content else 0.0,
        'unexpected_tags': {tag: raw.count(tag) for tag in tags}}

def verified_baselines(cases, g, tags):
    manifest = read(H / 'baseline_generation_manifest.json')
    assert manifest['passed'] is True and len(manifest['cases']) == 23
    expected = {case_key(c): c for c in cases}
    assert len(expected) == 23
    seen, rows = set(), []
    baseline_sha = plan()['baseline']['adapter_sha256']
    for entry in manifest['cases']:
        key = case_key(entry)
        assert key in expected and key not in seen
        seen.add(key)
        c = expected[key]
        assert entry['prompt_sha256'] == c['prompt_sha256']
        assert entry['input_ids'] == c['input_ids']
        assert entry['settings'] == g and entry['adapter_sha256'] == baseline_sha
        artifacts = {}
        for artifact in entry['artifacts']:
            path = Path(artifact['path'])
            assert path.name not in artifacts
            assert sha(path) == artifact['sha256'], f'Changed baseline artifact: {path}'
            artifacts[path.name] = path
        assert {'request.json', 'result.json', 'raw_output.txt', 'tokens.jsonl'} <= artifacts.keys()
        request, result = read(artifacts['request.json']), read(artifacts['result.json'])
        assert result == entry['result']
        assert request['settings'] == g and request['budget'] == BUDGET
        assert request['arm'] == 'E2_fixed134' and request['adapter_sha256'] == baseline_sha
        assert request['case']['prompt'] == c['prompt']
        assert request['case']['input_ids'] == c['input_ids']
        assert request['case']['prompt_sha256'] == c['prompt_sha256']
        assert case_key(request['case']) == key and case_key(result) == key
        assert result['arm'] == 'E2_fixed134' and result['budget'] == BUDGET
        tokens = [json.loads(line) for line in artifacts['tokens.jsonl'].read_text().splitlines()]
        assert tokens and all(x['finish_reason'] is None for x in tokens[:-1])
        ids = [x['id'] for x in tokens]
        raw = artifacts['raw_output.txt'].read_text()
        calculated = token_metrics(ids, raw, tokens[-1]['finish_reason'], BUDGET, tags)
        assert all(result[k] == v for k, v in calculated.items()), ('Baseline metric mismatch', key)
        assert result['raw_sha256'] == sha(artifacts['raw_output.txt'])
        rows.append(result)
    assert seen == expected.keys()
    threshold = float(manifest['E1_validation_rep4_median'])
    assert math.isfinite(threshold) and 0 <= threshold <= 1
    return rows, threshold

def finite_logits(tokens, logits):
    # The installed MLX generation API calls processors outside mx.compile,
    # before sampling. The identity return preserves the greedy decoding rule.
    assert bool(mx.all(mx.isfinite(logits)).item()), 'Nonfinite generation logits'
    return logits

def summarize(rows, e1_threshold):
    assert len(rows) == 23 and len({case_key(x) for x in rows}) == 23
    valid = [x for x in rows if x['split'] == 'valid']
    train = [x for x in rows if x['split'] == 'train']
    assert len(valid) == 20 and len(train) == 3
    median = statistics.median(x['rep4'] for x in valid)
    return {'cases': 23, 'EOS_count': sum(x['EOS'] for x in rows),
        'length_count': sum(x['finish_reason'] == 'length' for x in rows),
        'empty_count': sum(x['empty'] for x in rows),
        'short_under4tokens_count': sum(x['short_under4tokens'] for x in rows),
        'unexpected_tag_case_count': sum(any(x['unexpected_tags'].values()) for x in rows),
        'valid20_median_rep4': median,
        'train3_median_rep4': statistics.median(x['rep4'] for x in train),
        'engineering_gates': {
            'all23_EOS_nonempty_at4096': all(x['EOS'] and not x['empty'] for x in rows),
            'all23_at_least4_content_tokens': all(not x['short_under4tokens'] for x in rows),
            'zero_unexpected_tags': all(not any(x['unexpected_tags'].values()) for x in rows),
            'valid20_median_rep4_not_higher_than_historical_E1': median <= e1_threshold}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate-validation', action='store_true')
    args = parser.parse_args()
    if not args.generate_validation:
        parser.error('Explicit --generate-validation required.')
    require_preflight()
    selection = read(H / 'evaluation/selection.json')
    expected = read(H / 'training_completed.json')['checkpoints']
    p = plan()
    g = p['generation']['generation_parameters']
    require_settings(g)
    tags = p['metrics']['unexpected_tags']
    assert set(tags) == {'<tool_call>', '</tool_call>', '<think>', '</think>'}
    tok = tokenizer()
    train_set, valid_set = datasets(tok)
    ds = {'train': train_set, 'valid': valid_set}
    cases = read(H / 'case_manifest.json')['cases']
    assert len(cases) == 23
    assert sorted(c['jsonl_row_index_zero_based'] for c in cases if c['split'] == 'train') == [3, 20, 62]
    assert sorted(c['jsonl_row_index_zero_based'] for c in cases if c['split'] == 'valid') == list(range(20))
    for c in cases:
        assert c['split'] in ds
        prompt = ds[c['split']][c['jsonl_row_index_zero_based']]['prompt']
        assert hashlib.sha256(prompt.encode()).hexdigest() == c['prompt_sha256']
        c['prompt'] = prompt
        c['input_ids'] = tok.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                add_generation_prompt=True, return_dict=False)
        assert len(c['input_ids']) + BUDGET <= 16384, 'Input/context overflow; truncation prohibited'
    controls, e1_threshold = verified_baselines(cases, g, tags)
    adapters = {'E3_fixed134': H / 'evaluation/step_0000134'}
    assert selection['selected']['arm'] == 'E3' and selection['selected']['step'] in (67, 134, 201)
    if selection['selected']['step'] != 134:
        adapters['E3_selected'] = Path(selection['selected_adapter_path'])
    adapter_hashes = {'E3_fixed134': expected['134']['sha256']}
    if 'E3_selected' in adapters:
        adapter_hashes['E3_selected'] = selection['selected']['adapter_sha256']
        assert adapter_hashes['E3_selected'] == expected[str(selection['selected']['step'])]['sha256']
    for arm, path in adapters.items():
        assert sha(path / 'adapters.safetensors') == adapter_hashes[arm]
    out = H / 'generation'
    out.mkdir()
    rows = []
    scheduled = [(arm, c) for arm in adapters for c in cases]
    attempted = []
    def attempt(model, active_tok, arm, c):
        key = f"{c['split']}_{c['jsonl_row_index_zero_based']:03d}_{arm}_{BUDGET}"
        folder = out / key
        folder.mkdir()
        assert active_tok.apply_chat_template([{'role': 'user', 'content': c['prompt']}],
                    add_generation_prompt=True, return_dict=False) == c['input_ids']
        assert set(active_tok.eos_token_ids) == EOS_IDS
        np.random.seed(0)
        mx.random.seed(0)
        ids, parts, last = [], [], None
        start = time.perf_counter()
        dump(folder / 'request.json', {'case': c, 'arm': arm, 'budget': BUDGET,
             'adapter_sha256': adapter_hashes[arm], 'settings': g,
             'retries': 0, 'input_truncated': False, 'finite_logits_guard': True})
        try:
            with (folder / 'raw_output.txt').open('x', encoding='utf-8') as f, \
                    (folder / 'tokens.jsonl').open('x', encoding='utf-8') as tf:
                for x in stream_generate(model, active_tok, prompt=c['input_ids'], max_tokens=BUDGET,
                        sampler=make_sampler(temp=g['temperature'], top_p=g['top_p'],
                            top_k=g['top_k'], min_p=g['min_p']),
                        logits_processors=[finite_logits], prefill_step_size=g['prefill_step_size'],
                        max_kv_size=None):
                    assert x.prompt_tokens == len(c['input_ids'])
                    ids.append(int(x.token))
                    parts.append(x.text)
                    f.write(x.text)
                    f.flush()
                    tf.write(json.dumps({'id': int(x.token), 'finish_reason': x.finish_reason}) + '\n')
                    tf.flush()
                    assert len(ids) == x.generation_tokens
                    last = x
            assert last is not None
            raw = ''.join(parts)
            metrics = token_metrics(ids, raw, last.finish_reason, BUDGET, tags)
            row = {k: c[k] for k in ('split', 'jsonl_row_index_zero_based', 'encounter_id', 'E1_anchor_case')}
            row.update({'arm': arm, 'budget': BUDGET, **metrics,
                'seconds': time.perf_counter() - start, 'raw_sha256': sha(folder / 'raw_output.txt'),
                'tokens_sha256': sha(folder / 'tokens.jsonl'), 'retry_count': 0,
                'source_prompt_sha256': c['prompt_sha256'], 'input_truncated': False})
            dump(folder / 'result.json', row)
            rows.append(row)
            event('E3_generation_case_completed', **row)
            mx.clear_cache()
            return row
        except BaseException as exc:
            dump(folder / 'error.json', {'error': repr(exc), 'saved_token_count': len(ids),
                 'automatic_retry': False, 'timestamp': now()})
            raise
    event('E3_generation_started', scheduled_attempts=len(scheduled), baseline_reused=23, retries=0)
    try:
        for arm, path in adapters.items():
            model, active_tok = load_arm(path)
            model.eval()
            try:
                for c in cases:
                    attempted.append({'arm': arm, 'split': c['split'],
                        'jsonl_row_index_zero_based': c['jsonl_row_index_zero_based']})
                    attempt(model, active_tok, arm, c)
            finally:
                del model, active_tok
                gc.collect()
                mx.clear_cache()
        verify_sources()
    except BaseException as exc:
        dump(out / 'all_attempts.json', rows)
        dump(out / 'completion_status.json', {'halted': True, 'error': repr(exc),
            'scheduled_attempts': len(scheduled), 'attempted': attempted,
            'completed_attempts': len(rows), 'retries': 0, 'test1_used': False})
        raise
    assert len(rows) == len(scheduled) and len(rows) in (23, 46)
    summaries = {'E2_fixed134_reused': summarize(controls, e1_threshold)}
    comparisons = []
    control_lookup = {case_key(x): x for x in controls}
    for arm in adapters:
        arm_rows = [x for x in rows if x['arm'] == arm]
        summaries[arm] = summarize(arm_rows, e1_threshold)
        summaries[arm]['valid20_median_rep4_not_higher_than_E2'] = (
            summaries[arm]['valid20_median_rep4'] <= summaries['E2_fixed134_reused']['valid20_median_rep4'])
        for row in arm_rows:
            control = control_lookup[case_key(row)]
            comparisons.append({'arm': arm, 'split': row['split'],
                'jsonl_row_index_zero_based': row['jsonl_row_index_zero_based'],
                'rep4_delta_E3_minus_E2': row['rep4'] - control['rep4'],
                'E3_EOS': row['EOS'], 'E2_EOS': control['EOS'],
                'E3_empty': row['empty'], 'E2_empty': control['empty']})
    dump(out / 'all_attempts.json', rows)
    dump(out / 'paired_comparisons.json', comparisons)
    dump(out / 'completion_status.json', {'halted': False, 'scheduled_attempts': len(scheduled),
        'total_attempts': len(rows), 'baseline_reused_cases': 23, 'retries': 0,
        'primary_arm': 'E3_fixed134', 'secondary_arm': 'E3_selected' if 'E3_selected' in adapters else None,
        'historical_E1_valid20_median_rep4_threshold': e1_threshold, 'summaries': summaries,
        'test1_used': False, 'clinical_evaluation': False,
        'data_status': 'exposed development Validation20 and Train3; no independent test claim',
        'checkpoint_reselection_from_generation': False})
    event('E3_generation_completed', total_attempts=len(rows), retries=0)

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            event('E3_generation_error', error=repr(exc), automatic_retry=False)
        raise
