"""Verify a completed E3 run and write new descriptive reports; never load a model.

The 13 frozen execution files are read-only inputs. Output is exclusive to a new
analysis/ directory. A partial, altered, missing, duplicate, or unexpected attempt
is an error. This module imports only the standard-library common helper module.
"""
from common_e3 import H, R, now, config, plan, require_preflight, verify_sources, code_hashes, sha
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path

EOS = {151643, 151645}
TAGS = ('<tool_call>', '</tool_call>', '<think>', '</think>')
SOURCES = {}


def source_bytes(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    key = str(path)
    if key in SOURCES:
        assert SOURCES[key]['sha256'] == digest, ('Source changed while reading', key)
    SOURCES[key] = {'sha256': digest, 'bytes': len(data)}
    return data


def read_json(path):
    return json.loads(source_bytes(path))


def verify_hash(path, expected):
    # Stream large weight files rather than retaining multi-GB byte strings.
    path = Path(path).resolve()
    digest = sha(path)
    assert digest == expected, ('SHA mismatch', str(path))
    metadata = {'sha256': digest, 'bytes': path.stat().st_size}
    if str(path) in SOURCES:
        assert SOURCES[str(path)] == metadata, ('Source changed while hashing', str(path))
    SOURCES[str(path)] = metadata


def key(row):
    return row['split'], row['jsonl_row_index_zero_based']


def unique_index(rows):
    result = {}
    for row in rows:
        k = key(row)
        assert k not in result, ('Duplicate case', k)
        result[k] = row
    return result


def periodic_tail(tokens):
    """Find the smallest eligible period by the final mismatch between shifted sequences."""
    n = len(tokens)
    for period in range(1, min(1024, n // 4) + 1):
        last_mismatch = next((i for i in range(n - period - 1, -1, -1)
                              if tokens[i] != tokens[i + period]), -1)
        start = last_mismatch + 1
        size = n - start
        if size >= max(256, 4 * period):
            return {'period_tokens': period, 'start_zero_based': start,
                    'suffix_tokens': size, 'fraction': size / n}
    return None


def recompute(stream, raw):
    assert stream and all(type(x['id']) is int and x['id'] >= 0 for x in stream)
    assert all(x['finish_reason'] is None for x in stream[:-1])
    ids = [x['id'] for x in stream]
    assert 1 <= len(ids) <= 4096 and not any(t in EOS for t in ids[:-1])
    eos = ids[-1] in EOS
    finish = stream[-1]['finish_reason']
    assert (eos and finish == 'stop') or (not eos and finish == 'length' and len(ids) == 4096)
    body = ids[:-1] if eos else ids
    grams = set(zip(body, body[1:], body[2:], body[3:]))
    ngrams = max(0, len(body) - 3)
    tail = periodic_tail(body)
    saved_fields = {'EOS': eos, 'empty': not raw.strip(), 'short_under4tokens': len(body) < 4,
        'output_tokens': len(ids), 'finish_reason': finish, 'terminal_token_id': ids[-1],
        'rep4': 1 - len(grams) / ngrams if ngrams else 0.0,
        'unique_token_ratio': len(set(body)) / len(body) if body else 0.0,
        'unexpected_tags': {tag: raw.count(tag) for tag in TAGS}}
    extra = {'content_tokens': len(body), 'EOS_only': eos and not body,
        'periodic_tail': tail, 'periodic_tail_fraction': tail['fraction'] if tail else 0.0,
        'periodic_tail_detected': tail is not None, 'raw_characters': len(raw)}
    return saved_fields, extra


def inspect_attempt(paths, expected_case, expected_arm, adapter_sha, settings, combined_result):
    assert set(paths) >= {'request.json', 'result.json', 'raw_output.txt', 'tokens.jsonl'}
    request = read_json(paths['request.json'])
    result = read_json(paths['result.json'])
    raw = source_bytes(paths['raw_output.txt']).decode('utf-8')
    stream = [json.loads(x) for x in source_bytes(paths['tokens.jsonl']).splitlines()]
    assert request['arm'] == result['arm'] == expected_arm
    assert request['budget'] == result['budget'] == 4096
    assert request['settings'] == settings and request['adapter_sha256'] == adapter_sha
    assert key(request['case']) == key(result) == key(expected_case)
    assert request['case']['prompt'] == expected_case['prompt']
    assert request['case']['prompt_sha256'] == expected_case['prompt_sha256']
    assert request['case']['input_ids'] == expected_case['input_ids']
    assert len(expected_case['input_ids']) + 4096 <= 16384
    assert result == combined_result, ('Result versus combined record mismatch', key(result), expected_arm)
    verify_hash(paths['raw_output.txt'], result['raw_sha256'])
    if expected_arm.startswith('E3'):
        verify_hash(paths['tokens.jsonl'], result['tokens_sha256'])
        assert result['retry_count'] == request['retries'] == 0
        assert result['input_truncated'] is False and request['input_truncated'] is False
        assert result['source_prompt_sha256'] == expected_case['prompt_sha256']
        assert request['finite_logits_guard'] is True
    calculated, extra = recompute(stream, raw)
    assert all(result[k] == v for k, v in calculated.items()), ('Metric mismatch', key(result), expected_arm)
    cid = expected_case['encounter_id']
    assert result.get('encounter_id') in (None, cid)
    assert result['E1_anchor_case'] == expected_case['E1_anchor_case']
    assert math.isfinite(result['seconds']) and result['seconds'] >= 0
    return {**result, **extra, 'encounter_id': cid,
        'raw_path': str(Path(paths['raw_output.txt']).resolve()),
        'request_sha256': SOURCES[str(Path(paths['request.json']).resolve())]['sha256'],
        'result_sha256': SOURCES[str(Path(paths['result.json']).resolve())]['sha256']}


def stats(values):
    assert values and all(math.isfinite(x) for x in values)
    return {'mean': statistics.mean(values), 'median': statistics.median(values),
            'min': min(values), 'max': max(values)}


def grouped(rows, split):
    result = [r for r in rows if r['split'] == split]
    assert len(result) == {'valid': 20, 'train': 3}[split]
    return result


def arm_summary(rows, e1_threshold):
    assert len(rows) == 23
    valid = grouped(rows, 'valid')
    gates = {'all23_nonempty_EOS_at4096': all(r['EOS'] and not r['empty'] for r in rows),
        'all23_at_least4_content_tokens': all(not r['short_under4tokens'] for r in rows),
        'zero_unexpected_tags': all(not any(r['unexpected_tags'].values()) for r in rows),
        'valid20_median_rep4_not_higher_than_E1': statistics.median(r['rep4'] for r in valid) <= e1_threshold}
    failures = {
        'nonEOS_ids': [r['encounter_id'] for r in rows if not r['EOS']],
        'length_limit_ids': [r['encounter_id'] for r in rows if r['finish_reason'] == 'length'],
        'empty_ids': [r['encounter_id'] for r in rows if r['empty']],
        'EOS_only_ids': [r['encounter_id'] for r in rows if r['EOS_only']],
        'under4_content_token_ids': [r['encounter_id'] for r in rows if r['short_under4tokens']],
        'unexpected_tag_ids': [r['encounter_id'] for r in rows if any(r['unexpected_tags'].values())],
        'periodic_tail_ids_descriptive': [r['encounter_id'] for r in rows if r['periodic_tail_detected']]}
    failures['any_case_gate_failure_ids'] = sorted(set(
        failures['nonEOS_ids'] + failures['empty_ids'] + failures['under4_content_token_ids'] + failures['unexpected_tag_ids']))
    groups = {}
    for split, label in [('valid', 'Validation20'), ('train', 'Train3')]:
        group = grouped(rows, split)
        groups[label] = {'n': len(group), 'EOS_count': sum(r['EOS'] for r in group),
            'length_count': sum(r['finish_reason'] == 'length' for r in group),
            'empty_count': sum(r['empty'] for r in group),
            'under4_content_tokens_count': sum(r['short_under4tokens'] for r in group),
            'unexpected_tag_case_count': sum(any(r['unexpected_tags'].values()) for r in group),
            'periodic_tail_count': sum(r['periodic_tail_detected'] for r in group),
            'rep4': stats([r['rep4'] for r in group]),
            'output_tokens_including_EOS': stats([r['output_tokens'] for r in group]),
            'content_tokens_excluding_terminal_EOS': stats([r['content_tokens'] for r in group])}
    return {'technical_gates': gates, 'technical_gates_passed': all(gates.values()),
            'historical_E1_valid20_rep4_threshold': e1_threshold, 'failure_and_diagnostic_ids': failures,
            'groups': groups, 'all23_EOS_count': sum(r['EOS'] for r in rows)}


def paired_summary(rows):
    groups = {}
    for split, label in [('valid', 'Validation20'), ('train', 'Train3')]:
        group = grouped(rows, split)
        transitions = {name: [r['encounter_id'] for r in group if r['EOS_transition'] == name]
                       for name in ('both_EOS', 'new_failure', 'recovered', 'both_nonEOS')}
        groups[label] = {'n_pairs': len(group),
            'paired_rep4_delta_E3_minus_E2': stats([r['paired_rep4_delta'] for r in group]),
            'paired_output_token_delta_E3_minus_E2': stats([r['paired_output_token_delta'] for r in group]),
            'paired_content_token_delta_E3_minus_E2': stats([r['paired_content_token_delta'] for r in group]),
            'difference_of_separate_arm_rep4_medians': statistics.median(r['E3_rep4'] for r in group) - statistics.median(r['E2_rep4'] for r in group),
            'EOS_transition_ids': transitions,
            'EOS_transition_counts': {k: len(v) for k, v in transitions.items()},
            'rep4_increased_ids': [r['encounter_id'] for r in group if r['paired_rep4_delta'] > 0],
            'rep4_decreased_ids': [r['encounter_id'] for r in group if r['paired_rep4_delta'] < 0],
            'length_collapse_under_half_baseline_ids': [r['encounter_id'] for r in group if r['length_collapse_under_half_baseline']],
            'content_length_ratio_defined_cases': sum(r['E3_to_E2_content_length_ratio'] is not None for r in group)}
    return groups


def load_cases():
    cases = read_json(H / 'case_manifest.json')['cases']
    lookup = unique_index(cases)
    expected_keys = {('train', i) for i in (3, 20, 62)} | {('valid', i) for i in range(20)}
    assert set(lookup) == expected_keys
    instruction = read_json(R / 'model_development/protocol_v2_20261112/generation_protocol.json')['user_instruction']
    c = config()
    for split, n in [('train', 67), ('valid', 20)]:
        jsonrows = [json.loads(line) for line in source_bytes(Path(c['data']) / (split + '.jsonl')).splitlines()]
        originals = list(csv.DictReader(io.StringIO(source_bytes(Path('data/local/aci-bench/data') / (split + '.csv')).decode('utf-8'))))
        assert len(jsonrows) == len(originals) == n
        for k, row in lookup.items():
            if k[0] != split:
                continue
            original, data = originals[k[1]], jsonrows[k[1]]
            assert data['prompt'] == instruction + original['dialogue']
            assert data['completion'] == original['note']
            assert hashlib.sha256(data['prompt'].encode()).hexdigest() == row['prompt_sha256']
            assert row.get('encounter_id') in (None, original['encounter_id'])
            row['encounter_id'] = original['encounter_id']
            row['prompt'] = data['prompt']
    assert len({r['encounter_id'] for r in cases}) == 23
    return cases, lookup



def load_posthoc_context(settings, case_lookup, controls):
    """Read the separately dated historical audit without changing any E3 rule."""
    path = H / 'historical_context_review.json'
    context = read_json(path)
    assert context['status'] == 'pass'
    assert context['compatible_for_descriptive_same_case_comparison'] is True
    assert context['compatibility_failures'] == []
    assert context['checks_count'] == len(context['checks']) and context['checks_count'] >= 952
    assert all(value is True for value in context['checks'].values())
    assert context['generation_settings'] == settings
    assert context['n_historical_attempts_reviewed'] == 46 and context['historical_retries'] == 0
    assert context['historical_generated_file_hashes_checked'] == 184
    assert context['baseline_E2_134_artifact_hashes_checked'] == 92
    execution = context['execution']
    assert all(execution[name] == 0 for name in ('model_loads', 'optimizer_updates', 'generation_attempts'))
    assert all(execution[name] is False for name in ('Test1_accessed', 'human_model_mapping_accessed', 'existing_files_modified'))
    assert context['review_date'] == context['reviewed_at'][:10]
    assert 'after E3-134 generation outcomes were known' in context['analysis_status']
    source_manifest = context['source_file_manifest']
    assert isinstance(source_manifest, dict) and source_manifest
    for source_path, metadata in source_manifest.items():
        verify_hash(source_path, metadata['sha256'])
        assert SOURCES[str(Path(source_path).resolve())]['bytes'] == metadata['bytes']
    control_index = unique_index(controls)
    for model in ('Base', 'E2-201', 'E2-134'):
        rows = context['per_case_recomputed_metrics'][model]
        index = unique_index(rows)
        assert index.keys() == case_lookup.keys()
        for case, row in index.items():
            assert row['encounter_id'] == case_lookup[case]['encounter_id']
            if model in ('Base', 'E2-201'):
                assert context['checks'][f'{model}:{case[0]}:{case[1]}:actual_E3_fixed134_same_prompt_ids_settings'] is True
            else:
                for field in ('EOS', 'output_tokens', 'content_tokens', 'rep4', 'empty', 'short_under4tokens', 'unexpected_tags'):
                    assert row[field] == control_index[case][field]
        for split in ('all', 'valid', 'train'):
            group = rows if split == 'all' else [r for r in rows if r['split'] == split]
            stored = context['summaries'][model][split]
            assert stored['n'] == len(group) == {'all': 23, 'valid': 20, 'train': 3}[split]
            assert stored['EOS_count'] == sum(r['EOS'] for r in group)
            assert math.isclose(stored['rep4_mean'], statistics.mean(r['rep4'] for r in group), rel_tol=0, abs_tol=1e-12)
            assert math.isclose(stored['rep4_median'], statistics.median(r['rep4'] for r in group), rel_tol=0, abs_tol=1e-12)
    return {'label': 'post-hoc descriptive historical context; not a prespecified endpoint',
        'source_review_path': str(path.resolve()),
        'source_review_sha256': SOURCES[str(path.resolve())]['sha256'],
        'review_date': context['review_date'], 'reviewed_at': context['reviewed_at'],
        'introduced_after_E3_fixed134_outcomes': True,
        'timing_statement': context['analysis_status'], 'reason': context['reason'],
        'checks_passed': context['checks_count'],
        'source_files_rehashed_at_analysis': len(source_manifest),
        'source_file_sizes_reverified': True,
        'historical_source_root': context['historical_source_root'],
        'adapter_provenance': context['adapter_provenance'],
        'stored_historical_summaries': context['summaries'],
        'prespecified_primary_secondary_selection_and_gates_changed': False,
        'new_generation_for_context': 0,
        'interpretation': 'E3-selected versus E2-134 may differ in update count as well as learning rate; that comparison alone cannot attribute a difference to learning rate. Stored E2-201 is descriptive historical context, not a new selected comparator or checkpoint-selection rule.',
        'limitations_from_review': context['limitations']}

def main():
    require_preflight()
    frozen = code_hashes()
    for name, digest in frozen.items():
        verify_hash(H / name, digest)
    source_bytes(Path(__file__))
    periodic_source = R / 'model_development/D3B_generation_stability_20261121_013338/summarize_d3b.py'
    historical = ast.parse(source_bytes(periodic_source))
    current = ast.parse(source_bytes(Path(__file__)))
    find_periodic = lambda tree: next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'periodic_tail')
    assert ast.dump(find_periodic(historical)) == ast.dump(find_periodic(current)), 'Periodic-tail algorithm differs from D3-B'
    done = read_json(H / 'training_completed.json')
    assert done['updates'] == 201
    verify_hash(H / 'adapters/adapter_config.json', done['adapter_config_sha256'])
    verify_hash(H / 'actual_training_order.jsonl', done['training_order_sha256'])
    actual_order = [json.loads(x) for x in source_bytes(H / 'actual_training_order.jsonl').splitlines()]
    assert [r['update'] for r in actual_order] == list(range(1, 202))
    assert [r['train_row'] for r in actual_order] == read_json(H / 'expected_training_order.json')['row_indices']
    selection = read_json(H / 'evaluation/selection.json')
    scores = [r for r in selection['scores'] if r['arm'] == 'E3']
    assert sorted(r['step'] for r in scores) == [67, 134, 201]
    for row in scores:
        assert math.isfinite(row['loss']) and row['examples'] == 20 and row['supervised_tokens'] == 12419
        assert read_json(H / 'evaluation' / f"E3_{row['step']}.json") == row
        assert row['adapter_sha256'] == done['checkpoints'][str(row['step'])]['sha256']
        verify_hash(done['checkpoints'][str(row['step'])]['path'], row['adapter_sha256'])
        verify_hash(Path(row['adapter_path']) / 'adapters.safetensors', row['adapter_sha256'])
        verify_hash(Path(row['adapter_path']) / 'adapter_config.json', done['adapter_config_sha256'])
    minimum = min(r['loss'] for r in scores)
    chosen = min((r for r in scores if r['loss'] <= minimum + 0.0001), key=lambda r: r['step'])
    assert selection['selected'] == chosen and selection['primary_generation_step'] == 134
    verify_hash(Path(selection['selected_adapter_path']) / 'adapters.safetensors', chosen['adapter_sha256'])
    verify_hash(Path(selection['selected_adapter_path']) / 'adapter_config.json', done['adapter_config_sha256'])
    p = plan()
    old_selection_path = Path(p['baseline']['adapter_path']).parent / 'selection.json'
    old_selection = read_json(old_selection_path)
    assert old_selection['selected']['step'] == 134 and old_selection['selected']['arm'] == 'E2'
    assert old_selection['selected']['adapter_sha256'] == p['baseline']['adapter_sha256']
    cases, case_lookup = load_cases()
    baseline = read_json(H / 'baseline_generation_manifest.json')
    assert baseline['passed'] is True
    base_lookup = unique_index(baseline['cases'])
    assert base_lookup.keys() == case_lookup.keys()
    settings = p['generation']['generation_parameters']
    assert settings['max_output_tokens'] == 4096 and settings['seed_per_encounter'] == 0
    assert set(settings['eos_token_ids']) == EOS
    e1_threshold = baseline['E1_validation_rep4_median']
    assert math.isfinite(e1_threshold) and 0 <= e1_threshold <= 1
    controls = []
    for c in cases:
        b = base_lookup[key(c)]
        assert b['prompt_sha256'] == c['prompt_sha256'] and b['settings'] == settings
        assert b['adapter_sha256'] == p['baseline']['adapter_sha256']
        c['input_ids'] = b['input_ids']
        paths = {}
        for artifact in b['artifacts']:
            path = Path(artifact['path'])
            assert path.name not in paths
            verify_hash(path, artifact['sha256'])
            paths[path.name] = path
        controls.append(inspect_attempt(paths, c, 'E2_fixed134', b['adapter_sha256'], settings, b['result']))
    expected_arms = ['E3_fixed134'] + (['E3_selected'] if chosen['step'] != 134 else [])
    expected_count = 23 * len(expected_arms)
    completion = read_json(H / 'generation/completion_status.json')
    assert completion['halted'] is False and completion['retries'] == 0
    assert completion['total_attempts'] == completion['scheduled_attempts'] == expected_count
    assert completion['baseline_reused_cases'] == 23 and completion['test1_used'] is False
    assert completion['primary_arm'] == 'E3_fixed134'
    assert completion['secondary_arm'] == ('E3_selected' if chosen['step'] != 134 else None)
    assert completion['checkpoint_reselection_from_generation'] is False
    all_attempts = read_json(H / 'generation/all_attempts.json')
    assert len(all_attempts) == expected_count and {r['arm'] for r in all_attempts} == set(expected_arms)
    arm_rows = {'E2_fixed134': controls}
    expected_folders = set()
    for arm in expected_arms:
        combined = unique_index([r for r in all_attempts if r['arm'] == arm])
        assert combined.keys() == case_lookup.keys()
        step = 134 if arm == 'E3_fixed134' else chosen['step']
        adapter_sha = done['checkpoints'][str(step)]['sha256']
        rows = []
        for c in cases:
            name = f"{c['split']}_{c['jsonl_row_index_zero_based']:03d}_{arm}_4096"
            expected_folders.add(name)
            folder = H / 'generation' / name
            assert folder.is_dir() and not (folder / 'error.json').exists()
            paths = {name: folder / name for name in ('request.json', 'result.json', 'raw_output.txt', 'tokens.jsonl')}
            rows.append(inspect_attempt(paths, c, arm, adapter_sha, settings, combined[key(c)]))
        arm_rows[arm] = rows
    actual_folders = {x.name for x in (H / 'generation').iterdir() if x.is_dir()}
    assert actual_folders == expected_folders, ('Unexpected or missing attempt folders', actual_folders ^ expected_folders)
    baseline_index = unique_index(controls)
    paired = []
    for arm in expected_arms:
        for row in arm_rows[arm]:
            b = baseline_index[key(row)]
            transition = ('both_EOS' if b['EOS'] and row['EOS'] else
                          'new_failure' if b['EOS'] else 'recovered' if row['EOS'] else 'both_nonEOS')
            ratio = row['content_tokens'] / b['content_tokens'] if b['content_tokens'] else None
            paired.append({'comparison_role': 'primary_fixed134' if arm == 'E3_fixed134' else 'secondary_loss_selected',
                'candidate': arm, 'baseline': 'E2_fixed134', 'split': row['split'],
                'jsonl_row_index_zero_based': row['jsonl_row_index_zero_based'], 'encounter_id': row['encounter_id'],
                'E1_anchor_case': row['E1_anchor_case'], 'EOS_transition': transition,
                'E2_EOS': b['EOS'], 'E3_EOS': row['EOS'], 'E2_rep4': b['rep4'], 'E3_rep4': row['rep4'],
                'paired_rep4_delta': row['rep4'] - b['rep4'],
                'paired_rep4_delta_percentage_points': 100 * (row['rep4'] - b['rep4']),
                'E2_output_tokens': b['output_tokens'], 'E3_output_tokens': row['output_tokens'],
                'paired_output_token_delta': row['output_tokens'] - b['output_tokens'],
                'E2_content_tokens': b['content_tokens'], 'E3_content_tokens': row['content_tokens'],
                'paired_content_token_delta': row['content_tokens'] - b['content_tokens'],
                'E3_to_E2_content_length_ratio': ratio,
                'length_collapse_under_half_baseline': ratio is not None and ratio < 0.5,
                'E2_empty': b['empty'], 'E3_empty': row['empty'],
                'E2_short_under4tokens': b['short_under4tokens'], 'E3_short_under4tokens': row['short_under4tokens'],
                'E2_tag_count': sum(b['unexpected_tags'].values()), 'E3_tag_count': sum(row['unexpected_tags'].values()),
                'E2_periodic_tail_detected': b['periodic_tail_detected'], 'E3_periodic_tail_detected': row['periodic_tail_detected'],
                'E2_periodic_tail_fraction': b['periodic_tail_fraction'], 'E3_periodic_tail_fraction': row['periodic_tail_fraction'],
                'E3_raw_output_for_review': row['raw_path']})
    summaries = {arm: arm_summary(rows, e1_threshold) for arm, rows in arm_rows.items()}
    posthoc_context = load_posthoc_context(settings, case_lookup, controls)
    pairs_by_arm = {arm: paired_summary([r for r in paired if r['candidate'] == arm]) for arm in expected_arms}
    review = [{k: r[k] for k in ('candidate', 'split', 'encounter_id', 'E2_content_tokens', 'E3_content_tokens',
        'E3_to_E2_content_length_ratio', 'E3_raw_output_for_review')} for r in paired if r['length_collapse_under_half_baseline']]
    summary = {'created_at': now(), 'experiment': 'E3_LR_20261208', 'primary_comparison': 'E3_fixed134 versus preserved E2_fixed134',
        'secondary_comparison': 'E3_selected versus preserved E2_fixed134' if chosen['step'] != 134 else None,
        'E3_validation_scores': scores, 'E3_loss_selected_step': chosen['step'],
        'selection_rule': selection['rule'], 'E2_selected_step_unchanged': 134,
        'E2_common_template_validation_loss': old_selection['selected']['loss'],
        'historical_E2_initialization_limitation': p['initialization_limitation'],
        'verification': {'complete': True, 'new_attempts': expected_count, 'reused_E2_attempts': 23,
            'unique_case_keys_and_coverage_verified': True, 'all_saved_metrics_recomputed': True,
            'raw_and_token_hashes_verified': True, 'E2_all_four_artifact_hashes_verified_against_frozen_manifest': True,
            'E3_result_records_equal_combined_records': True,
            'E3_request_and_result_hash_policy': 'Byte hashes recorded during this analysis; generation did not supply prior request/result checksums. Result objects must match all_attempts.json.',
            'frozen_execution_files_unchanged': True, 'no_model_loaded': True, 'analysis_training_updates': 0,
            'analysis_generation_attempts': 0, 'retry_attempts': 0},
        'definitions': {
            'rep4': '1 - distinct contiguous 4-token grams / all contiguous 4-token grams, excluding terminal EOS; no text stripping.',
            'deltas': 'E3 minus E2. Median paired difference and difference of separate arm medians are reported separately. Raw values are proportions; percentage_points multiply by 100.',
            'length_collapse': 'Descriptive flag: E3 content tokens < half the E2 content tokens. Undefined ratio if baseline has zero content. Flag requires textual review; does not establish clinical omission or improvement.',
            'periodic_tail': 'D3-B exact algorithm: smallest period 1..1024 with suffix length >= max(256,4*period). Descriptive repetition diagnostic, not an added selection gate.',
            'EOS_transitions': 'new_failure: E2 EOS to E3 non-EOS; recovered: E2 non-EOS to E3 EOS.',
            'groups': 'Validation20 and Train3 are separate. All23 is used only for prescribed technical gates. E1 anchors remain members of their existing group, not additional observations.'},
        'arms': summaries, 'paired_groups': pairs_by_arm,
        'posthoc_historical_context': posthoc_context,
        'length_collapse_cases_for_text_review': review,
        'case_diagnostics': [{k: r[k] for k in ('arm', 'split', 'encounter_id', 'content_tokens', 'EOS_only', 'periodic_tail', 'raw_path')} for rows in arm_rows.values() for r in rows],
        'limitations': {'current_human_evaluation_pilot_includes_E3': False, 'clinical_safety_or_efficacy_evaluated': False,
            'new_independent_test_set': False, 'single_seed_only': True, 'statistical_significance_claim': False,
            'LR_optimality_or_causal_fix_claim': False, 'automatic_further_sweeps': False,
            'generation_based_checkpoint_reselection': False, 'historical_primary_model_replaced': False,
            'existing_research_files_modified': False},
        'periodic_tail_algorithm_source': str(periodic_source), 'source_sha256': SOURCES}
    lines = ['E3 학습률 실험: 기술 평가 결과', '',
        '학습 설정: E2 학습률 1e-5 → E3 5e-6, seed 0, 총 201회 업데이트. 원래 pinned Base에서 fresh LoRA로 시작했고 기존 adapter를 이어 학습하지 않았습니다(resume_adapter_file=None).',
        'E3 선정 adapter 경로: ' + str(Path(selection['selected_adapter_path']).resolve()),
        'E3 선정 adapter SHA-256: ' + chosen['adapter_sha256'],
        '실행 계획 및 프로토콜 변경 기록: ' + str(H / 'plan.json') + ' (protocol_amendments 항목).',
        '실제 설정 파일: ' + str(H / 'effective_config.json') + '. 이전 E3 계획: ' + p['source_plan'],
        '주 비교는 E3-134 대 기존 E2-134이며, loss로 선정한 체크포인트가 다를 때만 보조 비교를 제시합니다.',
        '새 생성은 %d건, 기존 E2 재사용은 23건입니다. 재시도는 없으며 길이 제한 실패도 모두 포함했습니다.' % expected_count,
        'Validation loss: ' + ', '.join('%d회 %.9f' % (r['step'], r['loss']) for r in sorted(scores, key=lambda r:r['step'])),
        'E3 선정: %d회. 기존 E2 선정은 134회로 유지됩니다.' % chosen['step'], '']
    for arm in expected_arms:
        title = '주 비교 E3-134' if arm == 'E3_fixed134' else '보조 비교 E3-%d(loss 선정)' % chosen['step']
        report = summaries[arm]
        lines += [title, '전체 23건 EOS 종료: E2 %d/23 → E3 %d/23. 기술 기준: %s.' % (
            summaries['E2_fixed134']['all23_EOS_count'], report['all23_EOS_count'],
            '모두 충족' if report['technical_gates_passed'] else '미충족')]
        for label in ('Validation20', 'Train3'):
            a, b = summaries['E2_fixed134']['groups'][label], report['groups'][label]
            pair = pairs_by_arm[arm][label]
            delta = pair['paired_rep4_delta_E3_minus_E2']
            lines.append('%s: rep4 평균 %.2f%% → %.2f%%, 중앙값 %.2f%% → %.2f%%; 사례별 차이 평균 %+.2fpp, 중앙값 %+.2fpp.' % (
                label, 100*a['rep4']['mean'], 100*b['rep4']['mean'], 100*a['rep4']['median'], 100*b['rep4']['median'], 100*delta['mean'], 100*delta['median']))
            lines.append('  출력 토큰(EOS 포함) 평균 %.1f → %.1f, 중앙값 %.1f → %.1f.' % (
                a['output_tokens_including_EOS']['mean'], b['output_tokens_including_EOS']['mean'],
                a['output_tokens_including_EOS']['median'], b['output_tokens_including_EOS']['median']))
            trans = pair['EOS_transition_ids']
            lines.append('  새 EOS 실패: %s / 회복: %s / 양쪽 EOS 실패: %s.' % (
                ', '.join(trans['new_failure']) or '없음', ', '.join(trans['recovered']) or '없음', ', '.join(trans['both_nonEOS']) or '없음'))
            lines.append('  rep4 증가 사례: %s.' % (', '.join(pair['rep4_increased_ids']) or '없음'))
        for name, ids in report['failure_and_diagnostic_ids'].items():
            lines.append('  %s: %s' % (name, ', '.join(ids) or '없음'))
        collapse = [r['encounter_id'] for r in review if r['candidate'] == arm]
        lines += ['  E2 대비 내용 토큰이 절반 미만인 사례: %s.' % (', '.join(collapse) or '없음'),
            '  해당 길이 변화는 내용 검토 대상으로 표시하며, 짧아졌다는 이유만으로 개선 또는 임상적 누락으로 판단하지 않습니다.', '']
    lines += ['사후 참고 비교(사전에 정한 평가 항목·통과 기준이 아님)',
        '이 비교는 %s에 E3-134의 생성 결과를 확인한 뒤 추가했습니다. 기존 결과의 해석을 위한 자료이며 주 비교, 보조 비교, loss 선정 규칙 및 기술 기준을 변경하지 않습니다.' % posthoc_context['review_date'],
        '검토 시각: ' + posthoc_context['reviewed_at'] + '. 출처: ' + posthoc_context['source_review_path'],
        '출처 SHA-256: ' + posthoc_context['source_review_sha256'] + '. 기록된 호환성 검증 %d개 통과.' % posthoc_context['checks_passed']]
    for historical_model in ('Base', 'E2-201'):
        historical = posthoc_context['stored_historical_summaries'][historical_model]
        lines.append('  저장된 %s: 전체 23건 EOS %d/23.' % (historical_model, historical['all']['EOS_count']))
        for split, label in (('valid', 'Validation20'), ('train', 'Train3')):
            group = historical[split]
            lines.append('    %s: EOS %d/%d, rep4 평균 %.2f%%·중앙값 %.2f%%.' % (
                label, group['EOS_count'], group['n'], 100*group['rep4_mean'], 100*group['rep4_median']))
    if chosen['step'] != 134:
        lines.append('선정 E3-%d 대 E2-134는 학습 update 수도 다르므로, 그 차이를 학습률 변경 효과만으로 해석할 수 없습니다.' % chosen['step'])
    lines += ['기존 E2-201은 학습 횟수에 따른 해석을 보완하는 사후 서술 자료입니다. 이를 위해 새로 생성하거나 체크포인트를 재선정하지 않았습니다.',
        '동일 사례·설정의 역사적 비교라도 단일 seed와 과거 초기 지문 부재의 한계가 있습니다. 사후 참고 결과는 E3 채택 또는 임상 성능을 입증하지 않습니다.', '',
        'rep4는 어휘 반복의 지표이며, 낮은 loss나 기술 기준 통과가 임상적 안전성·적절성을 뜻하지 않습니다.',
        'Validation20은 이미 사용된 개발 데이터이고 Train3은 학습 사례입니다. 새로운 독립 Test Set으로 해석하지 않습니다.',
        '기존 두 평가자의 Human Evaluation에는 E3가 포함되지 않았습니다. E3의 인간 평가 결과로 인용할 수 없습니다.',
        '단일 seed 결과로 통계적 유의성, 최적 학습률 또는 확정적 인과관계를 주장하지 않습니다.',
        'E2의 역사적 초기 파라미터/RNG 지문은 없으며, 동등성은 보존된 코드·seed·정책·환경·실제 순서 범위로 제한됩니다.',
        '기존 선정과 원본 연구 파일은 유지합니다. 추가 sweep·재학습·Test1 평가를 자동 실행하지 않습니다.',
        '모든 사례별 값, 기술 기준 및 검토용 원본 출력 경로는 summary.json과 paired_metrics.csv에 있습니다.']
    assert code_hashes() == frozen
    verify_sources()
    for path, metadata in SOURCES.items():
        assert sha(path) == metadata['sha256'], ('Source changed during analysis', path)
        assert Path(path).stat().st_size == metadata['bytes'], ('Source size changed during analysis', path)
    out = H / 'analysis'
    assert not out.exists(), 'Refuse to overwrite an existing analysis directory'
    out.mkdir()
    with (out / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    with (out / 'paired_metrics.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    with (out / 'E3_Results_KO.txt').open('x', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(json.dumps({'status': 'analysis_complete', 'verified_E3_attempts': expected_count,
                      'reused_E2_attempts': 23, 'paired_rows': len(paired), 'output': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyze-completed', action='store_true')
    args = parser.parse_args()
    if not args.analyze_completed:
        parser.error('Explicit --analyze-completed required; no output written.')
    main()
