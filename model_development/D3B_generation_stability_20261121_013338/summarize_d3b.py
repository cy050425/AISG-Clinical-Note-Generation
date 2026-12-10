"""Independently verify and summarize completed D3-B; never load models or modify sources."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
E2 = RUN.parent / 'E2_template_fix_20261115_preflight'
MODELS = ('Base', 'E1-134', 'E2-67', 'E2-134', 'E2-201')
NEW_MODELS = {'Base', 'E2-67', 'E2-201'}
GROUPS = ('all23', 'valid20', 'train3')
EOS = (151643, 151645)
TAGS = ('<tool_call>', '</tool_call>', '<think>', '</think>')
THRESHOLD = 0.14954229797979796
SOURCES = {}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(path):
    path = Path(path).resolve()
    assert 'test1' not in str(path).lower(), 'Test1 access forbidden'
    assert path.is_relative_to(RUN) or path.is_relative_to(E2 / 'generation'), path
    data = path.read_bytes()
    key = str(path)
    if key in SOURCES:
        assert SOURCES[key] == data, 'Source changed: ' + key
    SOURCES[key] = data
    return data


def read_json(path):
    return json.loads(read_bytes(path))


def hash_ids(ids):
    return digest(json.dumps(ids, separators=(',', ':')).encode())


def equal(a, b, path=''):
    if isinstance(a, float) or isinstance(b, float):
        assert math.isfinite(a) and math.isfinite(b)
        assert abs(a - b) < 1e-12, (path, a, b)
    elif isinstance(a, dict):
        assert set(a) == set(b), path
        for key in a:
            equal(a[key], b[key], path + '.' + key)
    else:
        assert a == b, (path, a, b)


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
    assert stream and all(isinstance(r['id'], int) and r['id'] >= 0 for r in stream)
    assert all(r['finish_reason'] is None for r in stream[:-1])
    ids = [r['id'] for r in stream]
    assert 1 <= len(ids) <= 4096 and not any(t in EOS for t in ids[:-1])
    finish = stream[-1]['finish_reason']
    has_eos = ids[-1] in EOS
    assert (has_eos and finish == 'stop') or (not has_eos and finish == 'length' and len(ids) == 4096)
    body = ids[:-1] if has_eos else ids
    fourgrams = set(zip(body, body[1:], body[2:], body[3:]))
    ngrams = max(0, len(body) - 3)
    rep = 1 - len(fourgrams) / ngrams if ngrams else 0.0
    tail = periodic_tail(body)
    return {'EOS': has_eos, 'finish_reason': finish, 'terminal_token_id': ids[-1],
            'output_tokens': len(ids), 'content_tokens': len(body), 'empty': not raw.strip(),
            'EOS_only': has_eos and len(body) == 0, 'short_under4tokens': len(body) < 4,
            'rep4': rep, 'unique_token_ratio': len(set(body)) / len(body) if body else 0.0,
            'unexpected_tags': {t: raw.count(t) for t in TAGS}, 'raw_characters': len(raw),
            'periodic_suffix': tail, 'periodic_suffix_fraction': tail['fraction'] if tail else 0.0}


def group_rows(rows, group):
    if group == 'all23':
        return list(rows)
    return [r for r in rows if r['split'] == ('valid' if group == 'valid20' else 'train')]


def stats(values, prefix):
    assert values and all(math.isfinite(v) for v in values)
    return {prefix + '_mean': statistics.mean(values), prefix + '_median': statistics.median(values),
            prefix + '_min': min(values), prefix + '_max': max(values)}


def csv_payload(rows):
    assert rows
    fields = list(dict.fromkeys(k for row in rows for k in row))
    converted = [{k: json.dumps(v, ensure_ascii=False, separators=(',', ':'))
                  if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()} for row in rows]
    s = io.StringIO(newline='')
    w = csv.DictWriter(s, fieldnames=fields, lineterminator='\n')
    w.writeheader(); w.writerows(converted)
    return s.getvalue().encode('utf-8')


def json_payload(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def build_plots(case_rows, groups):
    os.environ['MPLCONFIGDIR'] = str(RUN / 'plot_cache')
    (RUN / 'plot_cache').mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'Base': '#6B7280', 'E1-134': '#0072B2', 'E2-67': '#009E73',
              'E2-134': '#D55E00', 'E2-201': '#CC79A7'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 12,
        'axes.titleweight': 'bold', 'axes.labelcolor': '#263445', 'text.color': '#182B42',
        'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'pdf.fonttype': 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.8, 7.0))
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.24, top=0.77, wspace=0.25)
    fig.text(0.07, 0.93, 'D3-B | Generation stability across saved models', fontsize=18, fontweight='bold')
    fig.text(0.07, 0.885, 'Same 23 prompts, greedy decoding, 4,096-token cap; first attempts only, no retries',
             fontsize=10.5, color='#526275')
    for i, model in enumerate(MODELS):
        row = next(r for r in groups if r['model'] == model and r['group'] == 'all23')
        a.bar(i, row['EOS_count'], color=colors[model], width=0.6)
        a.bar(i, 23 - row['EOS_count'], bottom=row['EOS_count'], color='#E5E7EB', width=0.6)
        a.text(i, row['EOS_count'] + 0.38, str(row['EOS_count']) + '/23', ha='center', fontsize=9.5)
        points = sorted([r for r in case_rows if r['model'] == model and r['split'] == 'valid'], key=lambda r: r['encounter_id'])
        jitter = [((int(hashlib.sha256(r['encounter_id'].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF) - 0.5) * 0.34 for r in points]
        vals = [r['rep4'] * 100 for r in points]
        b.scatter([i + q for q in jitter], vals, color=colors[model], s=25, alpha=0.62, linewidths=0, zorder=3)
        median = statistics.median(vals)
        b.plot([i - 0.22, i + 0.22], [median, median], color='#111827', lw=2.0, zorder=4)
    labels = ['Base', 'E1\n134', 'E2\n67', 'E2\n134', 'E2\n201']
    a.set_title('A   EOS termination', loc='left', pad=24)
    a.text(0, 1.035, 'Train 3 + Validation 20 | gray = token-cap failures', transform=a.transAxes, fontsize=9, color='#526275')
    a.set_ylabel('Encounters ending with an allowed EOS')
    a.set_ylim(0, 25.2); a.set_yticks([0, 5, 10, 15, 20, 23])
    b.set_title('B   Lexical repetition', loc='left', pad=24)
    b.text(0, 1.035, 'Validation 20 | dots = encounters; black bars = medians', transform=b.transAxes, fontsize=9, color='#526275')
    b.axhline(THRESHOLD * 100, color='#0072B2', ls='--', lw=1, alpha=0.6, zorder=1)
    b.set_ylabel('Repeated token 4-gram ratio (%)'); b.set_ylim(-2, 104); b.set_yticks([0, 20, 40, 60, 80, 100])
    for ax in (a, b):
        ax.set_xticks(range(5), labels); ax.set_xlabel('Model / saved update', labelpad=8)
        ax.grid(axis='y', color='#E5E7EB', linewidth=0.7, zorder=0); ax.set_axisbelow(True)
    fig.text(0.07, 0.12, 'Development diagnostics only. EOS termination and low repetition do not establish complete or clinically accurate notes.',
             fontsize=9.3, color='#526275')
    fig.text(0.07, 0.08, 'The dashed line is the preserved E1-134 Validation median. Empty, EOS-only and very short outputs are checked separately.',
             fontsize=9.1, color='#526275')
    fig.text(0.07, 0.04, 'E1-134 and E2-134 reuse verified historical first attempts. The historical E2-134 checkpoint selection remains unchanged.',
             fontsize=9.1, color='#526275')
    result = {}
    for ext in ('png', 'pdf'):
        buffer = io.BytesIO(); fig.savefig(buffer, format=ext, dpi=180, bbox_inches='tight', pad_inches=0.2)
        result['D3B_stability_figure.' + ext] = buffer.getvalue()
    plt.close(fig)
    return result


def main(plots=False):
    completion = read_json(RUN / 'completion.json')
    assert completion['status'] == 'complete'
    assert (completion['new_attempts'], completion['reused_attempts'], completion['combined_results']) == (69, 46, 115)
    assert completion['retry_attempts'] == completion['optimizer_updates'] == 0
    assert completion['Test1_opened'] is False and completion['extra_experiments_started'] is False
    assert completion['historical_E2_selection_unchanged'] is True
    combined = read_json(RUN / 'all_model_results.json')
    inp = read_json(RUN / 'inputs_manifest.json')
    preserved = read_json(RUN / 'preservation_before.json')
    final_preservation = read_json(RUN / 'final_preservation.json')
    baseline = read_json(RUN / 'baseline_results.json')
    new_log = [json.loads(x) for x in read_bytes(RUN / 'results.jsonl').splitlines() if x.strip()]
    assert final_preservation['all_unchanged'] is True and not final_preservation['blocked_accesses']
    assert final_preservation['Test1_opened'] is False
    assert len(combined) == 115 and len(baseline) == 46 and len(new_log) == 69
    cases = {c['encounter_id']: c for c in inp['cases']}
    assert len(cases) == 23
    assert Counter(c['split'] for c in cases.values()) == {'train': 3, 'valid': 20}
    indexed = {(r['model'], r['encounter_id']): r for r in combined}
    assert len(indexed) == 115 and set(indexed) == {(m, c) for m in MODELS for c in cases}
    assert {(r['model'], r['encounter_id']) for r in baseline} == {(m, c) for m in ('E1-134', 'E2-134') for c in cases}
    assert {(r['model'], r['encounter_id']) for r in new_log} == {(m, c) for m in NEW_MODELS for c in cases}
    for r in baseline + new_log:
        assert r == indexed[(r['model'], r['encounter_id'])]
    assert abs(inp['validation_E1_rep4_median'] - THRESHOLD) < 1e-12
    g = inp['generation_settings']
    assert g['max_output_tokens'] == 4096 and g['temperature'] == 0
    assert set(g['eos_token_ids']) == set(EOS)
    assert g['repetition_penalty'] is None and g['presence_penalty'] == g['frequency_penalty'] == 0
    assert g['extra_stop_strings'] == []
    new_specs = {r['model']: r for r in inp['models']}
    assert set(new_specs) == NEW_MODELS
    case_rows = []
    verification_rows = []
    for model in MODELS:
        for cid, c in sorted(cases.items()):
            r = indexed[(model, cid)]
            split, idx = c['split'], c['jsonl_row_index_zero_based']
            assert r['split'] == split and r['jsonl_row_index_zero_based'] == idx and r['budget'] == 4096
            is_new = model in NEW_MODELS
            expected_origin = 'new_first_attempt' if is_new else 'reused_historical_first_attempt'
            assert r['origin'] == expected_origin
            if is_new:
                folder = RUN / 'generation' / f'{split}_{idx:03d}_{model}_4096'
            else:
                old_arm = 'E1_fixed134' if model == 'E1-134' else 'E2_fixed134'
                folder = E2 / 'generation' / f'{split}_{idx:03d}_{old_arm}_4096'
            assert Path(r['source_directory']).resolve() == folder.resolve()
            files = {name: read_bytes(folder / name) for name in ('raw_output.txt', 'tokens.jsonl', 'request.json', 'result.json')}
            req, result = json.loads(files['request.json']), json.loads(files['result.json'])
            stream = [json.loads(line) for line in files['tokens.jsonl'].splitlines() if line.strip()]
            raw = files['raw_output.txt'].decode('utf-8')
            assert req['budget'] == 4096 and req['settings'] == g
            assert req['case']['input_ids'] == c['input_ids'] and req['case']['prompt'] == c['prompt']
            assert len(c['input_ids']) + 4096 <= 16384
            assert digest(c['prompt'].encode()) == c['prompt_sha256'] == r['prompt_sha256']
            assert hash_ids(c['input_ids']) == c['input_ids_sha256'] == r['input_ids_sha256']
            assert req['adapter_sha256'] == r['adapter_sha256']
            if is_new:
                assert req['model'] == model and req['attempt_number'] == 1
                assert req['case'] == c and req['base_model'] == inp['base_model']
                assert r['adapter_sha256'] == new_specs[model]['adapter_sha256']
                assert result == r
            else:
                for name, data in files.items():
                    protected = preserved[str((folder / name).resolve())]
                    assert digest(data) == protected['sha256'] and len(data) == protected['bytes']
            for filename, key in (('raw_output.txt', 'raw_sha256'), ('tokens.jsonl', 'tokens_sha256'), ('request.json', 'request_sha256')):
                assert digest(files[filename]) == r[key]
            assert result['raw_sha256'] == digest(files['raw_output.txt'])
            computed = recompute(stream, raw)
            for key, value in computed.items():
                equal(value, r[key], model + '/' + cid + '/' + key)
                if key in result:
                    equal(value, result[key], 'source_result/' + key)
            shortcut = computed['empty'] or computed['EOS_only'] or computed['short_under4tokens']
            flat = {k: v for k, v in r.items() if k not in ('unexpected_tags', 'periodic_suffix')}
            flat.update(tag_count=sum(computed['unexpected_tags'].values()),
                        unexpected_tag_case=any(computed['unexpected_tags'].values()),
                        shortcut_failure_flag=shortcut, periodic_tail_detected=computed['periodic_suffix'] is not None,
                        periodic_suffix_period_tokens=computed['periodic_suffix']['period_tokens'] if computed['periodic_suffix'] else None,
                        periodic_suffix_start_zero_based=computed['periodic_suffix']['start_zero_based'] if computed['periodic_suffix'] else None,
                        **{'literal_' + tag: count for tag, count in computed['unexpected_tags'].items()})
            case_rows.append(flat)
            verification_rows.append({'model': model, 'encounter_id': cid, 'origin': expected_origin,
                'source_directory': str(folder.resolve()), 'metrics_recomputed': True,
                'historical_manifest_hashes_verified': not is_new,
                'new_result_equals_combined': is_new,
                **{name + '_sha256': digest(data) for name, data in files.items()}})
    assert len(case_rows) == 115
    assert sum(r['output_tokens'] for r in case_rows if r['model'] in NEW_MODELS) == completion['new_output_tokens'] <= 282624
    e1_median = statistics.median(r['rep4'] for r in case_rows if r['model'] == 'E1-134' and r['split'] == 'valid')
    assert abs(e1_median - THRESHOLD) < 1e-12

    groups = []
    worst_cases = []
    gates = []
    for model in MODELS:
        model_rows = [r for r in case_rows if r['model'] == model]
        for group in GROUPS:
            rows = group_rows(model_rows, group)
            assert len(rows) == {'all23': 23, 'valid20': 20, 'train3': 3}[group]
            counts = {name + '_count': sum(bool(r[name]) for r in rows) for name in
                      ('EOS', 'empty', 'EOS_only', 'short_under4tokens', 'shortcut_failure_flag', 'unexpected_tag_case', 'periodic_tail_detected')}
            groups.append({'model': model, 'group': group, 'n': len(rows), **counts,
                'EOS_rate': counts['EOS_count'] / len(rows),
                'length_count': sum(r['finish_reason'] == 'length' for r in rows),
                'total_unexpected_tags': sum(r['tag_count'] for r in rows),
                **stats([r['rep4'] for r in rows], 'rep4'),
                **stats([r['output_tokens'] for r in rows], 'output_tokens'),
                **stats([r['content_tokens'] for r in rows], 'content_tokens'),
                **stats([r['unique_token_ratio'] for r in rows], 'unique_token_ratio'),
                **stats([r['periodic_suffix_fraction'] for r in rows], 'periodic_suffix_fraction')})
            for rank, r in enumerate(sorted(rows, key=lambda r: (-r['rep4'], r['encounter_id']))[:5], 1):
                worst_cases.append({'model': model, 'group': group, 'rep4_rank': rank,
                    **{k: r[k] for k in ('encounter_id', 'split', 'rep4', 'EOS', 'output_tokens', 'content_tokens',
                        'periodic_suffix_fraction', 'periodic_suffix_period_tokens', 'shortcut_failure_flag')}})
        valid = group_rows(model_rows, 'valid20')
        gate1 = all(r['EOS'] and not r['empty'] for r in model_rows)
        gate2 = all(not r['unexpected_tag_case'] for r in model_rows)
        median = statistics.median(r['rep4'] for r in valid)
        gate3 = median <= e1_median
        short_guard = all(not r['shortcut_failure_flag'] for r in model_rows)
        gates.append({'model': model, 'all23_nonempty_EOS': gate1, 'all23_no_unexpected_tags': gate2,
            'valid20_rep4_median_le_E1': gate3, 'valid20_rep4_median': median,
            'preserved_E1_valid20_threshold': e1_median,
            'all_three_original_gates_passed': gate1 and gate2 and gate3,
            'short_output_guard_passed': short_guard,
            'technical_readiness_passed': gate1 and gate2 and gate3 and short_guard,
            'nonEOS_ids': [r['encounter_id'] for r in model_rows if not r['EOS']],
            'tag_case_ids': [r['encounter_id'] for r in model_rows if r['unexpected_tag_case']],
            'shortcut_failure_ids': [r['encounter_id'] for r in model_rows if r['shortcut_failure_flag']]})

    metric_index = {(r['model'], r['encounter_id']): r for r in case_rows}
    paired_rows, paired_summaries = [], []
    comparisons = [(comparator, candidate) for comparator in ('E1-134', 'E2-134')
                   for candidate in MODELS if candidate != comparator]
    primary_comparisons = [('Base', 'E2-67'), ('Base', 'E2-201'), ('E2-67', 'E2-201')]
    comparisons += primary_comparisons
    assert len(comparisons) == len(set(comparisons)) == 11
    for comparator, candidate in comparisons:
        pairs = []
        for cid, c in sorted(cases.items()):
            a, b = metric_index[(comparator, cid)], metric_index[(candidate, cid)]
            transition = ('both_EOS' if a['EOS'] and b['EOS'] else
                'new_failure' if a['EOS'] and not b['EOS'] else
                'recovered' if not a['EOS'] and b['EOS'] else 'both_nonEOS')
            row = {'comparator': comparator, 'candidate': candidate, 'encounter_id': cid, 'split': c['split'],
                'EOS_transition': transition, 'comparator_EOS': a['EOS'], 'candidate_EOS': b['EOS'],
                'comparator_rep4': a['rep4'], 'candidate_rep4': b['rep4'],
                'paired_rep4_delta': b['rep4'] - a['rep4'],
                'paired_rep4_delta_percentage_points': 100 * (b['rep4'] - a['rep4']),
                'comparator_output_tokens': a['output_tokens'], 'candidate_output_tokens': b['output_tokens'],
                'paired_output_token_delta': b['output_tokens'] - a['output_tokens'],
                'candidate_to_comparator_content_length_ratio': b['content_tokens'] / a['content_tokens'] if a['content_tokens'] else None,
                'comparator_tag_count': a['tag_count'], 'candidate_tag_count': b['tag_count'],
                'comparator_shortcut_failure': a['shortcut_failure_flag'], 'candidate_shortcut_failure': b['shortcut_failure_flag'],
                'comparator_periodic_suffix_fraction': a['periodic_suffix_fraction'], 'candidate_periodic_suffix_fraction': b['periodic_suffix_fraction']}
            pairs.append(row); paired_rows.append(row)
        for group in GROUPS:
            rows = group_rows(pairs, group)
            deltas = [r['paired_rep4_delta'] for r in rows]
            med_a = statistics.median(r['comparator_rep4'] for r in rows)
            med_b = statistics.median(r['candidate_rep4'] for r in rows)
            transitions = {name: [r['encounter_id'] for r in rows if r['EOS_transition'] == name]
                           for name in ('both_EOS', 'new_failure', 'recovered', 'both_nonEOS')}
            paired_summaries.append({'comparator': comparator, 'candidate': candidate, 'group': group, 'n_pairs': len(rows),
                **{name + '_count': len(ids) for name, ids in transitions.items()},
                **{name + '_ids': ids for name, ids in transitions.items()},
                'paired_rep4_delta_mean': statistics.mean(deltas), 'paired_rep4_delta_median': statistics.median(deltas),
                'paired_rep4_delta_mean_percentage_points': 100 * statistics.mean(deltas),
                'paired_rep4_delta_median_percentage_points': 100 * statistics.median(deltas),
                'comparator_rep4_median': med_a, 'candidate_rep4_median': med_b,
                'difference_of_arm_rep4_medians': med_b - med_a,
                'difference_of_arm_rep4_medians_percentage_points': 100 * (med_b - med_a),
                'rep4_decreased_cases': sum(d < 0 for d in deltas),
                'rep4_increased_cases': sum(d > 0 for d in deltas), 'rep4_unchanged_cases': sum(d == 0 for d in deltas),
                'largest_rep4_increase_case': max(rows, key=lambda r: r['paired_rep4_delta'])['encounter_id'],
                'largest_rep4_increase': max(deltas),
                'largest_rep4_decrease_case': min(rows, key=lambda r: r['paired_rep4_delta'])['encounter_id'],
                'largest_rep4_decrease': min(deltas)})
    assert len(paired_rows) == 253 and len(paired_summaries) == 33 and len(groups) == 15 and len(gates) == 5
    csv_sets = {
        'D3B_case_metrics.csv': case_rows, 'D3B_group_summary.csv': groups,
        'D3B_engineering_gates.csv': gates, 'D3B_paired_case_metrics.csv': paired_rows,
        'D3B_paired_summary.csv': paired_summaries, 'D3B_worst_repetition_cases.csv': worst_cases,
        'D3B_independent_verification.csv': verification_rows,
    }
    summary = {'stage': 'D3-B only', 'created_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
        'verification': {'models': list(MODELS), 'new_attempts': 69, 'reused_attempts': 46,
            'combined_results': 115, 'unique_keys_complete': True, 'raw_token_request_result_files_verified': 460,
            'all_metrics_independently_recomputed': True, 'historical_raw_token_request_result_hashes_verified': 184,
            'new_result_objects_match_combined': 69, 'preserved_E1_valid20_rep4_median': e1_median,
            'new_output_tokens': completion['new_output_tokens']},
        'definitions': {
            'rep4': '1 - unique contiguous 4-token grams / all contiguous 4-token grams, after terminal EOS removal; no text/tag stripping.',
            'short_outputs': 'For compatibility rep4 is 0 when fewer than 4 content tokens exist; empty/EOS-only/<4-content outputs independently fail the shortcut guard.',
            'engineering_gates': 'All23 nonempty EOS, zero four specified literal tag types, Valid20 median rep4 no higher than preserved E1-134; plus separately reported short-output guard.',
            'periodic_tail': 'Smallest period 1..1024 with an exact suffix of at least max(256,4*period) content tokens.',
            'paired_deltas': 'Candidate minus comparator. Paired-difference median and difference of separate arm medians are different quantities.',
            'units': 'rep4 and unqualified deltas are proportions; explicitly named percentage_points fields multiply by 100.',
            'EOS_transitions': 'new_failure = comparator EOS to candidate non-EOS; recovered = comparator non-EOS to candidate EOS.',
            'length_ratios': 'Descriptive content-token ratios only; no clinical completeness assessment or automatic shortness threshold beyond the <4-token guard.',
            'scope': 'Development diagnostics: Validation20 selected/developed models; Train3 is not generalization evidence. No clinical scoring, no independent holdout claim.',
            'model_selection': 'Gate passing can nominate an exploratory candidate only; original E2-134 selection remains unchanged.',
        },
        'primary_new_model_comparisons': [{'comparator': a, 'candidate': b} for a, b in primary_comparisons],
        'all_comparison_definitions': [{'comparator': a, 'candidate': b} for a, b in comparisons],
        'group_summary': groups, 'engineering_gates': gates, 'paired_summary': paired_summaries,
        'worst_repetition_cases': worst_cases,
        'new_attempts': 69, 'retry_attempts': 0, 'optimizer_updates': 0, 'Test1_opened': False,
        'extra_experiments_started': False, 'historical_E2_selection_unchanged': True,
        'csv_row_counts': {name: len(rows) for name, rows in csv_sets.items()},
    }
    payloads = {name: csv_payload(rows) for name, rows in csv_sets.items()}
    payloads['D3B_summary.json'] = json_payload(summary)
    if plots:
        payloads.update(build_plots(case_rows, groups))
    for path, data in SOURCES.items():
        assert Path(path).read_bytes() == data, 'Source changed during independent verification: ' + path
    output_manifest = {'created_at': summary['created_at'], 'summarizer_sha256': digest(Path(__file__).read_bytes()),
        'sources': {path: {'sha256': digest(data), 'bytes': len(data)} for path, data in SOURCES.items()},
        'outputs': {name: {'sha256': digest(data), 'bytes': len(data)} for name, data in payloads.items()},
        'source_files_unchanged_at_finish': True,
        'write_policy': 'Exclusive new outputs in this isolated run; no old source modification.'}
    payloads['D3B_summary_manifest.json'] = json_payload(output_manifest)
    assert not any((RUN / name).exists() for name in payloads), 'Refuse to overwrite prior summary outputs'
    for name, data in payloads.items():
        with (RUN / name).open('xb') as handle:
            handle.write(data)
    print(json.dumps({'status': 'summary_complete', 'verified_attempts': 115,
                      'output_files': len(payloads), 'plots': plots}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plots', action='store_true', help='Also render standard two-panel PNG and PDF figures.')
    args = parser.parse_args()
    main(plots=args.plots)
