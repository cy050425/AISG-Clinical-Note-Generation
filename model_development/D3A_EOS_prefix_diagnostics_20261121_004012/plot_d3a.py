"""Render completed D3-A summaries only. No model imports, generation, or training."""
import csv
import hashlib
import io
import json
import math
import os
import statistics
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

RUN = Path(__file__).resolve().parent
MODELS = ('Base', 'E1-134', 'E2-67', 'E2-134', 'E2-201')
COLORS = {'Base': '#6B7280', 'E1-134': '#0072B2', 'E2-67': '#009E73',
          'E2-134': '#D55E00', 'E2-201': '#CC79A7'}
STAGES = ('loop_start', 'after_one_cycle', 'after_four_cycles')
OUT_NAMES = ('D3A_diagnostic_figure.png', 'D3A_diagnostic_figure.pdf',
             'D3A_diagnostic_figure_manifest.json')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def probability(row, field):
    value = float(row[field])
    assert math.isfinite(value) and 0 <= value <= 1.00001
    return value


def main():
    # A completed scoring run AND completed summary are required before plotting.
    source_bytes = {}
    for name in ('completion.json', 'D3A_summary_manifest.json', 'D3A_summary.json',
                 'D3A_reference_case_metrics.csv', 'D3A_prefix_case_metrics.csv'):
        source_bytes[name] = (RUN / name).read_bytes()
    completion = json.loads(source_bytes['completion.json'])
    manifest = json.loads(source_bytes['D3A_summary_manifest.json'])
    summary = json.loads(source_bytes['D3A_summary.json'])
    assert completion['status'] == 'complete' and completion['stage2_started'] is False
    assert summary['validation']['reference_rows'] == 115
    assert summary['validation']['prefix_rows'] == 120
    assert summary['validation']['E2_134_saved_next_argmax_matches'] == 24
    for name in ('D3A_summary.json', 'D3A_reference_case_metrics.csv', 'D3A_prefix_case_metrics.csv'):
        assert digest(source_bytes[name]) == manifest['outputs'][name]['sha256']
    refs = list(csv.DictReader(io.StringIO(source_bytes['D3A_reference_case_metrics.csv'].decode('utf-8'))))
    prefixes = list(csv.DictReader(io.StringIO(source_bytes['D3A_prefix_case_metrics.csv'].decode('utf-8'))))
    assert len(refs) == 115 and len(prefixes) == 120
    ref_key = {(r['model'], r['encounter_id']): r for r in refs if r['split'] == 'valid'}
    cases = sorted({r['encounter_id'] for r in refs if r['split'] == 'valid'})
    assert len(cases) == 20 and len(ref_key) == 100
    assert set(ref_key) == {(m, c) for m in MODELS for c in cases}
    failure_rows = [r for r in prefixes if r['group'] == 'failure']
    failure_ids = sorted({r['encounter_id'] for r in failure_rows})
    failure_key = {(r['model'], r['encounter_id'], r['position_label']): r for r in failure_rows}
    assert len(failure_ids) == 6 and len(failure_key) == 90
    assert set(failure_key) == {(m, c, s) for m in MODELS for c in failure_ids for s in STAGES}
    split_by_failure = {c: failure_key[('E2-134', c, STAGES[0])]['split'] for c in failure_ids}
    assert list(split_by_failure.values()).count('train') == 1
    assert list(split_by_failure.values()).count('valid') == 5
    eos_values = {m: [probability(ref_key[(m, c)], 'terminal_joint_EOS_probability') for c in cases]
                  for m in MODELS}
    repeat_values = {(m, c): [probability(failure_key[(m, c, s)], 'target_probability') for s in STAGES]
                     for m in MODELS for c in failure_ids}
    repeat_means = {m: [statistics.mean(repeat_values[(m, c)][j] for c in failure_ids)
                        for j in range(3)] for m in MODELS}
    assert not any((RUN / name).exists() for name in OUT_NAMES), 'Refuse to overwrite prior plots'

    os.environ['MPLCONFIGDIR'] = str(RUN / 'plot_cache')
    (RUN / 'plot_cache').mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelsize': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#9CA3AF', 'axes.labelcolor': '#263445',
        'xtick.color': '#334155', 'ytick.color': '#334155',
        'text.color': '#182B42', 'figure.facecolor': 'white',
        'savefig.facecolor': 'white', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.8, 7.8))
    fig.subplots_adjust(left=0.067, right=0.977, bottom=0.31, top=0.785, wspace=0.24)
    fig.text(0.067, 0.94, 'D3-A | End-token and repeated-prefix diagnostics',
             fontsize=19, fontweight='bold', ha='left')
    fig.text(0.067, 0.894, 'Forward scoring of existing weights and saved text; no new generated notes',
             fontsize=11, color='#526275', ha='left')

    # A: every Validation encounter is visible; bars/diamonds show medians, not CIs.
    jitter = {c: ((int(hashlib.sha256(c.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF) - 0.5) * 0.34
              for c in cases}
    for i, model in enumerate(MODELS):
        values = eos_values[model]
        ax_a.scatter([i + jitter[c] for c in cases], values, s=27,
                     color=COLORS[model], alpha=0.56, linewidths=0, zorder=3)
        median = statistics.median(values)
        ax_a.plot([i - 0.23, i + 0.23], [median, median], color='#101D2C', lw=2.1, zorder=4)
        ax_a.scatter([i], [median], marker='D', s=32, color='#101D2C', zorder=5)
    ax_a.set_title('A   Reference end: probability of either allowed EOS', loc='left', pad=26)
    ax_a.text(0, 1.03, 'Validation 20 only | one dot per encounter; black diamond = median',
              transform=ax_a.transAxes, fontsize=9.1, color='#526275', ha='left')
    ax_a.set_xticks(range(5), ['Base', 'E1\n134', 'E2\n67', 'E2\n134', 'E2\n201'])
    ax_a.set_xlim(-0.53, 4.53)
    ax_a.set_ylabel('P(EOS 151643 or 151645) at the reference end')
    ax_a.set_xlabel('Model / saved update', labelpad=9)

    # B: six outcome-selected E2 failure prefixes, aligned by relative cycle stage.
    # Thin E1/E2 trajectories reveal individual-case variability without a new success metric.
    for model in ('E1-134', 'E2-134'):
        for cid in failure_ids:
            ax_b.plot(range(3), repeat_values[(model, cid)], color=COLORS[model],
                      lw=0.8, alpha=0.18, zorder=1)
    markers = {'Base': 'o', 'E1-134': 's', 'E2-67': '^', 'E2-134': 'D', 'E2-201': 'v'}
    for model in MODELS:
        ax_b.plot(range(3), repeat_means[model], color=COLORS[model],
                  lw=2.2, marker=markers[model], markersize=6.5, label=model, zorder=4)
    ax_b.set_title('B   Repeated context: probability of the saved next token', loc='left', pad=26)
    ax_b.text(0, 1.03, 'Outcome-selected E2 prefixes | 6 failures: 1 Train + 5 Validation',
              transform=ax_b.transAxes, fontsize=9.1, color='#526275', ha='left')
    ax_b.set_xticks(range(3), ['Loop start\ns', 'One cycle later\ns + p', 'Four cycles later\ns + 4p'])
    ax_b.set_xlim(-0.12, 2.12)
    ax_b.set_ylabel('P(saved E2 next token | exact shared prefix)')
    ax_b.set_xlabel('Relative position in each saved periodic tail', labelpad=9)
    ax_b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.245), ncol=5,
                frameon=False, fontsize=8.7, handlelength=1.7, columnspacing=1.2)
    for ax in (ax_a, ax_b):
        ax.set_ylim(-0.025, 1.045)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis='y', color='#E6EBF0', linewidth=0.8, zorder=0)
        ax.tick_params(axis='both', labelsize=9.5)
    fig.text(0.067, 0.125,
             'A: teacher-forced reference boundaries. EOS probability is not free-running completion or clinical accuracy.',
             fontsize=9.3, color='#526275', ha='left')
    fig.text(0.067, 0.093,
             'B: thick lines are six-case means; faint blue/orange lines are individual E1-134/E2-134 cases. These are outcome-selected E2 prefixes, not generation success.',
             fontsize=9.0, color='#526275', ha='left')
    fig.text(0.067, 0.061,
             'Each probe scores one token at a fixed cycle phase, not a full cycle. Shared prefixes do not establish generation success or a causal mechanism.',
             fontsize=9.1, color='#526275', ha='left')

    payloads = {}
    for filename, fmt in ((OUT_NAMES[0], 'png'), (OUT_NAMES[1], 'pdf')):
        buffer = io.BytesIO()
        fig.savefig(buffer, format=fmt, dpi=180, bbox_inches='tight', pad_inches=0.22)
        payloads[filename] = buffer.getvalue()
    plt.close(fig)
    for name, data in source_bytes.items():
        assert (RUN / name).read_bytes() == data, 'Source changed during plotting: ' + name
    plot_manifest = {
        'created_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
        'plotter_sha256': digest(Path(__file__).read_bytes()),
        'sources': {name: {'sha256': digest(data), 'bytes': len(data)} for name, data in source_bytes.items()},
        'outputs': {name: {'sha256': digest(data), 'bytes': len(data)} for name, data in payloads.items()},
        'panel_A': {'population': 'Validation20', 'statistic': 'Joint allowed-EOS probability at true reference end',
                    'median_by_model': {m: statistics.median(eos_values[m]) for m in MODELS}},
        'panel_B': {'population': 'Outcome-selected E2 failure prefixes: Train1 + Validation5',
                    'cases': failure_ids, 'stages': STAGES, 'mean_saved_next_probability': repeat_means,
                    'individual_lines': ['E1-134', 'E2-134']},
        'interpretation': 'Forward-scoring development diagnostics; not generation success or clinical accuracy.',
        'new_generated_notes': 0, 'optimizer_updates': 0, 'stage2_started': False,
    }
    payloads[OUT_NAMES[2]] = (json.dumps(plot_manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    assert not any((RUN / name).exists() for name in OUT_NAMES)
    for name in OUT_NAMES:
        with (RUN / name).open('xb') as handle:
            handle.write(payloads[name])
    print(json.dumps({'status': 'plots_created', 'outputs': list(OUT_NAMES)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
