# Saved research results and provenance

All numbers below are transcribed or deterministically summarized from saved research artifacts. No model training, new inference or new evaluation experiment was performed for publication. Paths in copies are sanitized; numerical research values are preserved.

## Checkpoint losses — separate definitions

### E0 original mask

[Source table](../../model_development/protocol_v2_20261112/main_runs/lora_20261112_030949_872564/checkpoint_evaluation_20261112_041834_186085/checkpoint_scores.csv)

| Arm / step | Loss | Validation n |
|---|---:|---:|
| Base-0 | 2.027088642 | 20 |
| E0-67 | 0.996162772 | 20 |
| E0-134 | 0.946918726 | 20 |
| E0-201 | 0.967544973 | 20 |

### Common corrected mask, original template

[Source table](../../model_development/E1_padding_mask_fix_20261112_121033_287574/evaluation/checkpoint_scores.csv)

| Arm / step | Loss | Validation n |
|---|---:|---:|
| Base-0 | 2.003015041 | 20 |
| E0-134 | 0.948432982 | 20 |
| E1-67 | 0.996785700 | 20 |
| E1-134 | 0.947735846 | 20 |
| E1-201 | 0.969764948 | 20 |

The common corrected table uses 12,499 supervised tokens. The original-mask E0 result is not a corrected-mask estimate.

### No-empty-think template + corrected mask

| Arm / step | Loss | Supervised tokens |
|---|---:|---:|
| Base-0 | 1.941217661 | 12419 |
| E1-134 | 0.964984119 | 12419 |
| E2-67 | 0.981160820 | 12419 |
| E2-134 | 0.939330041 | 12419 |
| E2-201 | 0.963912785 | 12419 |
| E3-67 | 1.042288303 | 12419 |
| E3-134 | 0.973137796 | 12419 |
| E3-201 | 0.957197905 | 12419 |

[E2 source](../../model_development/E2_template_fix_20261115_preflight/evaluation/selection.json); [E3 source](../../model_development/E3_LR_20261208/analysis/summary.json).

## Online training loss by epoch

Arithmetic means of per-step batch losses; these are not full-Train fixed-checkpoint evaluations. Definitions differ for E0 vs corrected runs.

| Run | Updates | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|---:|
| E0 | 201 | 1.175940173 | 0.815184518 | 0.638955384 |
| E1 | 201 | 1.174501012 | 0.815313794 | 0.637925127 |
| E2 | 201 | 1.137579077 | 0.802083184 | 0.628999711 |
| E3 | 201 | 1.225041292 | 0.921806649 | 0.790856116 |

Each run has four online validations at 0/66/133/200 completed updates. The existing E1 graph labels this distinction. E1 token-weighted online means are 1.167830183, 0.831358089, 0.667533046; averaging batch losses produces different values.

## Initial 4096-token generation panel

| Arm | Group | n | EOS | Median rep4 (%) |
|---|---|---:|---:|---:|
| Base | all23 | 23 | 23 | 3.018868 |
| Base | valid20 | 20 | 20 | 3.181494 |
| E1-134 | all23 | 23 | 20 | 15.151515 |
| E1-134 | valid20 | 20 | 17 | 14.954230 |
| E2-67 | all23 | 23 | 8 | 89.836306 |
| E2-67 | valid20 | 20 | 8 | 90.202785 |
| E2-134 | all23 | 23 | 17 | 16.397849 |
| E2-134 | valid20 | 20 | 15 | 18.584102 |
| E2-201 | all23 | 23 | 20 | 8.346972 |
| E2-201 | valid20 | 20 | 18 | 7.848364 |
| E3_fixed134 | Validation20 | 20 | 10 | 55.327673 |
| E3_selected | Validation20 | 20 | 15 | 9.073602 |

[D3B source](../../model_development/D3B_generation_stability_20261121_013338/D3B_group_summary.csv); [E3 source](../../model_development/E3_LR_20261208/analysis/summary.json). E3_selected means step 201.

The first E1 six-case panel is a different denominator: E0 EOS 3/6, E1 6/6; median rep4 69.5535% vs 18.3872%. Test1 is another separate panel: initial Base 40/40 EOS vs E0 29/40; 11 E0 length failures. Do not blend panels or count reused generations twice.

## Padding audit

All 87 saved rows have one extra supervised padding target before correction, zero afterward, and retain prompt exclusion/first-completion/EOS inclusion. [87-row source](../../model_development/E1_padding_mask_fix_20261112_121033_287574/mask_comparison_all87.csv).

## Token preference diagnostics

D3A reference/prefix NLL, EOS preference, rank and entropy; D3C saved-prefix and follow-up comparisons; and D4 precision-aware diagnostics are provided as actual source and selected aggregate results. Their conditional next-token measures are not clinical judgments or free-generation recovery probabilities. D4-02 produced a mixed classification C. See [experimental history](../../docs/experiments.md).

## Reconciliation with earlier reports

| Earlier figure or statement | Current evidence | Explanation |
|---|---|---|
| Approximate Base 2.027 / adapted 0.948 | Original-mask Base 2.027088642; corrected Base 2.003015041 / E0 0.948432982 / E1 0.947735846 | Mask definition, then rounding; not an unexplained loss improvement |
| E0 0.946918726 vs E1 0.947735846 | Common corrected E0 is 0.948432982 | Comparing original E0 mask with corrected E1 mixes definitions |
| E1 epoch means 1.168 / 0.831 / 0.668 | Token-weighted online means | Arithmetic per-step means are 1.174501012 / 0.815313794 / 0.637925127 |
| E2 0.939330041 vs E1 0.947735846 | E1 under E2 template is 0.964984119 | Template and denominator changed: 12499 → 12419 |
| 3 December D3B rounded percentages | Saved CSV agrees when rounded to 2 decimals | No numerical conflict found for that table |
| E3 planned in 7 December handoff | 201 updates and 46 new generations recorded on 8 December | Later completed work; historical handoff remains unchanged locally |
| Human forms prepared | Latest saved audit says judgments unfilled | Preparation is not execution; earlier 14/60 user-confirmed candidates are separate |

The progress report contains private consultation material and is not redistributed. Its technical tables were compared with the current saved files; private correspondence and attachments are excluded. Differences explained above are not corrected by overwriting historical experiments.
