# Code map

The original directory hierarchy is retained so colocated imports and `__file__`-relative dependencies remain meaningful. Configuration snapshots in `configs/` are documentary copies; the original scripts read colocated configurations.

| Research function | Actual published source |
|---|---|
| Original CSV → prompt/completion | [prepare_data.py](../data/preprocessing/prepare_data.py) |
| V2 prompt-preserving preparation | [prepare_protocol_data.py](../model_development/protocol_v2_20261112/prepare_protocol_data.py) |
| EDA | [original cleared notebook](../notebooks/eda_aci_bench.ipynb) |
| E0 training / selection | [training](../model_development/protocol_v2_20261112/run_planned_training.py), [evaluation](../model_development/protocol_v2_20261112/evaluate_saved_checkpoints.py) |
| E1 corrected training | [training](../model_development/E1_padding_mask_fix_20261112_121033_287574/train_e1.py), [loss](../model_development/E1_padding_mask_fix_20261112_121033_287574/corrected_loss.py), [preflight](../model_development/E1_padding_mask_fix_20261112_121033_287574/preflight_e1.py) |
| E1 inference and evaluation | [stability](../model_development/E1_padding_mask_fix_20261112_121033_287574/stability_e1.py), [evaluation](../model_development/E1_padding_mask_fix_20261112_121033_287574/evaluate_e1.py) |
| E2 | [train](../model_development/E2_template_fix_20261115_preflight/train_e2.py), [generate](../model_development/E2_template_fix_20261115_preflight/generate_e2.py), [evaluate](../model_development/E2_template_fix_20261115_preflight/evaluate_e2.py) |
| E3 | [train](../model_development/E3_LR_20261208/train_e3.py), [generate](../model_development/E3_LR_20261208/generate_e3.py), [analyze saved results](../model_development/E3_LR_20261208/analyze_e3_results.py) |
| Test1 inference / reference-join stages | [generation](../model_development/test1_v2_20261112_095944_697125/generate_test1.py), [join](../model_development/test1_v2_20261112_095944_697125/link_references_after_freeze.py) |
| Repetition analysis | [analyze_outputs.py](../model_development/test1_failure_analysis_20261112_110619_961412/analyze_outputs.py) |
| Token preferences | [D3A](../model_development/D3A_EOS_prefix_diagnostics_20261121_004012/run_d3a.py), [D3C](../model_development/D3C_saved_prefix_trajectory_20261122_043410/run_d3c.py) |
| Generation stability | [D3B](../model_development/D3B_generation_stability_20261121_013338/run_d3b.py) |
| D4 stopped and revised diagnostics | [D4-01](../model_development/E3_D4_PREFIX_01_20261208/run_d4.py), [D4-02](../model_development/E3_D4_PREFIX_02_20261208/run_d4.py) |

See [reproduction limits](reproducibility.md) before executing any historical source. No missing clinical scorer or new model-training implementation was invented for the release.
