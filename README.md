# AISG Clinical Note Generation

Evaluating the impact of fine-tuning small language models on clinical note generation, factual accuracy, and safety.

## 1. Project Overview

This AI for Social Good research project studies outpatient clinical-note generation with a small open-weight language model and LoRA supervised fine-tuning (SFT). This repository publishes the **actual research implementation, saved technical results, and evaluation methodology**, including failed runs and corrections. Publication snapshot: **10 December 2026**.

**Main finding:** SFT reduced reference-token validation loss, but repetition and incomplete generation persisted. **Clinical accuracy or safety improvement has not been established.** No independent final clinical evaluation or completed clinician scoring is reported.

“Base” throughout means **`mlx-community/Qwen3-4B-Instruct-2507-4bit` without this project's LoRA adapter**. It does not mean a pretrained-only Qwen3-4B base checkpoint. E0, E1, E2 and the later E3 each completed 201 training updates; generation/evaluation completion differs by stage. See the [implementation status](docs/research_status.md).

## 2. Research Motivation

Clinical-note generation must preserve what the conversation supports, avoid invented facts, and represent relevant information completely. A compact locally runnable model offers a research route toward accessible documentation tools. Affordability, privacy benefits, clinician time savings, and workflow impact remain motivations rather than measured outcomes.

## 3. Research Questions

- Does SFT improve factual accuracy and safety compared with the unadapted instruction model? **Still unanswered clinically.**
- How do a padding-loss boundary correction and assistant-template changes affect loss and generation stability?
- Does lower validation loss imply more reliable generation? The saved results show that these measures can diverge.
- Can learning-rate reduction or conditional token-preference diagnostics explain persistent repetition? E3 and D3/D4 provide mixed/negative technical evidence, not a causal explanation.
- Future question: how do structured prompting and SFT interact in a prospectively fixed 2×2 comparison?

## 4. Dataset and Data Split

The selected ACI-Bench partitions contain **127 encounters: Train 67, Validation 20, Test1 40**. The research used existing partitions, not a newly randomized split. EDA seed 42 controls jitter/bootstrap; training seed is 0.

| Partition | Encounters | ACI | Virtassist | Virtscribe | Role |
|---|---:|---:|---:|---:|---|
| Train | 67 | 35 | 20 | 12 | LoRA fitting and selected diagnostics |
| Validation | 20 | 11 | 5 | 4 | Prompt development, checkpoint selection and diagnostics |
| Test1 | 40 | 22 | 10 | 8 | Previously exposed during EDA, reference review and E0 failure analysis |

**Test1 is not an untouched final holdout.** A generation run's `reference_read=false` does not erase earlier reference exposure. No completed independent final evaluation was found. [Data preparation](data/README.md) and [exposure history](docs/evaluation_framework.md) explain the implications. ACI-Bench dialogues, notes and generated patient-like text are **not redistributed**; obtain data from the [official repository](https://github.com/wyim/aci-bench).

![Existing partition-composition plot](results/figures/eda_partition_composition.png)

## 5. Exploratory Data Analysis

The [original EDA notebook, with all outputs removed](notebooks/eda_aci_bench.ipynb), analyzes lengths, turns, source styles, section prevalence, quality checks and split comparability. [Saved aggregate tables](results/metrics/eda/) are included. Across ACI/Virtassist/Virtscribe, mean note length was approximately **405/406/488 words**, and mean section count **8.82/5.57/9.21**. Exact dialogue/ID duplicates and empty dialogue/note counts were zero in the saved audit; this does not exclude near duplicates or shared scenarios.

EDA token counts are a calibrated character-based proxy. A separate actual-tokenizer audit found maximum Train/Validation sequence lengths of 4,609/3,198, below the training cap of 6,144. Metadata/header normalization in EDA was not a clinical correction of training notes.

![Existing EDA length and structure plot](results/figures/eda_length_by_style.png)

## 6. Research Pipeline

```mermaid
flowchart TD
    A[Obtain ACI-Bench separately] --> B[Existing Train 67 / Validation 20 / Test1 40]
    B --> C[EDA and prompt-completion preprocessing]
    C --> D[Pinned Qwen3-4B Instruct 4-bit]
    D --> E0[E0: original loss mask]
    D --> E1[E1: corrected padding boundary]
    D --> E2[E2: corrected mask + no-empty-think template]
    D --> E3[E3: E2 setup + half learning rate]
    E0 --> F[Saved-checkpoint validation]
    E1 --> F
    E2 --> F
    E3 --> F
    F --> G[Greedy generation: EOS, length, repetition, tags]
    G --> H[D3/D4 conditional token-preference diagnostics]
    G --> I[Human evaluation framework and prepared forms]
    I --> J[Independent expert clinical evaluation: pending]
    B --> K[Test1 exposure recorded: not an untouched holdout]
```

## 7. Model Architecture and Fine-tuning

The model is the MLX 4-bit conversion of Qwen3-4B-Instruct-2507, pinned to revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. LoRA adapts the last 16 layers with rank 8, scale 20 and dropout 0. Each experiment starts fresh from the same Base rather than resuming the previous adapter.

Common settings: Adam, batch size 1, gradient accumulation 1, 201 updates (67 examples × 3 epochs), maximum sequence length 6,144, prompt masking, gradient checkpointing, seed 0, and saved checkpoints at 67/134/201. E0–E2 learning rate is `1e-5`; E3 uses `5e-6`. [Environment and commands](docs/reproducibility.md) distinguish historical execution from checks performed for this release.

## 8. E0 / E1 / E2 Experimental Design

| Experiment | Change | Training | Historical loss-selected checkpoint |
|---|---|---|---:|
| E0 | Initial LoRA pipeline and original inclusive padding boundary | 201/201 | 134 |
| E1 | Correct boundary, preserve other experimental conditions | 201/201 | 134 |
| E2 | Retain E1 correction; remove inserted empty think block | 201/201 | 134 |
| E3, later extension | Retain E2 setup; halve learning rate | 201/201 | 201 |

E2 was motivated by residual repetition and template artifacts after E1. It is an incremental intervention after E1, not a clean template-only contrast with E0. E3 was subsequently run on 8 December; its negative/mixed results did not change historical E2 selection or the original submitted primary E0 comparison. Selection uses minimum full-Validation loss, choosing the earliest step within absolute 0.0001 of the minimum.

## 9. Padding Loss Mask Issue and Correction

After shifting the target sequence, the original condition included the first padded target. E1 changed the upper boundary from `steps <= lengths[:, 1:]` to `steps < lengths[:, 1:]`. Saved checks across all 87 Train+Validation records show **87/87 affected before and 0/87 after**, while prompt exclusion, first-completion inclusion and EOS inclusion hold.

The [actual corrected loss](model_development/E1_padding_mask_fix_20261112_121033_287574/corrected_loss.py) is injected by the experiment wrapper. The installed MLX-LM source was not globally patched; a plain MLX-LM CLI must not be assumed to use the correction. The mask bug was confirmed, but it is not proven to be the sole cause of repeated generation. [Experiment details](docs/experiments.md) preserve the other known issues and stopped runs.

## 10. Experimental Results

### Common corrected mask, original template — Validation 20 / 12,499 supervised tokens

| Model | Saved-checkpoint validation loss |
|---|---:|
| Base | 2.003015041 |
| E0-134 | 0.948432982 |
| E1-134 | 0.947735846 |

These are token-weighted cross-entropy values. E1 is approximately 52.68% below Base, but differs from E0 by only −0.000697136. Neither number establishes clinical benefit or significance. The older Base loss **2.027088642** used the original mask; it is not the corrected Base value. [Full results and reconciliation](results/summaries/RESULTS.md).

![Existing E1 training and validation curves](results/figures/e1_loss_curves.png)

### No-empty-think template + corrected mask — Validation 20 / 12,419 supervised tokens

| Model | Loss |
|---|---:|
| Base | 1.941217661 |
| E1-134 | 0.964984119 |
| E2-67 / E2-134 / E2-201 | 0.981160820 / 0.939330041 / 0.963912785 |
| E3-67 / E3-134 / E3-201 | 1.042288303 / 0.973137796 / 0.957197905 |

Do not merge the two loss tables into a single comparable series: serialization and supervised-token denominators differ.

### Generation stability at 4,096 new tokens

The later fixed panel contains 3 Train and 20 Validation cases. Rows reuse saved generations where specified; these are not independent new samples.

| Model | EOS / all 23 | EOS / Validation 20 | Validation median rep4 |
|---|---:|---:|---:|
| Base | 23/23 | 20/20 | 3.18% |
| E1-134 | 20/23 | 17/20 | 14.95% |
| E2-67 | 8/23 | 8/20 | 90.20% |
| E2-134 | 17/23 | 15/20 | 18.58% |
| E2-201 | 20/23 | 18/20 | 7.85% |
| E3-134 | 12/23 | 10/20 | 55.33% |
| E3-201 | 15/23 | 15/20 | 9.07% |

`rep4 = 1 − distinct contiguous 4-token grams / all contiguous 4-token grams`, excluding terminal EOS. EOS and repetition are technical measures, not clinical accuracy. E1 produced unexpected tags in all 23 cases; E2 removed those tags but retained failures. E3 did not pass all technical gates and was not adopted. Conditional D3/D4 prefix scores do not demonstrate that a model will reach or escape those contexts during free generation.

## 11. Clinical Note Evaluation Framework

The research distinguishes dialogue-supported facts from reference-only content, and proposes review of hallucination, omission, contradiction, negation, repetition and incompleteness. The latest prepared package is a **non-clinician source-fidelity pilot**, with 4 calibration and 4 application encounters; saved audit evidence records unfilled human judgments. Earlier Train development review confirmed 14 of 60 candidate rows, with 46 pending. These are neither 14 clinician-rated notes nor 14 confirmed clinical errors.

Clinician severity/adjudication, independent final scoring, and a demonstrated clinical accuracy/safety effect remain incomplete. The original six-domain 0–6 primary endpoint and later error-category pilot are different frameworks; no implicit endpoint replacement is made. See [evaluation roles, denominators and status](docs/evaluation_framework.md).

## 12. Installation and Usage

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/validate_publication.py
```

Dependency versions come from the recorded research environment. Installation in a fresh environment was **not** tested. The publication validator uses only the Python standard library and does not load models, generate notes or train.

Start with [data preparation](data/README.md), then [environment, historical training/inference/evaluation commands, and known blockers](docs/reproducibility.md). The historical runners retain provenance checks, missing-private-input failures and output-overwrite guards. This is a documented research source release, **not a turnkey reproduction bundle**. Do not run training merely to inspect this repository.

## 13. Repository Structure

```text
AISG-Clinical-Note-Generation/
├── README.md / requirements.txt / .gitignore
├── data/                 data access instructions + actual preprocessing script
├── notebooks/            original EDA notebook, cleared outputs
├── configs/              E0/E1/E2/E3 saved config snapshots
├── model_development/    original experiment hierarchy and colocated dependencies
│   ├── protocol_v1_20261112/ and protocol_v2_20261112/
│   ├── E1_padding_mask_fix_20261112_121033_287574/
│   ├── E2_template_fix_20261115_preflight/
│   ├── E3_LR_20261208/
│   ├── D3*/ and E3_D4_PREFIX_*/
│   └── test1_*/ and pipeline_audit_*/
├── results/              aggregate EDA tables, original figures and result synthesis
├── docs/                 methodology, status, provenance, exclusions and validation
└── tests/                publication checks only
```

The existing `model_development` layout is deliberately retained instead of separating interdependent scripts into newly invented training/inference/evaluation modules. [Code map](docs/code_map.md) provides those entry points; [complete file inventory](docs/FILE_INVENTORY.md) lists every published file.

## 14. Limitations

Single training seed, 67 training examples and repeated use of Validation limit generalization. Test1 has development exposure. Several long-output retry protocols halted; successful outputs alone must not define the denominator. Some exact historical initialization/order evidence is missing. Public data, weights, clinical text, token streams and private material are excluded. Path sanitation means historical source-file hashes are not hashes of the public copies; both are documented in the [source manifest](docs/source_manifest.json). Lower loss, EOS completion and conditional token preferences cannot substitute for clinical assessment.

## 15. Future Work

Freeze amendments, endpoints and exposure history; establish an independent unused evaluation set; obtain clinician participation for severity and adjudication; complete and report independent pre-consensus ratings; then consider multi-seed, external validation and structured-prompt × SFT experiments. No new training or model experiment was run to prepare this repository.

## 16. References

- [ACI-Bench official dataset repository](https://github.com/wyim/aci-bench) and [dataset paper](https://doi.org/10.1038/s41597-023-02487-3).
- [Qwen3-4B-Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [MLX 4-bit model](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit).
- [MLX-LM](https://github.com/ml-explore/mlx-lm) and [LoRA](https://arxiv.org/abs/2106.09685).
- Local primary evidence is linked in [results](results/summaries/RESULTS.md), [provenance](docs/source_manifest.json) and [validation](docs/validation.md). See [third-party notices](docs/THIRD_PARTY_NOTICES.md).
