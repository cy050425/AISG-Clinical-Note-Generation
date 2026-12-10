# Environment, commands and reproduction limits

## Recorded environment

Python 3.13.5 on macOS arm64; MLX 0.32.4, MLX-LM 0.32.2, transformers 5.22.2, tokenizers 0.23.3, NumPy 2.1.3 and safetensors 0.8.0. These versions were also present in the local research environment at publication. Supporting packages in requirements.txt are publication-time observations, not a recovered historical lockfile for every run. Package imports passed in that environment; a fresh dependency installation was not attempted.

The training implementation targets Apple Silicon with MLX/Metal. E0/E1 logs report peak MLX memory around 7.107 GB (E2/E3 around 7.016 GB). This is logged MLX allocation, not total system RAM or a tested minimum hardware requirement. Exact original chip/RAM configuration is not established by the selected run manifests. No CUDA/CPU training portability is claimed.

Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`; original weight SHA-256 `2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f`. Obtain weights independently from the model provider under its terms. Published configs use `artifacts/models/<revision>` relative to repository root. Runners enforce offline loading. The E2/E3 template source records Qwen reference revision `cdbee75f17c01a7cc42f958dc650907174af0554`; it is distinct from the MLX weights revision.

## Historical command map

These are source-checked entry points, **not commands that work immediately in a fresh clone**. They were not run during publication. The experiment folders contain historical outputs and guards that intentionally reject rerunning into an occupied directory. Use an isolated new research run with separately prepared input manifests, rather than deleting historical outputs or weakening provenance assertions.

| Purpose | Entry point from repository root |
|---|---|
| E0 config check | `python model_development/protocol_v2_20261112/run_planned_training.py --check-only` |
| E0 training | same script with `--execute` |
| E0 checkpoint evaluation | `python model_development/protocol_v2_20261112/evaluate_saved_checkpoints.py --run-dir <isolated-E0-run-directory>` |
| E1 preflight / train / evaluation | `python model_development/E1_padding_mask_fix_20261112_121033_287574/preflight_e1.py`, `train_e1.py`, `evaluate_e1.py` in that same folder |
| E1 generation | `python model_development/E1_padding_mask_fix_20261112_121033_287574/stability_e1.py` |
| E2 preflight / train / evaluation / generation | `python model_development/E2_template_fix_20261115_preflight/preflight_e2.py`, `train_e2.py`, `evaluate_e2.py`, `generate_e2.py` in that folder |
| E3 preflight / train / evaluation / generation | `python model_development/E3_LR_20261208/preflight_e3.py`, `train_e3.py`, `evaluate_e3.py`, `generate_e3.py` in that folder |
| Test1 historical generation | `prepare_generation_inputs.py`, then `generate_test1.py`, then only after a valid freeze `link_references_after_freeze.py`, under `model_development/test1_v2_20261112_095944_697125/` |
| D3A/B/C and D4 | `run_d3a.py`, `run_d3b.py`, `run_d3c.py`, `run_d4.py` in the corresponding original experiment directories |

Several scripts have top-level file/model operations and no `--help` parser. Appending `--help` is not a safe dry run. Even E0's `--check-only` requires private data, tokenizer assets and provenance files. No runner's guards were removed to make a demonstration pass.

## Known reproduction blockers

- Datasets, adapters, token streams, generated notes and raw logits are intentionally excluded.
- Historical protected-file manifests reference excluded private artifacts; some planning/selection/input manifests needed by diagnostic runners are not distributed.
- Historical hashes identify the original files. Sanitized paths change public bytes, so their new hashes do not satisfy original code/config hash guards. Original values remain evidence rather than being silently rewritten.
- Per-run protection and `open('x')`/existing-output checks prevent reruns in historical directories. Preparing a future run requires an explicit new manifest/preflight, not bypassing assertions.
- `LOCAL_SITE_PACKAGES` and `LOCAL_HOME` in retained historical metadata are symbolic provenance placeholders, not filesystem locations. Executable package-location expressions were replaced with import-based discovery where present.
- Protocol v1 and diagnostic/report scripts are retained historical source; private prerequisites are not reconstructed. Colocated Python helper modules are included, but all dynamic data-file dependencies cannot be fulfilled by this public release.

## Generation and evaluation semantics

Historical generation uses the full dialogue, no system message or reference/few-shot examples, greedy temperature 0 and seed 0. The initial token cap is 4096; earlier protocols specify paired 8192 retries and halt on persistent failure. Later E3's fixed comparison has no retry sweep. Original failure statuses must be retained.

E1's corrected loss is passed in-process; plain `python -m mlx_lm.lora` does not reproduce that intervention automatically. Full checkpoint evaluation is token-weighted over 20 Validation examples. Online callbacks evaluate at 0/66/133/200 completed updates, whereas saved checkpoint evaluation uses 67/134/201.

## Publication-only verification

`python tests/validate_publication.py` checks syntax, structured-file parsing, stripped notebook outputs, local Markdown links, source-manifest hashes, configuration/log consistency and selected result denominators. It does not load a model or execute a research runner. See [validation report](validation.md) for actual executed checks and limits.
