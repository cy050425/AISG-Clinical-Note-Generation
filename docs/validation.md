# Publication verification — 10 December 2026

## Executed checks

- Python sources parsed and compiled without importing historical research runners; JSON/JSONL parsed. Colocated helper imports checked structurally.
- Original notebook: all outputs/counts/attachments cleared; 23 code cells transformed for IPython magics and compiled, never executed.
- Existing research Python 3.13.5 environment: imports passed for NumPy, pandas, SciPy, Matplotlib, seaborn, PyYAML, psutil, MLX core/nn, MLX-LM, transformers, tokenizers, safetensors, nbformat and pyarrow. No model loaded.
- Actual original and V2 preprocessing scripts passed in isolated temporary directories with 67/20 synthetic nonclinical fixtures; prompt/target preservation checked. No actual dataset regenerated.
- Four training logs checked for iterations 1–201, finite loss and online validations at 0/66/133/200. Config snapshots matched colocated files. Mask audit checked 87 before / 0 after and prompt/first-target/EOS boundaries. Selected losses and E3 denominators cross-checked.
- Human evaluation workbook bytes matched all five saved audit hashes; that audit states human judgments unfilled. Workbooks and private content were not published.
- Local Markdown links checked; selected official dataset/model/library reference URLs opened. No claim that every external URL or Markdown renderer was exhaustively tested.
- All admitted text files scanned for private home/absolute-path, email/contact and recognizable credential patterns. Text-bearing clinical artifacts excluded by allowlist. Three existing PNGs visually inspected; no clinical prose or personal identifiers observed. No file exceeds 5 MiB.
- Original/public copied-file hashes tracked in source_manifest.json. Original source hash comparison and final preservation report are retained.

## Not executed / limits

No fresh pip install, complete notebook execution, model loading, forward scoring, generation, fine-tuning, fresh benchmark, clinical scoring or expert evaluation. Top-level runner import tests were intentionally not used because some runners read private inputs or execute work on import. Installed dependency imports do not prove end-to-end reproducibility. Missing private data/weights, omitted diagnostic input manifests, changed public-path hashes and existing-output guards remain documented blockers.

This validator is not a substitute for an independent security audit. Pattern scanning cannot prove absence of every sensitive fact; the stronger control is excluding all clinical text-bearing artifact classes. Numerical checks validate stored records, not scientific generalization.

Run `python tests/validate_publication.py` from repository root. Machine-readable check counts are in [publication_checks.json](publication_checks.json).
