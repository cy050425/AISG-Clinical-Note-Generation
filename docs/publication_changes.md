# Public-release changes and exclusions

The source project was inspected read-only. A separate Git checkout was created from the public repository's existing main commit. Existing README purpose text and the complete Python .gitignore were retained/extended. No force push or history replacement is used.

## Changes to copied research files

- Kept original `model_development` directory names, code structure, model math, hyperparameters, result values and failure states.
- Converted project-root absolute paths to `.`; local dataset paths to `data/local/aci-bench`; model cache paths to `artifacts/models/<pinned revision>`. These paths are interpreted from repository root.
- Replaced residual private home/site-package metadata with symbolic placeholders; executable fixed site-package lookups use module-location discovery.
- Relocated the standalone original preprocessing script to `data/preprocessing`, EDA tables to `results/metrics/eda`, and selected original plots to `results/figures`.
- Removed every notebook output, execution count, attachment and incidental metadata. Analysis code remains original, apart from any path sanitation.
- Added English README/methodology/status/result/reproduction documents, supporting dependency pins, config snapshots, provenance and a publication validator. The validator is packaging code, not a new experiment.

The [source manifest](source_manifest.json) records source-relative file names, original/public SHA-256 values and transformations. Original recorded hashes inside run files were intentionally not rewritten to pretend the changed public copies were the historical source. Plot bytes are unchanged.

## Excluded from public Git

| Excluded category | Reason |
|---|---|
| ACI-Bench CSVs and prepared training data | Dataset obtained separately; no redistribution |
| Dialogues, reference/generated notes, prompts/requests containing cases | Patient-like clinical text and source-data content |
| Per-case token streams, raw logits/NPZ | Potential reconstruction of clinical text, unnecessary large artifacts |
| Model weights and LoRA adapters/checkpoints | Explicit release scope excludes weights, including small adapters |
| Evaluation workbooks, private model mapping and corpus payloads | Clinical source text, reviewer identities and blinding information |
| Faculty correspondence, attachments and institutional/private documents | Not authorized for public dissemination |
| Raw progress/final report documents | Contain consultation/private-material discussion; public methodology is newly written |
| Caches, temporary authoring/QA outputs, virtual environments, packaged archives | Unnecessary and may contain private payloads |
| Credentials, environment secrets, private computer paths | Security/privacy |

Only selected reviewed source files and aggregate research artifacts were admitted. Pattern scanning is supplemented by excluding whole text-bearing artifact classes. Not every excluded file is claimed to contain a secret. The full local inventory and preservation fingerprints are kept outside the public repository because their filenames may identify private materials.

## Licensing

No new blanket license is assigned to the project without an explicit author choice. Public GitHub availability does not itself grant unrestricted reuse. Third-party provenance and license notices are documented separately; no dataset/model redistribution rights are implied.
