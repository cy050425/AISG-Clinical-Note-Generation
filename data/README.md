# Data access and preparation

No ACI-Bench dialogue, reference note, generated note, per-case token stream, private evaluation workbook or model weight is distributed here. Obtain ACI-Bench from its [official source](https://github.com/wyim/aci-bench) and follow its applicable terms. This repository does not grant new rights to third-party data.

The original research used local copies corresponding to Train 67, Validation 20 and Test1 40, with no new random split. The local source did not retain upstream Git history, so an exact upstream dataset commit is unknown. Recorded source file SHA-256 values:

| Local CSV | SHA-256 |
|---|---|
| train.csv | `6c778d4ac5e6cc6f1964786f9286e8d765c210f22ed6b57f83aff8497409cea4` |
| valid.csv | `6629e89e3fb409d2b3eceab60dc7b32fe1d3fb8d4e07795039284965522aa4d0` |
| test1.csv | `5cc4008e68545f84913744a8e493a58bdf17ba7e1b7a0be46d6943d6bfca9471` |

Use a fresh local working copy. From the repository root, place authorized source files at `data/local/aci-bench/data/train.csv` and `valid.csv`. The source CSVs must contain `dialogue` and `note`. Do not change contents to force a hash match. File names in an upstream checkout may differ; inspect the official partitions before mapping them.

The actual first-stage research preprocessing script preserves the note and prefixes the dialogue with the original instruction. It writes `finetune_data/train.jsonl` and `valid.jsonl` relative to its working directory. It overwrites those outputs if they already exist, so use a fresh local data copy:

```bash
# Run from repository root; after supplying the authorized CSV files.
(cd data/local/aci-bench && python ../../preprocessing/prepare_data.py)
python model_development/protocol_v2_20261112/prepare_protocol_data.py   --output-dir model_development/protocol_v2_20261112/finetune_data
```

The V2 command requires the first-stage JSONL and verifies that the original completion and dialogue remain unchanged. It refuses an existing output directory. Its published input path is `data/local/aci-bench`, relative to repository root. Expected V2 output SHA-256: Train `4df33ffdf4938fc8e8d98f327bd11912ae9a78cb7047496dce5edd640248172a`, Validation `25b40a42d536ccb96ee4863cd07ca8fc8c1ce2b83e644430846e12000e0920ec`.

The EDA notebook separately expects `train.csv`, `valid.csv`, `clinicalnlp_taskB_test1.csv` and their corresponding `_metadata.csv` files in its `INPUT_DIR`. Set that path yourself; `OUTPUT_DIR` defaults to `eda_output`. Its historical export cell includes a text-bearing CSV: keep that local and ignored. Outputs and attachments were cleared for publication; do not commit a newly executed notebook without reviewing outputs again. Notebook seed 42 is not a dataset-splitting seed.

Data preparation commands were checked structurally and with synthetic nonclinical fixtures for the standalone preprocessing stage; the actual dataset was not regenerated for this publication. Independent final evaluation data remain a separate unresolved requirement.
