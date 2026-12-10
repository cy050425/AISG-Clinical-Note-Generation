"""Read-only audit of train/valid data and existing adapters. Never reads Test1."""
import ast, csv, hashlib, importlib.metadata, json, os, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import mlx.core as mx
from mlx_lm.utils import load_tokenizer
from mlx_lm.tuner.datasets import CompletionsDataset
from mlx_lm.tuner.trainer import iterate_batches

ROOT = Path("data/local/aci-bench")
OUT = Path(__file__).resolve().parent
MODEL = Path("artifacts/models/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p, obj):
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
now = datetime.now(ZoneInfo("America/New_York"))
run = OUT / ("audit_" + now.strftime("%Y%m%d_%H%M%S_%f"))
run.mkdir()
report = {"timestamp": now.isoformat(), "source_root": str(ROOT), "test1_accessed": False,
          "python": sys.version, "executable": sys.executable,
          "versions": {p: importlib.metadata.version(p) for p in ["mlx", "mlx-lm", "transformers"]},
          "model_snapshot": MODEL.name, "splits": {}, "adapters": {}, "sha256": {}}
files = [ROOT/"prepare_data.py"]
files += [ROOT/"data"/(s+".csv") for s in ("train", "valid")]
files += [ROOT/"finetune_data"/(s+".jsonl") for s in ("train", "valid")]
for folder in sorted((ROOT/"adapters").iterdir()):
    files += list(folder.glob("*.json")) + list(folder.glob("*.safetensors"))
files += [MODEL/n for n in ("config.json", "tokenizer_config.json", "tokenizer.json")]
report["sha256"] = {str(p): sha(p) for p in files}
instruction = next(ast.literal_eval(n.value) for n in ast.parse((ROOT/"prepare_data.py").read_text()).body
                   if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "INSTRUCTION" for t in n.targets))
report["current_instruction"] = instruction
tok = load_tokenizer(MODEL, {"local_files_only": True}, eos_token_ids=151645)
all_rows, split_sets = [], {}
for split, expected in [("train", 67), ("valid", 20)]:
    with (ROOT/"data"/(split+".csv")).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f); source = list(reader); columns = reader.fieldnames
    lines = (ROOT/"finetune_data"/(split+".jsonl")).read_text().splitlines()
    assert all(line.strip() for line in lines), "Blank JSONL line"
    records = [json.loads(line) for line in lines]
    assert len(source) == len(records) == expected
    ds = CompletionsDataset(records, tok, "prompt", "completion", True)
    stats = []
    for i, (row, record) in enumerate(zip(source, records)):
        assert set(record) == {"prompt", "completion"}
        assert all(isinstance(v, str) and v.strip() for v in record.values())
        assert row["dialogue"].strip() and row["note"].strip()
        assert record == {"prompt": instruction+row["dialogue"], "completion": row["note"]}, (split, i)
        tokens, offset = ds.process(record)
        prefix = tok.apply_chat_template([{"role":"user", "content":record["prompt"]}], add_generation_prompt=True, return_dict=False)
        assert tokens[:offset] == prefix, "Inference/training prefix mismatch"
        length = len(tokens)
        stat = {"split": split, "csv_row": i+2, "encounter_id": row.get("encounter_id", row.get("ID", row.get("id", str(i+1)))),
                "total_tokens": length, "prompt_tokens": offset, "completion_and_ending_tokens": length-offset,
                "truncated_at_2048": length>2048, "zero_loss_tokens_at_2048": offset>=2048,
                "truncated_at_6144": length>6144, "zero_loss_tokens_at_6144": offset>=6144}
        stats.append(stat)
    encoded = [ds.process(r) for r in records]
    actual_masks = []
    for batch, lengths in iterate_batches(encoded, batch_size=1, max_seq_length=6144, seed=0):
        steps = mx.arange(1, batch.shape[1])
        mask = mx.logical_and(steps >= lengths[:,0:1], steps <= lengths[:,1:])
        actual_masks.append(int(mask.sum().item()))
    assert min(actual_masks)>0
    split_sets[split] = {k: set(row[k].strip() for row in source) for k in ("dialogue", "note")}
    report["splits"][split] = {"records":len(records), "csv_columns":columns, "csv_jsonl_exact_match":True,
        "mean_tokens":sum(r["total_tokens"] for r in stats)/len(stats), "max_tokens":max(r["total_tokens"] for r in stats),
        "max_prompt_tokens":max(r["prompt_tokens"] for r in stats),
        "max_completion_and_ending_tokens":max(r["completion_and_ending_tokens"] for r in stats),
        "over_2048":sum(r["truncated_at_2048"] for r in stats), "zero_loss_tokens_at_2048":sum(r["zero_loss_tokens_at_2048"] for r in stats),
        "over_6144":sum(r["truncated_at_6144"] for r in stats), "minimum_actual_mask_tokens_6144":min(actual_masks),
        "duplicate_dialogues":len(source)-len(split_sets[split]["dialogue"]), "duplicate_notes":len(source)-len(split_sets[split]["note"]),
        "training_inference_prefix_match":True}
    all_rows.extend(stats)
report["train_valid_exact_overlap"] = {k:len(split_sets["train"][k] & split_sets["valid"][k]) for k in ("dialogue", "note")}
for folder in sorted((ROOT/"adapters").iterdir()):
    config = json.loads((folder/"adapter_config.json").read_text())
    weights = mx.load(str(folder/"adapters.safetensors"))
    nonfinite = [name for name, val in weights.items() if not bool(mx.all(mx.isfinite(val)).item())]
    report["adapters"][folder.name] = {"config":config, "tensor_count":len(weights), "nonfinite_tensor_count":len(nonfinite),
        "nonfinite_tensor_names":nonfinite, "bytes":(folder/"adapters.safetensors").stat().st_size}
report["source_files_unchanged"] = all(sha(Path(p)) == digest for p,digest in report["sha256"].items())
assert report["source_files_unchanged"]
write_json(run/"audit_results.json", report)
with (run/"token_lengths_train_valid.csv").open("x", newline="", encoding="utf-8") as f:
    writer=csv.DictWriter(f, fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
with (OUT/"Model_Development_Log.jsonl").open("a", encoding="utf-8") as f:
    f.write(json.dumps({"timestamp":now.isoformat(), "event":"preflight_audit", "status":"completed", "report":str(run/"audit_results.json"),
        "test1_accessed":False, "training_executed":False, "source_files_unchanged":True}, ensure_ascii=False)+"\n")
print(json.dumps({"report":str(run/"audit_results.json"), "splits":report["splits"], "overlap":report["train_valid_exact_overlap"],
    "adapters":{k:{j:v[j] for j in ("tensor_count","nonfinite_tensor_count")} for k,v in report["adapters"].items()},
    "source_files_unchanged":report["source_files_unchanged"]}, ensure_ascii=False, indent=2))
