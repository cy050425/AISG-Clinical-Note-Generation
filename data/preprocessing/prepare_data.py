import csv
import json
from pathlib import Path

DATA = Path("data")
OUTPUT = Path("finetune_data")
OUTPUT.mkdir(exist_ok=True)

INSTRUCTION = (
    "You are a clinical documentation assistant. "
    "Generate an outpatient clinical note based only on "
    "the doctor-patient conversation below. "
    "Do not invent clinical facts.\n\n"
)

for source, target in [
    ("train", "train"),
    ("valid", "valid"),
]:
    records = []

    with (DATA / f"{source}.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            records.append({
                "prompt": INSTRUCTION + row["dialogue"],
                "completion": row["note"]
            })

    output_path = OUTPUT / f"{target}.jsonl"

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"{target}: {len(records)} records -> {output_path}")
