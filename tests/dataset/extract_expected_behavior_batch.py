
import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent

SOURCE = DATASET_DIR / "expected_behavior_flags.jsonl"
OUTPUT = DATASET_DIR / "expected_behavior_batch_1.jsonl"

BATCH_SIZE = 25

with SOURCE.open("r", encoding="utf-8-sig") as file:
    records = [json.loads(line) for line in file if line.strip()]

batch = records[:BATCH_SIZE]

with OUTPUT.open("w", encoding="utf-8") as file:
    for record in batch:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Total flagged records: {len(records)}")
print(f"Batch size: {len(batch)}")
print(f"Remaining records: {len(records) - len(batch)}")
print(f"Output: {OUTPUT}")
