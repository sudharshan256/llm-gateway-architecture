
import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent
SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_raw.jsonl"
OUTPUT = DATASET_DIR / "invalid_reasoning_records.jsonl"

valid_values = {"low", "medium", "high"}

invalid_records = []

with SOURCE.open("r", encoding="utf-8-sig") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        record = json.loads(line)

        if record.get("reasoning_required") not in valid_values:
            invalid_records.append({
                "line_number": line_number,
                "record": record
            })

with OUTPUT.open("w", encoding="utf-8") as file:
    for item in invalid_records:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Invalid records found: {len(invalid_records)}")
print(f"Review file created: {OUTPUT}")
