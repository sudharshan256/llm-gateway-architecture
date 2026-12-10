
import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent

SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_cleaned.jsonl"
OUTPUT = DATASET_DIR / "priority_review_records.jsonl"

selected = {}
with SOURCE.open("r", encoding="utf-8-sig") as file:
    for line_number, line in enumerate(file, start=1):
        record = json.loads(line)
        complexity = record["complexity"]
        reasoning = record["reasoning_required"]
        steps = record["steps_required"]

        reasons = []

        if complexity == "advanced" and len(record["prompt"].split()) <= 8:
            reasons.append("Advanced task with very short prompt")

        if complexity == "simple" and steps == "multiple":
            reasons.append("Simple task with multiple steps")

        if complexity == "moderate" and reasoning == "high":
            reasons.append("Moderate task with high reasoning")

        if complexity == "simple" and reasoning == "medium":
            reasons.append("Simple task with medium reasoning")

        if reasons:
            record["_line_number"] = line_number
            record["_review_reasons"] = reasons
            selected[record["id"]] = record

with OUTPUT.open("w", encoding="utf-8") as file:
    for record in selected.values():
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Priority records extracted: {len(selected)}")
print(f"Output: {OUTPUT}")
