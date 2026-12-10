
import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent

SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_v2.jsonl"
OUTPUT = DATASET_DIR / "expected_behavior_flags.jsonl"

MIN_WORDS = 5

flagged = []

with SOURCE.open("r", encoding="utf-8-sig") as file:
    for line_number, line in enumerate(file, start=1):
        record = json.loads(line)

        behavior = record.get("expected_behavior", "")
        word_count = len(behavior.split())

        if word_count < MIN_WORDS:
            flagged.append({
                "id": record["id"],
                "task_category": record["task_category"],
                "complexity": record["complexity"],
                "prompt": record["prompt"],
                "expected_behavior": behavior,
                "word_count": word_count,
                "line_number": line_number,
            })

with OUTPUT.open("w", encoding="utf-8") as file:
    for record in flagged:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

print("EXPECTED BEHAVIOR EXTRACTION COMPLETED")
print("--------------------------------------")
print(f"Records flagged: {len(flagged)}")
print(f"Output: {OUTPUT}")
print("Source dataset was NOT modified.")
