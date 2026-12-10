
import json
from pathlib import Path
from collections import Counter, defaultdict

import joblib

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "tests" / "dataset" / "llm_gateway_dataset_1794_candidate.jsonl"

MODEL = ROOT / "app" / "ml" / "artifacts" / "complexity_classifier.joblib"

with DATASET.open("r", encoding="utf-8") as file:
    records = [json.loads(line) for line in file if line.strip()]

validation = [
    r for r in records
    if r["split"] == "validation"
    and r["complexity"] != "uncertain"
]

model = joblib.load(MODEL)

predictions = model.predict([r["prompt"] for r in validation])

# Error counts by actual and predicted complexity.
confusions = Counter()
category_errors = defaultdict(Counter)
category_totals = Counter()

for record, predicted in zip(validation, predictions):
    actual = record["complexity"]
    category = record["task_category"]

    category_totals[category] += 1

    if actual != predicted:
        confusions[(actual, str(predicted))] += 1
        category_errors[category]["errors"] += 1

print("\nERRORS BY ACTUAL -> PREDICTED")
print("=" * 55)

for (actual, predicted), count in confusions.most_common():
    print(f"{actual:<12} -> {predicted:<12}: {count}")

print("\nERRORS BY TASK CATEGORY")
print("=" * 55)

for category, total in sorted(category_totals.items()):
    errors = category_errors[category]["errors"]
    correct = total - errors
    error_rate = errors / total * 100

    print(
        f"{category:<25} "
        f"correct={correct:>3} "
        f"errors={errors:>3} "
        f"total={total:>3} "
        f"error_rate={error_rate:>5.1f}%"
    )

print("\nTOTAL ERRORS:", sum(confusions.values()))
print("VALIDATION EXAMPLES:", len(validation))
print("\nNo dataset records were modified.")
print("Testing data was not used.")
