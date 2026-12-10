
import json
from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(__file__).parent / "llm_gateway_dataset_1794_candidate.jsonl"

records = []

with DATASET.open("r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))

fields = ["task_category", "complexity"]

for field in fields:
    print("\n" + "=" * 65)
    print(f"DISTRIBUTION: {field.upper()}")
    print("=" * 65)

    distributions = defaultdict(Counter)

    for record in records:
        distributions[record["split"]][record[field]] += 1

    labels = sorted({
        record[field] for record in records
    })

    print(f"{'CLASS':<25} {'TRAIN':>10} {'VALIDATION':>12} {'TEST':>10}")
    print("-" * 65)

    for label in labels:
        print(
            f"{label:<25}"
            f"{distributions['training'][label]:>10}"
            f"{distributions['validation'][label]:>12}"
            f"{distributions['testing'][label]:>10}"
        )

    print("-" * 65)

    for split in ["training", "validation", "testing"]:
        print(f"{split.title()} total: {sum(distributions[split].values())}")
