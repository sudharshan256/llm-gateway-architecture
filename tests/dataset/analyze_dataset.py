
import json
from collections import Counter, defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).parent

DATASET_FILES = {
    "training": BASE_DIR / "training.jsonl",
    "validation": BASE_DIR / "validation.jsonl",
    "testing": BASE_DIR / "testing.jsonl",
}

OUTPUT_FILE = BASE_DIR / "dataset_stats.json"

COMPLEXITY_TARGETS = {
    "simple": 500,
    "moderate": 500,
    "complex": 500,
    "advanced": 500,
}

CATEGORY_TARGETS = {
    "general_knowledge": 150,
    "coding": 200,
    "debugging": 150,
    "mathematics": 130,
    "logical_reasoning": 130,
    "creative_writing": 130,
    "research": 150,
    "data_analysis": 130,
    "technical_design": 160,
    "troubleshooting": 130,
    "planning": 130,
    "text_transformation": 130,
    "professional_tasks": 130,
    "multi_stage_workflow": 150,
}


def load_records():
    records = defaultdict(list)

    for split, filepath in DATASET_FILES.items():

        if not filepath.exists():
            print(f"Missing file: {filepath}")
            continue

        with filepath.open("r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                    records[split].append(record)

                except json.JSONDecodeError:
                    print(
                        f"Invalid JSON: {filepath.name}, "
                        f"line {line_number}"
                    )

    return records


def main():

    records = load_records()

    complexity_counts = Counter()
    category_counts = Counter()
    split_counts = {}

    cross_distribution = defaultdict(Counter)

    for split, examples in records.items():

        split_counts[split] = len(examples)

        for example in examples:

            complexity = example.get("complexity", "missing")
            category = example.get("task_category", "missing")

            complexity_counts[complexity] += 1
            category_counts[category] += 1

            cross_distribution[category][complexity] += 1

    total = sum(split_counts.values())

    print("\n========== DATASET STATISTICS ==========")

    print(f"\nTotal examples: {total}")

    print("\n--- Dataset splits ---")

    for split, count in split_counts.items():
        print(f"{split:12}: {count}")

    print("\n--- Complexity distribution ---")

    for complexity, target in COMPLEXITY_TARGETS.items():

        actual = complexity_counts[complexity]

        print(
            f"{complexity:12}: "
            f"{actual:4}/{target}"
        )

    print("\n--- Task category distribution ---")

    for category, target in CATEGORY_TARGETS.items():

        actual = category_counts[category]

        print(
            f"{category:25}: "
            f"{actual:4}/{target}"
        )

    print("\n--- Category x Complexity ---")

    for category in CATEGORY_TARGETS:

        print(f"\n{category}")

        for complexity in COMPLEXITY_TARGETS:

            count = cross_distribution[category][complexity]

            print(f"  {complexity:12}: {count}")

    stats = {
        "total_examples": total,
        "split_counts": dict(split_counts),
        "complexity_counts": dict(complexity_counts),
        "category_counts": dict(category_counts),
        "category_complexity_distribution": {
            category: dict(counts)
            for category, counts in cross_distribution.items()
        },
        "targets": {
            "complexity": COMPLEXITY_TARGETS,
            "categories": CATEGORY_TARGETS,
        },
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4)

    print("\nStatistics saved to dataset_stats.json")


if __name__ == "__main__":
    main()
