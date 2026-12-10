
import json
from pathlib import Path
from collections import Counter, defaultdict

DATASET_DIR = Path(__file__).parent
SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_v3.jsonl"
REPORT = DATASET_DIR / "full_dataset_audit_report.txt"

FIELDS = [
    "task_category",
    "complexity",
    "reasoning_required",
    "steps_required",
    "context_dependency",
    "confidence",
    "split",
]

def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    records = []
    ids = set()
    prompts = set()
    duplicate_ids = []
    duplicate_prompts = []

    with SOURCE.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            record = json.loads(line)
            records.append(record)

            record_id = record["id"]
            prompt = record["prompt"].strip().lower()

            if record_id in ids:
                duplicate_ids.append((line_number, record_id))
            ids.add(record_id)

            if prompt in prompts:
                duplicate_prompts.append((line_number, record_id))
            prompts.add(prompt)

    report = []

    def add(text=""):
        report.append(str(text))

    add("=" * 65)
    add("LLM GATEWAY - FULL DATASET AUDIT")
    add("=" * 65)

    add(f"Total records: {len(records)}")
    add(f"Unique IDs: {len(ids)}")
    add(f"Unique prompts: {len(prompts)}")
    add(f"Duplicate IDs: {len(duplicate_ids)}")
    add(f"Duplicate prompts: {len(duplicate_prompts)}")

    add("\n" + "=" * 65)
    add("FIELD DISTRIBUTIONS")
    add("=" * 65)

    distributions = {}

    for field in FIELDS:
        counts = Counter(r.get(field) for r in records)
        distributions[field] = counts

        add(f"\n{field.upper()}")
        for value, count in sorted(counts.items()):
            add(f"  {value}: {count}")

    add("\n" + "=" * 65)
    add("CROSS-FIELD ANALYSIS")
    add("=" * 65)

    cross_pairs = [
        ("task_category", "complexity"),
        ("complexity", "reasoning_required"),
        ("complexity", "steps_required"),
        ("complexity", "context_dependency"),
        ("task_category", "reasoning_required"),
        ("split", "task_category"),
        ("split", "complexity"),
    ]

    for first, second in cross_pairs:
        add(f"\n{first.upper()} BY {second.upper()}")

        groups = defaultdict(Counter)

        for record in records:
            groups[record.get(first)][record.get(second)] += 1

        for group in sorted(groups, key=lambda x: str(x)):
            add(f"  {group}:")
            for value, count in sorted(
                groups[group].items(), key=lambda x: str(x[0])
            ):
                add(f"    {value}: {count}")

    add("\n" + "=" * 65)
    add("PROMPT AND EXPECTED BEHAVIOR LENGTH")
    add("=" * 65)

    prompt_lengths = [len(r["prompt"].split()) for r in records]
    behavior_lengths = [
        len(r["expected_behavior"].split()) for r in records
    ]

    for name, values in [
        ("Prompt", prompt_lengths),
        ("Expected behavior", behavior_lengths),
    ]:
        ordered = sorted(values)
        add(f"\n{name}")
        add(f"  Minimum words: {min(ordered)}")
        add(f"  Maximum words: {max(ordered)}")
        add(f"  Average words: {sum(ordered) / len(ordered):.2f}")
        add(f"  Median words: {ordered[len(ordered) // 2]}")

    add("\n" + "=" * 65)
    add("RECORD INTEGRITY")
    add("=" * 65)

    required_fields = {
        "id", "split", "prompt", "task_category",
        "secondary_categories", "complexity",
        "reasoning_required", "steps_required",
        "constraints_count", "context_dependency",
        "expected_behavior", "confidence",
    }

    missing_fields = []
    empty_prompts = []
    empty_behaviors = []

    for record in records:
        missing = required_fields - set(record.keys())

        if missing:
            missing_fields.append((record["id"], sorted(missing)))

        if not record.get("prompt", "").strip():
            empty_prompts.append(record["id"])

        if not record.get("expected_behavior", "").strip():
            empty_behaviors.append(record["id"])

    add(f"Records with missing fields: {len(missing_fields)}")
    add(f"Empty prompts: {len(empty_prompts)}")
    add(f"Empty expected behaviours: {len(empty_behaviors)}")

    add("\n" + "=" * 65)
    add("IMPORTANT")
    add("=" * 65)
    add("This report describes the dataset; it does not")
    add("automatically determine semantic correctness.")
    add("Unusual distributions are investigation candidates,")
    add("not confirmed annotation errors.")

    REPORT.write_text("\n".join(report), encoding="utf-8")

    print("FULL DATASET AUDIT COMPLETED")
    print("--------------------------------")
    print(f"Records analysed: {len(records)}")
    print(f"Unique IDs: {len(ids)}")
    print(f"Unique prompts: {len(prompts)}")
    print(f"Duplicate IDs: {len(duplicate_ids)}")
    print(f"Duplicate prompts: {len(duplicate_prompts)}")
    print(f"Report: {REPORT}")
    print("Source dataset was NOT modified.")


if __name__ == "__main__":
    main()
