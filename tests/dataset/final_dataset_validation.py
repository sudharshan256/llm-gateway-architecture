
import json
from pathlib import Path
from collections import Counter

DATASET = Path(__file__).parent / "llm_gateway_dataset_1794_candidate.jsonl"

EXPECTED_FIELDS = {
    "id",
    "split",
    "prompt",
    "task_category",
    "secondary_categories",
    "complexity",
    "reasoning_required",
    "steps_required",
    "constraints_count",
    "context_dependency",
    "expected_behavior",
    "confidence",
}

VALID_SPLITS = {"training", "validation", "testing"}

VALID_CATEGORIES = {
    "general_knowledge", "coding", "debugging", "mathematics",
    "logical_reasoning", "creative_writing", "research",
    "data_analysis", "technical_design", "troubleshooting",
    "planning", "text_transformation", "professional_tasks",
    "multi_stage_workflow", "other", "unknown",
}

VALID_COMPLEXITY = {
    "simple", "moderate", "complex", "advanced", "uncertain"
}

VALID_REASONING = {"low", "medium", "high"}
VALID_STEPS = {"single", "few", "multiple"}
VALID_CONTEXT = {"none", "some", "high"}
VALID_CONFIDENCE = {"high", "medium", "low"}

errors = []
records = []

if not DATASET.exists():
    raise FileNotFoundError(DATASET)

with DATASET.open("r", encoding="utf-8-sig") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            errors.append(f"Line {line_number}: blank line")
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_number}: invalid JSON - {exc}")
            continue

        records.append(record)

        if not isinstance(record, dict):
            errors.append(f"Line {line_number}: record is not an object")
            continue

        if set(record.keys()) != EXPECTED_FIELDS:
            missing = EXPECTED_FIELDS - set(record.keys())
            extra = set(record.keys()) - EXPECTED_FIELDS
            errors.append(
                f"Line {line_number}: schema mismatch "
                f"(missing={missing}, extra={extra})"
            )
            continue

        if not isinstance(record["id"], str) or not record["id"].strip():
            errors.append(f"Line {line_number}: invalid ID")

        if record["split"] not in VALID_SPLITS:
            errors.append(f"Line {line_number}: invalid split")

        if not isinstance(record["prompt"], str) or not record["prompt"].strip():
            errors.append(f"Line {line_number}: empty or invalid prompt")

        if record["task_category"] not in VALID_CATEGORIES:
            errors.append(f"Line {line_number}: invalid task_category")

        if not isinstance(record["secondary_categories"], list):
            errors.append(f"Line {line_number}: secondary_categories must be a list")
        elif not all(
            isinstance(value, str) and value in VALID_CATEGORIES
            for value in record["secondary_categories"]
        ):
            errors.append(f"Line {line_number}: invalid secondary category")

        if record["complexity"] not in VALID_COMPLEXITY:
            errors.append(f"Line {line_number}: invalid complexity")

        if record["reasoning_required"] not in VALID_REASONING:
            errors.append(f"Line {line_number}: invalid reasoning_required")

        if record["steps_required"] not in VALID_STEPS:
            errors.append(f"Line {line_number}: invalid steps_required")

        if (
            not isinstance(record["constraints_count"], int)
            or isinstance(record["constraints_count"], bool)
            or record["constraints_count"] < 0
        ):
            errors.append(f"Line {line_number}: invalid constraints_count")

        if record["context_dependency"] not in VALID_CONTEXT:
            errors.append(f"Line {line_number}: invalid context_dependency")

        if (
            not isinstance(record["expected_behavior"], str)
            or not record["expected_behavior"].strip()
        ):
            errors.append(f"Line {line_number}: invalid expected_behavior")

        if record["confidence"] not in VALID_CONFIDENCE:
            errors.append(f"Line {line_number}: invalid confidence")

# Dataset-level validation
ids = [r["id"] for r in records if isinstance(r, dict) and "id" in r]
prompts = [
    r["prompt"].strip()
    for r in records
    if isinstance(r, dict) and isinstance(r.get("prompt"), str)
]

if len(ids) != len(set(ids)):
    errors.append("Duplicate IDs detected")

if len(prompts) != len(set(prompts)):
    errors.append("Duplicate prompts detected")

if len(records) != 1794:
    errors.append(f"Expected 1794 records, found {len(records)}")

split_counts = Counter(
    r["split"] for r in records
    if isinstance(r, dict) and r.get("split") in VALID_SPLITS
)

expected_splits = {
    "training": 1400,
    "validation": 295,
    "testing": 99,
}

if split_counts != Counter(expected_splits):
    errors.append(
        f"Unexpected split distribution: {dict(split_counts)}"
    )

print("\nFINAL DATASET VALIDATION")
print("=" * 40)
print(f"Records read: {len(records)}")
print(f"Unique IDs: {len(set(ids))}")
print(f"Unique prompts: {len(set(prompts))}")
print(f"Split distribution: {dict(split_counts)}")
print(f"Validation errors: {len(errors)}")

if errors:
    print("\nERRORS:")
    for error in errors[:50]:
        print("-", error)

    if len(errors) > 50:
        print(f"... and {len(errors) - 50} more errors")

    print("\nRESULT: FAILED")
else:
    print("\nRESULT: PASSED")
    print("Dataset is structurally valid and ready for classifier evaluation.")
