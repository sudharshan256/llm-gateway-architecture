
import json
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(__file__).parent
DATASET_FILE = DATASET_DIR / "llm_gateway_dataset_1800_v3.jsonl"

VALID_SPLITS = {"training", "validation", "testing"}

VALID_CATEGORIES = {
    "general_knowledge", "coding", "debugging", "mathematics",
    "logical_reasoning", "creative_writing", "research",
    "data_analysis", "technical_design", "troubleshooting",
    "planning", "text_transformation", "professional_tasks",
    "multi_stage_workflow", "other", "unknown"
}

VALID_COMPLEXITIES = {
    "simple", "moderate", "complex", "advanced", "uncertain"
}

VALID_REASONING = {"low", "medium", "high"}
VALID_STEPS = {"single", "few", "multiple"}
VALID_CONTEXT = {"none", "some", "high"}
VALID_CONFIDENCE = {"high", "medium", "low"}

REQUIRED_FIELDS = {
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
    "confidence"
}


def validate_record(record, line_number):
    errors = []

    missing = REQUIRED_FIELDS - set(record.keys())
    extra = set(record.keys()) - REQUIRED_FIELDS

    if missing:
        errors.append(f"Missing fields: {sorted(missing)}")

    if extra:
        errors.append(f"Unexpected fields: {sorted(extra)}")

    if not isinstance(record.get("id"), str) or not record["id"].strip():
        errors.append("ID must be a non-empty string.")

    if record.get("split") not in VALID_SPLITS:
        errors.append("Invalid split.")

    if not isinstance(record.get("prompt"), str) or not record["prompt"].strip():
        errors.append("Prompt must be a non-empty string.")

    if record.get("task_category") not in VALID_CATEGORIES:
        errors.append("Invalid task category.")

    if record.get("complexity") not in VALID_COMPLEXITIES:
        errors.append("Invalid complexity.")

    secondary = record.get("secondary_categories")

    if not isinstance(secondary, list):
        errors.append("secondary_categories must be a list.")
    else:
        if any(not isinstance(c, str) or c not in VALID_CATEGORIES
               for c in secondary):
            errors.append("Invalid secondary category.")

        if len(secondary) != len(set(secondary)):
            errors.append("Duplicate secondary categories.")

        if record.get("task_category") in secondary:
            errors.append("Primary category repeated as secondary category.")

        if record.get("reasoning_required") not in VALID_REASONING:
            errors.append(
                f"Invalid reasoning_required: "
                f"{record.get('reasoning_required')!r}"
            )

    if record.get("steps_required") not in VALID_STEPS:
        errors.append("Invalid steps_required.")

    if record.get("context_dependency") not in VALID_CONTEXT:
        errors.append("Invalid context_dependency.")

    if record.get("confidence") not in VALID_CONFIDENCE:
        errors.append("Invalid confidence.")

    constraints = record.get("constraints_count")

    if isinstance(constraints, bool) or not isinstance(constraints, int) or constraints < 0:
        errors.append("constraints_count must be a non-negative integer.")

    expected = record.get("expected_behavior")

    if not isinstance(expected, str) or not expected.strip():
        errors.append("expected_behavior must be a non-empty string.")

    return errors


def main():
    print("=" * 55)
    print("LLM GATEWAY DATASET - STRUCTURAL VALIDATION")
    print("=" * 55)

    if not DATASET_FILE.exists():
        print(f"\nERROR: File not found: {DATASET_FILE}")
        return

    total = 0
    errors_found = 0
    blank_lines = 0

    ids = set()
    prompts = set()

    split_counts = Counter()
    category_counts = Counter()
    complexity_counts = Counter()
    reasoning_counts = Counter()
    steps_counts = Counter()
    context_counts = Counter()
    confidence_counts = Counter()

    with DATASET_FILE.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                blank_lines += 1
                continue

            total += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                print(f"\nLine {line_number}: Invalid JSON - {error}")
                errors_found += 1
                continue

            if not isinstance(record, dict):
                print(f"\nLine {line_number}: Expected a JSON object.")
                errors_found += 1
                continue

            record_errors = validate_record(record, line_number)

            for error in record_errors:
                print(f"\nLine {line_number}: {error}")
                errors_found += 1

            record_id = record.get("id")

            if isinstance(record_id, str) and record_id:
                if record_id in ids:
                    print(f"\nLine {line_number}: Duplicate ID: {record_id}")
                    errors_found += 1
                ids.add(record_id)

            prompt = record.get("prompt")

            if isinstance(prompt, str) and prompt.strip():
                normalized = " ".join(prompt.lower().split())

                if normalized in prompts:
                    print(f"\nLine {line_number}: Duplicate prompt detected.")
                    errors_found += 1

                prompts.add(normalized)

            if record.get("split") in VALID_SPLITS:
                split_counts[record["split"]] += 1

            if record.get("task_category") in VALID_CATEGORIES:
                category_counts[record["task_category"]] += 1

            if record.get("complexity") in VALID_COMPLEXITIES:
                complexity_counts[record["complexity"]] += 1

            if record.get("reasoning_required") in VALID_REASONING:
                reasoning_counts[record["reasoning_required"]] += 1

            if record.get("steps_required") in VALID_STEPS:
                steps_counts[record["steps_required"]] += 1

            if record.get("context_dependency") in VALID_CONTEXT:
                context_counts[record["context_dependency"]] += 1

            if record.get("confidence") in VALID_CONFIDENCE:
                confidence_counts[record["confidence"]] += 1

    print("\n" + "=" * 55)
    print("DATASET SUMMARY")
    print("=" * 55)

    print(f"Total records: {total}")
    print(f"Unique IDs: {len(ids)}")
    print(f"Unique prompts: {len(prompts)}")
    print(f"Blank lines: {blank_lines}")
    print(f"Errors found: {errors_found}")

    def show_counts(title, counts):
        print(f"\n{title}:")
        for key, value in sorted(counts.items()):
            print(f"  {key}: {value}")

    show_counts("SPLIT DISTRIBUTION", split_counts)
    show_counts("CATEGORY DISTRIBUTION", category_counts)
    show_counts("COMPLEXITY DISTRIBUTION", complexity_counts)
    show_counts("REASONING DISTRIBUTION", reasoning_counts)
    show_counts("STEPS DISTRIBUTION", steps_counts)
    show_counts("CONTEXT DISTRIBUTION", context_counts)
    show_counts("CONFIDENCE DISTRIBUTION", confidence_counts)

    print("\n" + "=" * 55)

    if errors_found == 0:
        print("STRUCTURAL VALIDATION PASSED")
    else:
        print("STRUCTURAL VALIDATION FAILED")

    print("=" * 55)


if __name__ == "__main__":
    main()
