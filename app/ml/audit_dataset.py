
import json
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "tests" / "dataset" / "llm_gateway_dataset_1794_candidate.jsonl"

EXPECTED_COMPLEXITIES = {
    "simple", "moderate", "complex", "advanced", "uncertain"
}

REQUIRED_FIELDS = {
    "id",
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
    "split",
}


def normalize_prompt(prompt):
    """Normalize text only for duplicate detection."""
    return re.sub(r"\s+", " ", prompt.casefold()).strip()


def prompt_hash(prompt):
    normalized = normalize_prompt(prompt)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_records():
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    records = []
    errors = []

    with DATASET.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                errors.append(f"Line {line_number}: blank line")
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(
                    f"Line {line_number}: invalid JSON: {error.msg}"
                )
                continue

            if not isinstance(record, dict):
                errors.append(
                    f"Line {line_number}: record must be a JSON object"
                )
                continue

            record["_line_number"] = line_number
            records.append(record)

    return records, errors


def validate_records(records):
    errors = []
    warnings = []

    ids = {}
    prompt_locations = defaultdict(list)

    split_counts = Counter()
    complexity_counts = Counter()
    category_counts = Counter()
    split_complexity_counts = defaultdict(Counter)
    split_category_counts = defaultdict(Counter)

    for record in records:
        line = record["_line_number"]

        missing = REQUIRED_FIELDS - set(record)
        if missing:
            errors.append(
                f"Line {line}: missing fields: {sorted(missing)}"
            )

        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            errors.append(f"Line {line}: invalid or missing id")
        elif record_id in ids:
            errors.append(
                f"Line {line}: duplicate id {record_id!r}; "
                f"first seen on line {ids[record_id]}"
            )
        else:
            ids[record_id] = line

        prompt = record.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            errors.append(f"Line {line}: prompt must be non-empty text")
        else:
            prompt_locations[prompt_hash(prompt)].append({
                "line": line,
                "id": record_id,
                "split": record.get("split"),
                "prompt": normalize_prompt(prompt),
            })

        split = record.get("split")
        if split not in {"training", "validation", "testing"}:
            errors.append(f"Line {line}: invalid split {split!r}")
        else:
            split_counts[split] += 1

        complexity = record.get("complexity")
        if complexity not in EXPECTED_COMPLEXITIES:
            errors.append(
                f"Line {line}: invalid complexity {complexity!r}"
            )
        else:
            complexity_counts[complexity] += 1
            if split in {"training", "validation", "testing"}:
                split_complexity_counts[split][complexity] += 1

        category = record.get("task_category")
        if not isinstance(category, str) or not category.strip():
            errors.append(f"Line {line}: invalid task_category")
        else:
            category_counts[category] += 1
            if split in {"training", "validation", "testing"}:
                split_category_counts[split][category] += 1

        secondary = record.get("secondary_categories")
        if not isinstance(secondary, list):
            errors.append(
                f"Line {line}: secondary_categories must be a list"
            )
        elif any(not isinstance(item, str) for item in secondary):
            errors.append(
                f"Line {line}: secondary_categories must contain strings"
            )

        reasoning = record.get("reasoning_required")
        if reasoning not in {"low", "medium", "high"}:
            errors.append(
                f"Line {line}: reasoning_required must be "
                "low, medium, or high"
            )

        steps = record.get("steps_required")
        if steps not in {"single", "few", "multiple"}:
            errors.append(
                f"Line {line}: steps_required must be "
                "single, few, or multiple"
            )

        constraints = record.get("constraints_count")
        if (
            not isinstance(constraints, int)
            or isinstance(constraints, bool)
            or constraints < 0
        ):
            errors.append(
                f"Line {line}: constraints_count must be "
                "a non-negative integer"
            )

        confidence = record.get("confidence")
        if confidence not in {"low", "medium", "high"}:
            errors.append(
                f"Line {line}: confidence must be "
                "low, medium, or high"
            )

        for field in ("context_dependency", "expected_behavior"):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"Line {line}: {field} must be non-empty text"
                )

    cross_split_duplicates = []
    within_split_duplicates = []

    for occurrences in prompt_locations.values():
        if len(occurrences) < 2:
            continue

        splits = {item["split"] for item in occurrences}

        if len(splits) > 1:
            cross_split_duplicates.append(occurrences)
        else:
            within_split_duplicates.append(occurrences)

    if cross_split_duplicates:
        warnings.append(
            f"{len(cross_split_duplicates)} normalized prompt(s) "
            "appear across multiple splits."
        )

    if within_split_duplicates:
        warnings.append(
            f"{len(within_split_duplicates)} normalized prompt(s) "
            "are duplicated within a split."
        )

    return {
        "errors": errors,
        "warnings": warnings,
        "split_counts": split_counts,
        "complexity_counts": complexity_counts,
        "category_counts": category_counts,
        "split_complexity_counts": split_complexity_counts,
        "split_category_counts": split_category_counts,
        "cross_split_duplicates": cross_split_duplicates,
        "within_split_duplicates": within_split_duplicates,
    }


def print_counter(title, counter):
    print(f"\n{title}")
    print("-" * 65)

    if not counter:
        print("No records")
        return

    for label, count in sorted(counter.items()):
        print(f"{str(label):<35} {count:>8}")


def main():
    print("LLM GATEWAY DATASET INTEGRITY AUDIT")
    print("=" * 65)
    print(f"Dataset: {DATASET}")

    records, load_errors = load_records()
    report = validate_records(records)

    all_errors = load_errors + report["errors"]

    print(f"\nTotal valid JSON objects: {len(records)}")
    print(f"Total validation errors: {len(all_errors)}")

    print_counter("RECORDS BY SPLIT", report["split_counts"])
    print_counter("OVERALL COMPLEXITY DISTRIBUTION",
                   report["complexity_counts"])
    print_counter("TASK CATEGORY DISTRIBUTION",
                   report["category_counts"])

    for split in ("training", "validation", "testing"):
        print_counter(
            f"{split.upper()} COMPLEXITY DISTRIBUTION",
            report["split_complexity_counts"][split],
        )

    print("\nDUPLICATE PROMPT ANALYSIS")
    print("-" * 65)
    print(
        "Cross-split duplicate groups:",
        len(report["cross_split_duplicates"]),
    )
    print(
        "Within-split duplicate groups:",
        len(report["within_split_duplicates"]),
    )

    if report["cross_split_duplicates"]:
        print("\nCROSS-SPLIT DUPLICATE DETAILS")
        for group in report["cross_split_duplicates"][:30]:
            print()
            for item in group:
                print(
                    f"Line {item['line']} | "
                    f"ID={item['id']} | Split={item['split']}"
                )
                print(f"  {item['prompt'][:220]}")

    if report["warnings"]:
        print("\nWARNINGS")
        for warning in report["warnings"]:
            print(f"- {warning}")

    if all_errors:
        print("\nVALIDATION ERRORS")
        for error in all_errors[:100]:
            print(f"- {error}")

        if len(all_errors) > 100:
            print(f"... and {len(all_errors) - 100} more errors")

    print("\nAUDIT RESULT")
    print("=" * 65)

    if all_errors:
        print("FAIL: Dataset has structural or schema errors.")
    elif report["cross_split_duplicates"]:
        print("REVIEW: Dataset has cross-split duplicate prompts.")
    else:
        print("PASS: No structural errors or exact cross-split duplicates found.")

    print("\nThis script does not modify the dataset or model artifacts.")


if __name__ == "__main__":
    main()
