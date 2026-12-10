
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_DIR = Path(__file__).parent

DATASET_FILE = (
    DATASET_DIR / "llm_gateway_dataset_1800_cleaned.jsonl"
)

REPORT_FILE = DATASET_DIR / "semantic_audit_report.txt"
FLAGGED_FILE = DATASET_DIR / "semantic_audit_flagged.jsonl"

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

records = []

with DATASET_FILE.open("r", encoding="utf-8-sig") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        record = json.loads(line)
        record["_line_number"] = line_number
        records.append(record)

print(f"Loaded {len(records)} records.")

# --------------------------------------------------
# DIAGNOSTIC COUNTERS
# --------------------------------------------------

flags = []
complexity_by_category = defaultdict(Counter)
reasoning_by_complexity = defaultdict(Counter)
steps_by_complexity = defaultdict(Counter)

def add_flag(record, reason):
    flags.append({
        "id": record["id"],
        "line_number": record["_line_number"],
        "reason": reason,
        "prompt": record["prompt"],
        "task_category": record["task_category"],
        "complexity": record["complexity"],
        "reasoning_required": record["reasoning_required"],
        "steps_required": record["steps_required"],
        "constraints_count": record["constraints_count"],
        "context_dependency": record["context_dependency"],
        "expected_behavior": record["expected_behavior"],
        "confidence": record["confidence"]
    })

# --------------------------------------------------
# CONTEXT INDICATORS
# --------------------------------------------------

context_patterns = [
    r"\bprevious\b",
    r"\babove\b",
    r"\bbelow\b",
    r"\bprovided\b",
    r"\battached\b",
    r"\bgiven data\b",
    r"\bthese results\b",
    r"\bthis dataset\b",
    r"\bmy earlier\b",
    r"\bour earlier\b",
    r"\bcontinue\b",
    r"\baccording to\b",
    r"\bbased on the\b"
]

context_regex = re.compile(
    "|".join(context_patterns),
    re.IGNORECASE
)

# --------------------------------------------------
# AUDIT EACH RECORD
# --------------------------------------------------

for record in records:

    prompt = record["prompt"].strip()
    expected = record["expected_behavior"].strip()

    complexity = record["complexity"]
    reasoning = record["reasoning_required"]
    steps = record["steps_required"]
    category = record["task_category"]
    context = record["context_dependency"]
    confidence = record["confidence"]

    complexity_by_category[category][complexity] += 1
    reasoning_by_complexity[complexity][reasoning] += 1
    steps_by_complexity[complexity][steps] += 1

    # 1. Advanced complexity with low reasoning
    if complexity == "advanced" and reasoning == "low":
        add_flag(
            record,
            "Advanced complexity paired with low reasoning"
        )

    # 2. Simple complexity with high reasoning
    if complexity == "simple" and reasoning == "high":
        add_flag(
            record,
            "Simple complexity paired with high reasoning"
        )

    # 3. Advanced task marked as a single step
    if complexity == "advanced" and steps == "single":
        add_flag(
            record,
            "Advanced complexity paired with single-step requirement"
        )

    # 4. Simple task marked as multiple steps
    if complexity == "simple" and steps == "multiple":
        add_flag(
            record,
            "Simple complexity paired with multiple steps"
        )

    # 5. Uncertain complexity but high confidence
    if complexity == "uncertain" and confidence == "high":
        add_flag(
            record,
            "Uncertain complexity paired with high confidence"
        )

    # 6. High context dependency without an obvious reference
    if (
        context == "high"
        and not context_regex.search(prompt)
    ):
        add_flag(
            record,
            "High context dependency without an obvious context reference"
        )

    # 7. Very short prompt labelled advanced
    if complexity == "advanced" and len(prompt.split()) <= 8:
        add_flag(
            record,
            "Very short prompt labelled advanced"
        )

    # 8. Empty or unusually short expected behavior
    if len(expected.split()) < 5:
        add_flag(
            record,
            "Expected behavior contains fewer than five words"
        )

    # 9. Uncertain complexity without low confidence
    if complexity == "uncertain" and confidence == "low":
        pass  # This combination is not automatically suspicious.

# --------------------------------------------------
# WRITE FLAGGED RECORDS
# --------------------------------------------------

with FLAGGED_FILE.open("w", encoding="utf-8") as file:
    for item in flags:
        file.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )

# --------------------------------------------------
# GENERATE SUMMARY REPORT
# --------------------------------------------------

with REPORT_FILE.open("w", encoding="utf-8") as report:

    report.write("=" * 65 + "\n")
    report.write("LLM GATEWAY - SEMANTIC AUDIT DIAGNOSTICS\n")
    report.write("=" * 65 + "\n\n")

    report.write(f"Total records: {len(records)}\n")
    report.write(f"Total diagnostic flags: {len(flags)}\n\n")

    report.write("-" * 65 + "\n")
    report.write("COMPLEXITY BY CATEGORY\n")
    report.write("-" * 65 + "\n")

    for category in sorted(complexity_by_category):
        report.write(f"\n{category}\n")

        for complexity, count in sorted(
            complexity_by_category[category].items()
        ):
            report.write(f"  {complexity}: {count}\n")

    report.write("\n" + "-" * 65 + "\n")
    report.write("REASONING BY COMPLEXITY\n")
    report.write("-" * 65 + "\n")

    for complexity in sorted(reasoning_by_complexity):
        report.write(f"\n{complexity}\n")

        for reasoning, count in sorted(
            reasoning_by_complexity[complexity].items()
        ):
            report.write(f"  {reasoning}: {count}\n")

    report.write("\n" + "-" * 65 + "\n")
    report.write("STEPS BY COMPLEXITY\n")
    report.write("-" * 65 + "\n")

    for complexity in sorted(steps_by_complexity):
        report.write(f"\n{complexity}\n")

        for step, count in sorted(
            steps_by_complexity[complexity].items()
        ):
            report.write(f"  {step}: {count}\n")

    report.write("\n" + "-" * 65 + "\n")
    report.write("FLAG REASONS\n")
    report.write("-" * 65 + "\n")

    flag_counts = Counter(item["reason"] for item in flags)

    for reason, count in flag_counts.most_common():
        report.write(f"{reason}: {count}\n")

    report.write("\nDiagnostic flags are review candidates, not confirmed errors.\n")

# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 55)
print("SEMANTIC AUDIT DIAGNOSTICS COMPLETED")
print("=" * 55)

print(f"Records analysed: {len(records)}")
print(f"Diagnostic flags: {len(flags)}")

print(f"\nReport: {REPORT_FILE}")
print(f"Flagged records: {FLAGGED_FILE}")

print("\nOriginal and cleaned datasets were NOT modified.")
print("=" * 55)
