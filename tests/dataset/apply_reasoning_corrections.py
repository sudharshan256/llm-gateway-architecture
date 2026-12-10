
import json
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

DATASET_DIR = Path(__file__).parent

SOURCE_FILE = DATASET_DIR / "llm_gateway_dataset_1800_raw.jsonl"
OUTPUT_FILE = DATASET_DIR / "llm_gateway_dataset_1800_cleaned.jsonl"
LOG_FILE = DATASET_DIR / "reasoning_correction_log.jsonl"


# --------------------------------------------------
# APPROVED REASONING CORRECTIONS
# --------------------------------------------------

CORRECTIONS = {
    "RT0452": "low",
    "RT0462": "low",
    "RT0469": "low",
    "RT0474": "low",
    "RT0489": "low",
    "RT0490": "medium",
    "RT0499": "medium",
    "RT0652": "low",
    "RT0662": "low",
    "RT0669": "low",
    "RT0674": "low",
    "RT0682": "medium",
    "RT0691": "low",
    "RT0699": "low",
    "RT0852": "medium",
    "RT0862": "medium",
    "RT0869": "low",
    "RT0874": "medium",
    "RT0882": "low",
    "RT0891": "medium",
    "RT0899": "low",
    "RT1052": "low",
    "RT1062": "medium",
    "RT1074": "low",
    "RT1082": "low",
    "RT1091": "medium",
    "RT1099": "low",
    "RT1252": "low",
    "RT1262": "low",
    "RT1269": "low",
    "RT1274": "low",
    "RT1282": "low",
    "RT1291": "low",
    "RT1299": "low",
    "RT1460": "low",
    "RT1472": "medium",
    "RT1483": "low",
    "RT1493": "low",
    "RT1636": "medium",
    "RT1736": "low",
}


# --------------------------------------------------
# SAFETY CHECKS
# --------------------------------------------------

if not SOURCE_FILE.exists():
    raise FileNotFoundError(
        f"Raw dataset not found: {SOURCE_FILE}"
    )

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Cleaned dataset already exists: {OUTPUT_FILE}\n"
        "Rename or back up the existing file before running again."
    )

if LOG_FILE.exists():
    raise FileExistsError(
        f"Correction log already exists: {LOG_FILE}\n"
        "Rename or back up the existing log before running again."
    )

if len(CORRECTIONS) != 40:
    raise ValueError(
        f"Expected 40 corrections, found {len(CORRECTIONS)}"
    )


# --------------------------------------------------
# READ AND CORRECT DATASET
# --------------------------------------------------

records = []
correction_log = []

seen_ids = set()

with SOURCE_FILE.open("r", encoding="utf-8-sig") as source:
    for line_number, line in enumerate(source, start=1):

        if not line.strip():
            raise ValueError(
                f"Unexpected blank line at line {line_number}"
            )

        record = json.loads(line)

        record_id = record.get("id")

        if not record_id:
            raise ValueError(
                f"Missing ID at line {line_number}"
            )

        if record_id in seen_ids:
            raise ValueError(
                f"Duplicate ID found: {record_id}"
            )

        seen_ids.add(record_id)

        if record_id in CORRECTIONS:

            old_value = record.get("reasoning_required")
            new_value = CORRECTIONS[record_id]

            if old_value != "moderate":
                raise ValueError(
                    f"Unexpected old value for {record_id}: "
                    f"{old_value!r}"
                )

            record["reasoning_required"] = new_value

            correction_log.append({
                "id": record_id,
                "line_number": line_number,
                "old_value": old_value,
                "new_value": new_value
            })

        records.append(record)


# --------------------------------------------------
# VERIFY ALL APPROVED CORRECTIONS WERE APPLIED
# --------------------------------------------------

corrected_ids = {
    item["id"] for item in correction_log
}

missing_ids = set(CORRECTIONS) - corrected_ids

if missing_ids:
    raise ValueError(
        f"Some correction IDs were not found: {sorted(missing_ids)}"
    )

if len(records) != 1800:
    raise ValueError(
        f"Expected 1800 records, found {len(records)}"
    )

if len(correction_log) != 40:
    raise ValueError(
        f"Expected 40 corrections, applied {len(correction_log)}"
    )

invalid_reasoning = [
    record["id"]
    for record in records
    if record.get("reasoning_required") not in {
        "low", "medium", "high"
    }
]

if invalid_reasoning:
    raise ValueError(
        f"Invalid reasoning labels remain: {invalid_reasoning}"
    )


# --------------------------------------------------
# WRITE CLEANED DATASET AND CORRECTION LOG
# --------------------------------------------------

with OUTPUT_FILE.open("w", encoding="utf-8") as output:
    for record in records:
        output.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

with LOG_FILE.open("w", encoding="utf-8") as log:
    for item in correction_log:
        log.write(
            json.dumps(item, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

reasoning_counts = Counter(
    record["reasoning_required"]
    for record in records
)

print("\n" + "=" * 50)
print("DATASET CORRECTION COMPLETED")
print("=" * 50)

print(f"Total records: {len(records)}")
print(f"Corrections applied: {len(correction_log)}")

print("\nREASONING DISTRIBUTION:")
for label in ["low", "medium", "high"]:
    print(f"{label}: {reasoning_counts[label]}")

print("\nOUTPUT FILES:")
print(f"Cleaned dataset: {OUTPUT_FILE}")
print(f"Correction log: {LOG_FILE}")

print("\nOriginal raw dataset was NOT modified.")
print("=" * 50)
