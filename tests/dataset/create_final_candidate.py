
import json
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(__file__).parent

SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_v3.jsonl"
OUTPUT = DATASET_DIR / "llm_gateway_dataset_1793_candidate.jsonl"
REMOVAL_LOG = DATASET_DIR / "dataset_removal_log.jsonl"

REMOVALS = {
    "RT1475": "Near-duplicate of RT0303: same marble probability structure.",
    "RT1776": "Near-duplicate of RT1376: same subset-count theorem and proof objective.",
    "RT1663": "Near-duplicate of RT0515: same A/B significance testing task.",
    "RT1628": "Near-duplicate of RT0507: similar scheduling database design task.",
    "RT1432": "Near-duplicate of RT0868: substantially overlapping charging troubleshooting task.",
    "RT1518": "Near-duplicate of RT0526: substantially overlapping performance improvement plan.",
}

if not SOURCE.exists():
    raise FileNotFoundError(f"Source dataset not found: {SOURCE}")

if OUTPUT.exists() or REMOVAL_LOG.exists():
    raise FileExistsError(
        "Output or removal log already exists. "
        "Nothing was overwritten. Check the existing files first."
    )

records = []

with SOURCE.open("r", encoding="utf-8-sig") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON on line {line_number}: {exc}"
            )

        records.append(record)

# Verify source dataset.
if len(records) != 1800:
    raise ValueError(f"Expected 1800 records, found {len(records)}.")

ids = [record.get("id") for record in records]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate IDs detected in source dataset.")

missing_ids = set(REMOVALS) - set(ids)

if missing_ids:
    raise ValueError(f"Removal IDs not found: {sorted(missing_ids)}")

# Separate retained and removed records.
retained = []
removed = []

for record in records:
    record_id = record["id"]

    if record_id in REMOVALS:
        removed.append({
            "id": record_id,
            "reason": REMOVALS[record_id],
            "original_record": record
        })
    else:
        retained.append(record)

if len(removed) != 6 or len(retained) != 1794:
    raise ValueError("Unexpected record counts. No files created.")

# Verify retained IDs remain unique.
retained_ids = [record["id"] for record in retained]

if len(retained_ids) != len(set(retained_ids)):
    raise ValueError("Duplicate IDs detected after removal.")

# Write candidate dataset.
with OUTPUT.open("w", encoding="utf-8") as file:
    for record in retained:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

# Write removal log with original records preserved.
with REMOVAL_LOG.open("w", encoding="utf-8") as file:
    for entry in removed:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")

# Final verification.
with OUTPUT.open("r", encoding="utf-8") as file:
    verified = [json.loads(line) for line in file if line.strip()]

if len(verified) != 1794:
    raise ValueError("Final candidate verification failed.")

print("\nDATASET CLEANUP COMPLETED")
print("--------------------------------")
print(f"Original records: {len(records)}")
print(f"Removed records:  {len(removed)}")
print(f"Retained records: {len(verified)}")
print(f"Unique IDs:       {len(set(r['id'] for r in verified))}")

print("\nRETAINED SPLIT DISTRIBUTION")
for split, count in sorted(
    Counter(r["split"] for r in verified).items()
):
    print(f"{split}: {count}")

print("\nREMOVED RECORDS")
for entry in removed:
    print(f"{entry['id']}: {entry['reason']}")

print(f"\nCandidate: {OUTPUT}")
print(f"Removal log: {REMOVAL_LOG}")
print("\nOriginal dataset and V3 were NOT modified.")
