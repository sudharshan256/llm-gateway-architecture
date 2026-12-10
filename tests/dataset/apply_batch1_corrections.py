
import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent

SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_v2.jsonl"
OUTPUT = DATASET_DIR / "llm_gateway_dataset_1800_v3.jsonl"
LOG = DATASET_DIR / "batch1_correction_log.jsonl"

CORRECTIONS = {
    "RT0138": {
        "expected_behavior": (
            "Return x * x.",
            "Provide a function that accepts a number and returns "
            "its square using x * x."
        )
    },
    "RT0190": {
        "complexity": ("complex", "moderate")
    }
}


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source not found: {SOURCE}")

    if OUTPUT.exists() or LOG.exists():
        raise FileExistsError(
            "Output or log already exists. Nothing was modified. "
            "Inspect or rename the existing files first."
        )

    records = []
    found_ids = set()
    correction_log = []

    with SOURCE.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            record = json.loads(line)
            record_id = record["id"]

            if record_id in found_ids:
                raise ValueError(f"Duplicate ID: {record_id}")

            found_ids.add(record_id)

            if record_id in CORRECTIONS:
                for field, (old_value, new_value) in CORRECTIONS[record_id].items():
                    actual_value = record.get(field)

                    if actual_value != old_value:
                        raise ValueError(
                            f"{record_id}: {field} mismatch. "
                            f"Expected {old_value!r}, found {actual_value!r}. "
                            "No output has been written."
                        )

                    record[field] = new_value

                    correction_log.append({
                        "id": record_id,
                        "field": field,
                        "old_value": old_value,
                        "new_value": new_value,
                        "source_line": line_number
                    })

            records.append(record)

    missing_ids = set(CORRECTIONS) - found_ids

    if missing_ids:
        raise ValueError(f"Missing IDs: {sorted(missing_ids)}")

    if len(records) != 1800:
        raise ValueError(f"Expected 1800 records, found {len(records)}")

    with OUTPUT.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with LOG.open("w", encoding="utf-8") as file:
        for entry in correction_log:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("BATCH 1 CORRECTIONS COMPLETED")
    print("--------------------------------")
    print(f"Records processed: {len(records)}")
    print(f"Fields corrected: {len(correction_log)}")
    print(f"Records corrected: {len(CORRECTIONS)}")
    print(f"New dataset: {OUTPUT}")
    print(f"Correction log: {LOG}")
    print()
    print("Original datasets were NOT modified.")


if __name__ == "__main__":
    main()
