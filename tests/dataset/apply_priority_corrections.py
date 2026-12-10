
import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent

SOURCE = DATASET_DIR / "llm_gateway_dataset_1800_cleaned.jsonl"
OUTPUT = DATASET_DIR / "llm_gateway_dataset_1800_v2.jsonl"
LOG = DATASET_DIR / "priority_correction_log.jsonl"

PROMPT_OLD = (
    "Four workers have one shift each: morning, afternoon, evening, and night. "
    "Ruth works earlier than Sam, and Sam works earlier than Tao. "
    "Tao does not work nights. Ruth works mornings. Who works nights?"
)

PROMPT_NEW = (
    "Four workers, Ruth, Sam, Tao, and Uma, have one shift each: "
    "morning, afternoon, evening, and night. "
    "Ruth works earlier than Sam, and Sam works earlier than Tao. "
    "Tao does not work nights. Ruth works mornings. Who works nights?"
)

CORRECTIONS = {
    "RT0577": {
        "complexity": ("advanced", "moderate"),
        "reasoning_required": ("medium", "low"),
    },
    "RT0775": {
        "complexity": ("advanced", "moderate"),
    },
    "RT1038": {
        "reasoning_required": ("medium", "low"),
    },
    "RT1734": {
        "prompt": (PROMPT_OLD, PROMPT_NEW),
    },
}


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source dataset not found: {SOURCE}")

    if OUTPUT.exists() or LOG.exists():
        raise FileExistsError(
            "Output or correction log already exists. "
            "Nothing was changed. Rename or inspect existing files first."
        )

    records = []
    found_ids = set()
    correction_log = []

    with SOURCE.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            record = json.loads(line)
            record_id = record["id"]

            if record_id in found_ids:
                raise ValueError(f"Duplicate ID found: {record_id}")

            found_ids.add(record_id)

            if record_id in CORRECTIONS:
                changes = CORRECTIONS[record_id]

                for field, (expected_old, new_value) in changes.items():
                    actual_old = record.get(field)

                    if actual_old != expected_old:
                        raise ValueError(
                            f"{record_id}: Unexpected {field}. "
                            f"Expected {expected_old!r}, "
                            f"found {actual_old!r}. "
                            "No output has been written."
                        )

                    record[field] = new_value

                    correction_log.append({
                        "id": record_id,
                        "field": field,
                        "old_value": expected_old,
                        "new_value": new_value,
                        "source_line": line_number,
                    })

            records.append(record)

    expected_ids = set(CORRECTIONS)

    if found_ids.intersection(expected_ids) != expected_ids:
        missing = expected_ids - found_ids
        raise ValueError(f"Missing correction IDs: {sorted(missing)}")

    if len(records) != 1800:
        raise ValueError(
            f"Expected 1800 records, found {len(records)}. "
            "No output has been written."
        )

    with OUTPUT.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    with LOG.open("w", encoding="utf-8") as file:
        for entry in correction_log:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("PRIORITY CORRECTIONS COMPLETED")
    print("--------------------------------")
    print(f"Records processed: {len(records)}")
    print(f"Fields corrected: {len(correction_log)}")
    print(f"Records corrected: {len(expected_ids)}")
    print(f"New dataset: {OUTPUT}")
    print(f"Correction log: {LOG}")
    print()
    print("Original raw and cleaned datasets were NOT modified.")


if __name__ == "__main__":
    main()
