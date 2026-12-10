
import json
from pathlib import Path

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "tests" / "dataset" / "llm_gateway_dataset_1794_candidate.jsonl"
ARTIFACT_DIR = ROOT / "app" / "ml" / "artifacts"

MODELS = {
    "TASK CATEGORY": {
        "file": "task_category_classifier.joblib",
        "label_field": "task_category",
        "excluded_labels": {"other"},
    },
    "COMPLEXITY": {
        "file": "complexity_classifier.joblib",
        "label_field": "complexity",
        "excluded_labels": {"uncertain"},
    },
}


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    records = []

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} is not a JSON object."
                )

            records.append(record)

    return records


def evaluate_split(model, records, label_field, excluded_labels, split):
    selected = [
        record
        for record in records
        if record.get("split") == split
        and record.get(label_field) not in excluded_labels
        and isinstance(record.get("prompt"), str)
        and record["prompt"].strip()
        and isinstance(record.get(label_field), str)
    ]

    if not selected:
        print(f"\n{split.upper()}: no eligible records.")
        return

    prompts = [record["prompt"] for record in selected]
    actual = [record[label_field] for record in selected]

    predicted = model.predict(prompts)

    print(f"\n{'=' * 72}")
    print(f"{split.upper()} RESULTS")
    print(f"{'=' * 72}")
    print(f"Records: {len(selected)}")
    print(f"Accuracy: {accuracy_score(actual, predicted):.4f}")
    print(f"Macro F1: {f1_score(actual, predicted, average='macro', zero_division=0):.4f}")
    print(f"Weighted F1: {f1_score(actual, predicted, average='weighted', zero_division=0):.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predicted,
            zero_division=0,
        )
    )

    labels = sorted(set(actual) | set(predicted))

    print("Confusion matrix labels:")
    print(labels)

    print(confusion_matrix(actual, predicted, labels=labels))


def main():
    records = load_dataset()

    print("LLM GATEWAY MODEL EVALUATION")
    print("=" * 72)
    print(f"Dataset records: {len(records)}")

    for split in ("training", "validation", "testing"):
        count = sum(record.get("split") == split for record in records)
        print(f"{split.capitalize()} records: {count}")

    for model_name, configuration in MODELS.items():
        model_path = ARTIFACT_DIR / configuration["file"]

        print(f"\n\n{'#' * 72}")
        print(f"{model_name} CLASSIFIER")
        print(f"{'#' * 72}")

        if not model_path.exists():
            print(f"Model file missing: {model_path}")
            continue

        model = joblib.load(model_path)

        for split in ("validation", "testing"):
            evaluate_split(
                model=model,
                records=records,
                label_field=configuration["label_field"],
                excluded_labels=configuration["excluded_labels"],
                split=split,
            )

    print("\nEvaluation complete. No model files were modified.")


if __name__ == "__main__":
    main()
