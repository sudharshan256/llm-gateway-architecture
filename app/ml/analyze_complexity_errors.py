
import json
from pathlib import Path

import joblib

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT_DIR / "tests" / "dataset"
    / "llm_gateway_dataset_1794_candidate.jsonl"
)

MODEL_PATH = (
    ROOT_DIR / "app" / "ml" / "artifacts"
    / "complexity_classifier.joblib"
)

OUTPUT_PATH = (
    ROOT_DIR / "app" / "ml"
    / "complexity_validation_errors.jsonl"
)

# Load validation records only.
with DATASET_PATH.open("r", encoding="utf-8") as file:
    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

validation = [
    r for r in records
    if r["split"] == "validation"
    and r["complexity"] != "uncertain"
]

model = joblib.load(MODEL_PATH)

prompts = [r["prompt"] for r in validation]
actual = [r["complexity"] for r in validation]

predictions = model.predict(prompts)
probabilities = model.predict_proba(prompts)
classes = list(model.classes_)

errors = []

for record, predicted, probs in zip(
    validation, predictions, probabilities
):
    if predicted != record["complexity"]:
        confidence = float(max(probs))

        probability_map = {
            label: round(float(prob), 4)
            for label, prob in zip(classes, probs)
        }

        errors.append({
            "id": record["id"],
            "prompt": record["prompt"],
            "actual": record["complexity"],
            "predicted": predicted,
            "prediction_confidence": round(confidence, 4),
            "probabilities": probability_map,
        })

# Sort most confident incorrect predictions first.
errors.sort(
    key=lambda item: item["prediction_confidence"],
    reverse=True
)

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    for error in errors:
        file.write(json.dumps(error, ensure_ascii=False) + "\n")

print("\nCOMPLEXITY VALIDATION ERROR ANALYSIS")
print("=" * 55)

print(f"Validation examples: {len(validation)}")
print(f"Misclassified examples: {len(errors)}")
print(f"Correct predictions: {len(validation) - len(errors)}")

print("\nTOP 20 MISCLASSIFICATIONS")
print("=" * 55)

for error in errors[:20]:
    print(f"\nID: {error['id']}")
    print(f"Prompt: {error['prompt']}")
    print(f"Actual: {error['actual']}")
    print(f"Predicted: {error['predicted']}")
    print(f"Confidence: {error['prediction_confidence']}")
    print(f"Probabilities: {error['probabilities']}")

print(f"\nComplete error report: {OUTPUT_PATH}")
print("\nOriginal dataset was NOT modified.")
print("Testing data was NOT used.")
