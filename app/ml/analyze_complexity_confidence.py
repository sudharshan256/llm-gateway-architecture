
import json
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT
    / "tests"
    / "dataset"
    / "llm_gateway_dataset_1794_candidate.jsonl"
)

MODEL_PATH = (
    ROOT
    / "app"
    / "ml"
    / "artifacts"
    / "complexity_classifier.joblib"
)


# Load validation data only.
with DATASET.open("r", encoding="utf-8") as file:
    records = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

validation = [
    record
    for record in records
    if record["split"] == "validation"
    and record["complexity"] != "uncertain"
]

model = joblib.load(MODEL_PATH)

prompts = [record["prompt"] for record in validation]
actual_labels = [record["complexity"] for record in validation]

probabilities = model.predict_proba(prompts)
classes = model.classes_

results = []

for record, actual, probability in zip(
    validation,
    actual_labels,
    probabilities,
):
    predicted_index = max(
        range(len(probability)),
        key=lambda index: probability[index],
    )

    predicted = str(classes[predicted_index])
    confidence = float(probability[predicted_index])

    results.append({
        "id": record["id"],
        "actual": actual,
        "predicted": predicted,
        "confidence": confidence,
        "correct": actual == predicted,
    })


# Evaluate different confidence thresholds.
print("\nCONFIDENCE-BASED SELECTIVE EVALUATION")
print("=" * 65)

print(
    f"{'Threshold':<12}"
    f"{'Accepted':<12}"
    f"{'Coverage':<12}"
    f"{'Correct':<12}"
    f"{'Accuracy':<12}"
)

for threshold in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:

    accepted = [
        result
        for result in results
        if result["confidence"] >= threshold
    ]

    accepted_count = len(accepted)

    if accepted_count == 0:
        print(f"{threshold:<12.2f}{0:<12}{0:<12}{0:<12}N/A")
        continue

    correct_count = sum(
        result["correct"]
        for result in accepted
    )

    coverage = accepted_count / len(results) * 100
    accuracy = correct_count / accepted_count * 100

    print(
        f"{threshold:<12.2f}"
        f"{accepted_count:<12}"
        f"{coverage:<11.1f}%"
        f"{correct_count:<12}"
        f"{accuracy:.2f}%"
    )


# Inspect high-confidence mistakes.
mistakes = [
    result
    for result in results
    if not result["correct"]
]

mistakes.sort(
    key=lambda result: result["confidence"],
    reverse=True,
)

print("\nTOP 15 HIGH-CONFIDENCE MISTAKES")
print("=" * 65)

for result in mistakes[:15]:
    print(
        f"{result['id']} | "
        f"actual={result['actual']:<10} | "
        f"predicted={result['predicted']:<10} | "
        f"confidence={result['confidence']:.3f}"
    )


print("\nTOTAL VALIDATION EXAMPLES:", len(results))
print("TOTAL INCORRECT PREDICTIONS:", len(mistakes))
print("\nBaseline model was only loaded, not modified.")
print("Dataset was not modified.")
print("Testing split was not used.")
