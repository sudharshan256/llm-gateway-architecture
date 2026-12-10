
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT
    / "tests"
    / "dataset"
    / "llm_gateway_dataset_1794_candidate.jsonl"
)

ARTIFACT_DIR = ROOT / "app" / "ml" / "artifacts"

MODEL_PATH = (
    ARTIFACT_DIR
    / "complexity_classifier_with_category_experimental.joblib"
)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

records = []

with DATASET.open("r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            records.append(json.loads(line))


# Exclude uncertain complexity labels.
# Exclude "other" because it has insufficient examples.

usable_records = [
    record
    for record in records
    if record["complexity"] != "uncertain"
    and record["task_category"] != "other"
]


# --------------------------------------------------
# PREPARE FEATURES
# --------------------------------------------------

def build_input(record):
    return (
        f"task_category: {record['task_category']} "
        f"prompt: {record['prompt']}"
    )


training = [
    record for record in usable_records
    if record["split"] == "training"
]

validation = [
    record for record in usable_records
    if record["split"] == "validation"
]


X_train = [build_input(record) for record in training]
y_train = [record["complexity"] for record in training]

X_validation = [
    build_input(record) for record in validation
]

y_validation = [
    record["complexity"] for record in validation
]


# --------------------------------------------------
# MODEL
# --------------------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2,
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            random_state=42,
        ),
    ),
])


# --------------------------------------------------
# TRAIN
# --------------------------------------------------

print("\nTraining experimental complexity classifier...")
print("Input features: task category + prompt")

model.fit(X_train, y_train)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

predictions = model.predict(X_validation)

accuracy = accuracy_score(y_validation, predictions)

macro_f1 = f1_score(
    y_validation,
    predictions,
    average="macro",
)


print("\n" + "=" * 55)
print("EXPERIMENTAL COMPLEXITY CLASSIFIER RESULTS")
print("=" * 55)

print(f"\nTraining examples:   {len(training)}")
print(f"Validation examples: {len(validation)}")

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1:  {macro_f1:.4f} ({macro_f1 * 100:.2f}%)")


# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

print("\nCLASSIFICATION REPORT")
print("-" * 55)

print(
    classification_report(
        y_validation,
        predictions,
        labels=["simple", "moderate", "complex", "advanced"],
        zero_division=0,
    )
)


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

labels = ["simple", "moderate", "complex", "advanced"]

matrix = confusion_matrix(
    y_validation,
    predictions,
    labels=labels,
)

print("\nCONFUSION MATRIX")
print("Label order:", labels)
print(matrix)


# --------------------------------------------------
# SAVE EXPERIMENTAL MODEL
# --------------------------------------------------

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nExperimental model saved:")
print(MODEL_PATH)

print("\nBaseline model was not modified.")
print("Dataset was not modified.")
print("Testing split was not used.")
