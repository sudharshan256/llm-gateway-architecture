
import json
from pathlib import Path
from collections import Counter

import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT_DIR
    / "tests"
    / "dataset"
    / "llm_gateway_dataset_1794_candidate.jsonl"
)

ARTIFACT_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "complexity_classifier.joblib"

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EXCLUDED_COMPLEXITY = {"uncertain"}

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset(path):
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

records = load_dataset(DATASET_PATH)

# --------------------------------------------------
# PREPARE TRAINING AND VALIDATION DATA
# --------------------------------------------------

training_records = [
    record for record in records
    if record["split"] == "training"
    and record["complexity"] not in EXCLUDED_COMPLEXITY
]

validation_records = [
    record for record in records
    if record["split"] == "validation"
    and record["complexity"] not in EXCLUDED_COMPLEXITY
]

X_train = [record["prompt"] for record in training_records]
y_train = [record["complexity"] for record in training_records]

X_val = [record["prompt"] for record in validation_records]
y_val = [record["complexity"] for record in validation_records]

if not X_train or not X_val:
    raise ValueError("Training or validation dataset is empty.")

expected_classes = {"simple", "moderate", "complex", "advanced"}

if set(y_train) != expected_classes:
    raise ValueError(
        f"Unexpected training classes: {sorted(set(y_train))}"
    )

if set(y_val) != expected_classes:
    raise ValueError(
        f"Unexpected validation classes: {sorted(set(y_val))}"
    )

# --------------------------------------------------
# DISPLAY DATASET INFORMATION
# --------------------------------------------------

print("\nCOMPLEXITY CLASSIFIER")
print("=" * 55)

print(f"Total source records: {len(records)}")
print(f"Training examples:    {len(X_train)}")
print(f"Validation examples:  {len(X_val)}")
print(f"Excluded complexity:  {EXCLUDED_COMPLEXITY}")
print(f"Training classes:     {len(set(y_train))}")

print("\nTraining distribution:")

for complexity, count in sorted(Counter(y_train).items()):
    print(f"{complexity:<15} {count}")

# --------------------------------------------------
# BUILD ML PIPELINE
# --------------------------------------------------

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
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
# TRAIN MODEL
# --------------------------------------------------

print("\nTraining classifier...")

pipeline.fit(X_train, y_train)

print("Training completed.")

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

predictions = pipeline.predict(X_val)

accuracy = accuracy_score(y_val, predictions)

macro_f1 = f1_score(
    y_val,
    predictions,
    average="macro",
    zero_division=0,
)

print("\nVALIDATION RESULTS")
print("=" * 55)

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_val,
    predictions,
    labels=sorted(expected_classes),
    zero_division=0,
))

# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

labels = ["simple", "moderate", "complex", "advanced"]

matrix = confusion_matrix(
    y_val,
    predictions,
    labels=labels,
)

print("\nCONFUSION MATRIX")
print("Label order:", labels)
print(matrix)

# --------------------------------------------------
# SAVE TRAINED PIPELINE
# --------------------------------------------------

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(pipeline, MODEL_PATH)

print("\nMODEL SAVED")
print(MODEL_PATH)

print("\nBaseline complexity classifier completed.")
print("Uncertain examples were excluded.")
print("Testing data was NOT used.")
