
from pathlib import Path
from typing import Any

import joblib


# --------------------------------------------------
# MODEL PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = ROOT / "app" / "ml" / "artifacts"

TASK_MODEL_PATH = (
    ARTIFACT_DIR / "task_category_classifier.joblib"
)

COMPLEXITY_MODEL_PATH = (
    ARTIFACT_DIR / "complexity_classifier.joblib"
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

def load_models():
    """
    Load both trained ML models.

    Models are loaded once and reused for predictions.
    """

    if not TASK_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Task category model not found: {TASK_MODEL_PATH}"
        )

    if not COMPLEXITY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Complexity model not found: {COMPLEXITY_MODEL_PATH}"
        )

    task_model = joblib.load(TASK_MODEL_PATH)
    complexity_model = joblib.load(COMPLEXITY_MODEL_PATH)

    return task_model, complexity_model


task_model, complexity_model = load_models()


# --------------------------------------------------
# PREDICTION HELPER
# --------------------------------------------------


def predict_with_confidence(
    model: Any,
    prompt: str,
) -> dict:
    """
    Predict a label and return its confidence and status.
    """

    probabilities = model.predict_proba([prompt])[0]

    predicted_index = int(probabilities.argmax())

    predicted_label = str(
        model.classes_[predicted_index]
    )

    confidence = float(
        probabilities[predicted_index]
    )

    if confidence >= 0.70:
        status = "high"
    elif confidence >= 0.50:
        status = "medium"
    else:
        status = "low"

    return {
        "label": predicted_label,
        "confidence": round(confidence, 4),
        "status": status,
    }


# --------------------------------------------------
# UNIFIED PREDICTION FUNCTION
# --------------------------------------------------

def analyze_prompt(prompt: str) -> dict:
    """
    Analyse an incoming prompt using both ML classifiers.

    Returns task category and complexity predictions
    with their respective confidence scores.
    """

    if not isinstance(prompt, str):
        raise TypeError("Prompt must be a string.")

    prompt = prompt.strip()

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    category_result = predict_with_confidence(
        task_model,
        prompt,
    )

    complexity_result = predict_with_confidence(
        complexity_model,
        prompt,
    )

    return {
    "task_category": category_result["label"],
    "category_confidence": category_result["confidence"],
    "category_status": category_result["status"],

    "complexity": complexity_result["label"],
    "complexity_confidence": complexity_result["confidence"],
    "complexity_status": complexity_result["status"],
    }


# --------------------------------------------------
# MANUAL TESTING
# --------------------------------------------------

if __name__ == "__main__":

    test_prompts = [
        "What is the capital of Japan?",

        "Write a Python function to reverse a string.",

        "Debug this Python code and explain why it produces an error.",

        "Design a scalable distributed architecture for a global banking system.",

        "Compare two machine learning algorithms and evaluate their performance."
    ]

    print("\nUNIFIED PROMPT ANALYSIS")
    print("=" * 65)

    for prompt in test_prompts:

        result = analyze_prompt(prompt)

        print("\nPrompt:")
        print(prompt)

        print("\nPrediction:")
        for key, value in result.items():
            print(f"{key:<25}: {value}")

        print("-" * 65)
