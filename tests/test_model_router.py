
import pytest

from app.services.model_router import (
    select_model,
    get_provider_for_model,
    GEMINI_MODEL,
    GROQ_MODEL,
    CLOUDFLARE_MODEL,
)


def make_prediction(complexity, confidence="high"):
    return {
        "task_category": "general_knowledge",
        "category_confidence": 0.95,
        "category_status": "high",
        "complexity": complexity,
        "complexity_confidence": 0.95,
        "complexity_status": confidence,
    }


@pytest.mark.parametrize(
    "complexity, expected_model",
    [
        ("simple", GEMINI_MODEL),
        ("moderate", CLOUDFLARE_MODEL),
        ("complex", GROQ_MODEL),
        ("advanced", GROQ_MODEL),
    ],
)
def test_automatic_model_routing(complexity, expected_model):
    assert select_model(make_prediction(complexity)) == expected_model


@pytest.mark.parametrize(
    "confidence",
    ["medium", "low", "unknown"],
)
def test_low_confidence_uses_gemini(confidence):
    prediction = make_prediction("complex", confidence)
    assert select_model(prediction) == GEMINI_MODEL


@pytest.mark.parametrize(
    "complexity",
    ["unknown", "uncertain", "unseen-label", None],
)
def test_unknown_complexity_uses_gemini(complexity):
    prediction = make_prediction(complexity)
    assert select_model(prediction) == GEMINI_MODEL


def test_missing_prediction_fields_use_safe_default():
    assert select_model({}) == GEMINI_MODEL


@pytest.mark.parametrize(
    "requested_model",
    [
        GEMINI_MODEL,
        GROQ_MODEL,
        CLOUDFLARE_MODEL,
    ],
)
def test_explicit_model_selection(requested_model):
    prediction = make_prediction("simple")
    assert select_model(prediction, requested_model) == requested_model


def test_unsupported_model_is_rejected():
    with pytest.raises(ValueError):
        select_model(
            make_prediction("simple"),
            "unsupported/model",
        )


@pytest.mark.parametrize(
    "model, expected_provider",
    [
        (GEMINI_MODEL, "gemini"),
        (GROQ_MODEL, "groq"),
        (CLOUDFLARE_MODEL, "cloudflare"),
    ],
)
def test_provider_identification(model, expected_provider):
    assert get_provider_for_model(model) == expected_provider


def test_unknown_model_has_no_provider():
    assert get_provider_for_model("unknown/model") is None
