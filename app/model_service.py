
"""
AlertIQ legacy prediction service with independent fallback.

Primary:
    preprocessor_final.pkl
    logistic_regression_fair_comparison.pkl
    logistic_regression_platt_fair_comparison.pkl

Fallback:
    calibrated_lr.pkl
    Complete CalibratedClassifierCV pipeline.
    Receives original 21 raw features.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
ARTIFACT_DIR = BASE_DIR / "artifacts"


# ---------------------------------------------------------
# METADATA
# ---------------------------------------------------------

with open(ARTIFACT_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

with open(ARTIFACT_DIR / "model_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

FEATURE_NAMES = list(metadata["feature_names"])
NUMERIC_FEATURES = list(metadata["numeric_features"])
CATEGORICAL_FEATURES = list(metadata["categorical_features"])

THRESHOLD = float(config["threshold"])
THRESHOLD_STATUS = "EXPERIMENTAL_NOT_APPROVED"

if len(FEATURE_NAMES) != len(set(FEATURE_NAMES)):
    raise RuntimeError("Duplicate feature names found")

if set(NUMERIC_FEATURES).intersection(CATEGORICAL_FEATURES):
    raise RuntimeError("Numeric and categorical features overlap")

if set(NUMERIC_FEATURES).union(CATEGORICAL_FEATURES) != set(FEATURE_NAMES):
    raise RuntimeError("Feature metadata mismatch")


# ---------------------------------------------------------
# INDEPENDENT MODEL LOADING
# ---------------------------------------------------------

preprocessor = None
primary_model = None
calibrator = None
fallback_model = None

preprocessor_error = None
primary_model_error = None
calibrator_error = None
fallback_model_error = None


try:
    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor_final.pkl"
    )
except Exception as exc:
    preprocessor_error = f"{type(exc).__name__}: {exc}"


try:
    primary_model = joblib.load(
        MODEL_DIR / "logistic_regression_fair_comparison.pkl"
    )
except Exception as exc:
    primary_model_error = f"{type(exc).__name__}: {exc}"


try:
    calibrator = joblib.load(
        MODEL_DIR / "logistic_regression_platt_fair_comparison.pkl"
    )
except Exception as exc:
    calibrator_error = f"{type(exc).__name__}: {exc}"


try:
    fallback_model = joblib.load(
        MODEL_DIR / "calibrated_lr.pkl"
    )

    fallback_features = getattr(
        fallback_model, "n_features_in_", None
    )

    if (
        fallback_features is not None
        and int(fallback_features) != len(FEATURE_NAMES)
    ):
        raise RuntimeError(
            f"Fallback expects {fallback_features} features; "
            f"metadata defines {len(FEATURE_NAMES)}"
        )

except Exception as exc:
    fallback_model = None
    fallback_model_error = f"{type(exc).__name__}: {exc}"


PRIMARY_MODEL_NAME = "Fair Comparison Calibrated Logistic Regression"
FALLBACK_MODEL_NAME = "Calibrated Logistic Regression (calibrated_lr.pkl)"


# ---------------------------------------------------------
# PROBABILITY VALIDATION
# ---------------------------------------------------------

def _validate_probability(value: Any, model_label: str) -> float:

    probability = float(value)

    if not np.isfinite(probability):
        raise RuntimeError(
            f"{model_label} returned a non-finite probability"
        )

    if probability < 0.0 or probability > 1.0:
        raise RuntimeError(
            f"{model_label} returned invalid probability"
        )

    return probability


# ---------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------

def _validate_transaction(transaction: dict):

    if not isinstance(transaction, dict):
        raise ValueError("Transaction must be a dictionary")

    transaction_id = transaction.get("transaction_id")

    allowed_keys = set(FEATURE_NAMES) | {"transaction_id"}
    supplied_keys = set(transaction.keys())

    missing = set(FEATURE_NAMES) - supplied_keys
    extra = supplied_keys - allowed_keys

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    if extra:
        raise ValueError(f"Unexpected features: {sorted(extra)}")

    row = {}

    for feature in NUMERIC_FEATURES:

        try:
            value = float(transaction[feature])
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be numeric")

        if not np.isfinite(value):
            raise ValueError(f"{feature} must be finite")

        row[feature] = value

    for feature in CATEGORICAL_FEATURES:

        value = transaction[feature]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{feature} must be a non-empty string"
            )

        row[feature] = value

    return row, transaction_id


# ---------------------------------------------------------
# PRIMARY PREDICTION
# ---------------------------------------------------------

def _predict_primary(input_df: pd.DataFrame) -> float:

    if preprocessor is None:
        raise RuntimeError(
            f"Primary preprocessor unavailable: {preprocessor_error}"
        )

    if primary_model is None:
        raise RuntimeError(
            f"Primary model unavailable: {primary_model_error}"
        )

    if calibrator is None:
        raise RuntimeError(
            f"Primary calibrator unavailable: {calibrator_error}"
        )

    transformed_data = preprocessor.transform(input_df)

    decision_score = primary_model.decision_function(
        transformed_data
    )

    probability = calibrator.predict_proba(
        np.asarray(decision_score).reshape(-1, 1)
    )[0, 1]

    return _validate_probability(
        probability,
        PRIMARY_MODEL_NAME
    )


# ---------------------------------------------------------
# FALLBACK PREDICTION
# ---------------------------------------------------------

def _predict_fallback(input_df: pd.DataFrame) -> float:

    if fallback_model is None:
        raise RuntimeError(
            f"Fallback model unavailable: {fallback_model_error}"
        )

    # Fallback is a complete pipeline.
    # Pass the original raw 21 features.
    probability = fallback_model.predict_proba(input_df)[0, 1]

    return _validate_probability(
        probability,
        FALLBACK_MODEL_NAME
    )


# ---------------------------------------------------------
# MAIN PREDICTION
# ---------------------------------------------------------

def predict_transaction(transaction: dict):

    row, transaction_id = _validate_transaction(transaction)

    input_df = pd.DataFrame(
        [row],
        columns=FEATURE_NAMES
    )

    fallback_used = False
    fallback_reason = None

    try:

        probability = _predict_primary(input_df)
        model_used = PRIMARY_MODEL_NAME

    except Exception as primary_error:

        fallback_reason = (
            f"{type(primary_error).__name__}: {primary_error}"
        )

        try:

            probability = _predict_fallback(input_df)

            model_used = FALLBACK_MODEL_NAME
            fallback_used = True

        except Exception as fallback_error:

            raise RuntimeError(
                "Both prediction paths failed. "
                f"Primary error: {fallback_reason}. "
                f"Fallback error: "
                f"{type(fallback_error).__name__}: {fallback_error}"
            ) from fallback_error

    is_alert = probability >= THRESHOLD

    result = {
        "fraud_probability": probability,
        "threshold": THRESHOLD,
        "threshold_status": THRESHOLD_STATUS,
        "is_fraud_alert": bool(is_alert),
        "decision": "ALERT" if is_alert else "NORMAL",
        "model_used": model_used,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason
    }

    if transaction_id is not None:
        result["transaction_id"] = transaction_id

    return result


# ---------------------------------------------------------
# HEALTH STATUS
# ---------------------------------------------------------

def health_status():

    primary_loaded = (
        preprocessor is not None
        and primary_model is not None
        and calibrator is not None
    )

    fallback_loaded = fallback_model is not None

    if primary_loaded:
        status = "healthy"
        active_model = PRIMARY_MODEL_NAME

    elif fallback_loaded:
        status = "degraded"
        active_model = FALLBACK_MODEL_NAME

    else:
        status = "unavailable"
        active_model = None

    return {
        "status": status,
        "model_loaded": primary_loaded or fallback_loaded,
        "primary_model_loaded": primary_loaded,
        "preprocessor_loaded": preprocessor is not None,
        "fallback_model_loaded": fallback_loaded,
        "fallback_configured": fallback_loaded,
        "active_model": active_model,
        "threshold": THRESHOLD,
        "threshold_status": THRESHOLD_STATUS,
        "expected_features": len(FEATURE_NAMES),
        "primary_errors": {
            "preprocessor": preprocessor_error,
            "model": primary_model_error,
            "calibrator": calibrator_error
        },
        "fallback_error": fallback_model_error
    }
