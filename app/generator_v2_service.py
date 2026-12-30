
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "generator_v2_unified"
ARTIFACT_DIR = BASE_DIR / "artifacts" / "generator_v2_unified"

REVIEW_CAPACITY = 0.02
DATASET_TYPE = "Synthetic Experimental"

MODEL_NAME = "XGBoost + Platt Scaling"
FALLBACK_MODEL_NAME = "Logistic Regression"


# --------------------------------------------------
# FEATURES - MUST MATCH TRAINING ORDER
# --------------------------------------------------

RAW_NUMERIC_FEATURES = [
    "amount",
    "avg_amount_30d",
    "hour",
    "account_age_days",
    "distance_from_home_km",
    "failed_logins_24h",
    "txn_count_1h",
    "txn_count_24h"
]

CATEGORICAL_FEATURES = [
    "channel",
    "country",
    "home_country",
    "merchant_category",
    "device_type",
    "primary_device"
]

ENGINEERED_FEATURES = [
    "log_amount",
    "log_avg_amount",
    "log_distance",
    "log_txn_count_1h",
    "log_txn_count_24h",
    "log_failed_logins"
]

RAW_FEATURES = RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_FEATURES = (
    RAW_NUMERIC_FEATURES
    + ENGINEERED_FEATURES
    + CATEGORICAL_FEATURES
)


# --------------------------------------------------
# SAFE ARTIFACT LOADING
# --------------------------------------------------

def load_artifact(path):
    try:
        if path.exists():
            return joblib.load(path), None

        return None, f"Artifact not found: {path.name}"

    except Exception as error:
        return None, str(error)


preprocessor, preprocessor_error = load_artifact(
    MODEL_DIR / "xgb_preprocessor.joblib"
)

primary_model, primary_error = load_artifact(
    MODEL_DIR / "xgb_platt_calibrated.joblib"
)

fallback_model, fallback_error = load_artifact(
    MODEL_DIR / "logistic_regression_model.joblib"
)


# --------------------------------------------------
# METADATA
# --------------------------------------------------

try:
    with open(
        ARTIFACT_DIR / "training_metadata.json",
        "r",
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)

except Exception:
    metadata = {}


# --------------------------------------------------
# MODEL COMPATIBILITY CHECK
# --------------------------------------------------

if preprocessor is not None:

    actual_features = list(preprocessor.feature_names_in_)

    if actual_features != MODEL_FEATURES:
        raise RuntimeError(
            "Preprocessor feature order does not match API features."
        )

    if len(actual_features) != 20:
        raise RuntimeError(
            f"Expected 20 input features, found {len(actual_features)}"
        )


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_generator_v2(transaction: dict):

    if not isinstance(transaction, dict):
        raise ValueError("Transaction must be a dictionary")

    transaction_id = transaction.get("transaction_id")

    allowed_keys = set(RAW_FEATURES) | {"transaction_id"}
    supplied_keys = set(transaction.keys())

    missing = set(RAW_FEATURES) - supplied_keys
    extra = supplied_keys - allowed_keys

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    if extra:
        raise ValueError(
            f"Unexpected features: {sorted(extra)}"
        )

    row = {}

    # Numeric validation
    for feature in RAW_NUMERIC_FEATURES:

        try:
            value = float(transaction[feature])

        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be numeric"
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{feature} must be finite"
            )

        row[feature] = value

    # Categorical validation
    for feature in CATEGORICAL_FEATURES:

        value = transaction[feature]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{feature} must be a non-empty string"
            )

        row[feature] = value

    # Domain validation
    if row["amount"] < 0 or row["avg_amount_30d"] < 0:
        raise ValueError(
            "Transaction amounts cannot be negative"
        )

    if not 0 <= row["hour"] <= 23:
        raise ValueError(
            "hour must be between 0 and 23"
        )

    for feature in [
        "account_age_days",
        "distance_from_home_km",
        "failed_logins_24h",
        "txn_count_1h",
        "txn_count_24h"
    ]:

        if row[feature] < 0:
            raise ValueError(
                f"{feature} cannot be negative"
            )

    # Feature engineering - same as training
    row["log_amount"] = np.log1p(row["amount"])

    row["log_avg_amount"] = np.log1p(
        row["avg_amount_30d"]
    )

    row["log_distance"] = np.log1p(
        row["distance_from_home_km"]
    )

    row["log_txn_count_1h"] = np.log1p(
        row["txn_count_1h"]
    )

    row["log_txn_count_24h"] = np.log1p(
        row["txn_count_24h"]
    )

    row["log_failed_logins"] = np.log1p(
        row["failed_logins_24h"]
    )

    input_df = pd.DataFrame(
        [row],
        columns=MODEL_FEATURES
    )

    # Shared preprocessing
    if preprocessor is None:
        raise RuntimeError(
            f"Preprocessor unavailable: {preprocessor_error}"
        )

    try:
        transformed = preprocessor.transform(input_df)

        if transformed.shape[1] != 42:
            raise RuntimeError(
                f"Expected 42 encoded features, got {transformed.shape[1]}"
            )

    except Exception as error:
        raise RuntimeError(
            f"Preprocessing failed: {error}"
        ) from error

    # --------------------------------------------------
    # PRIMARY MODEL: CALIBRATED XGBOOST
    # --------------------------------------------------

    probability = None
    model_used = None
    fallback_used = False
    fallback_reason = None

    if primary_model is not None:

        try:
            probability = float(
                primary_model.predict_proba(transformed)[0, 1]
            )

            if not np.isfinite(probability):
                raise RuntimeError(
                    "Primary model returned non-finite probability"
                )

            model_used = MODEL_NAME

        except Exception as error:
            fallback_reason = str(error)

    else:
        fallback_reason = (
            primary_error or "Primary model unavailable"
        )

    # --------------------------------------------------
    # FALLBACK MODEL: LOGISTIC REGRESSION
    # --------------------------------------------------

    if probability is None:

        if fallback_model is None:
            raise RuntimeError(
                "Both primary and fallback models are unavailable. "
                f"Primary: {fallback_reason}. "
                f"Fallback: {fallback_error}"
            )

        try:
            probability = float(
                fallback_model.predict_proba(transformed)[0, 1]
            )

            if not np.isfinite(probability):
                raise RuntimeError(
                    "Fallback returned non-finite probability"
                )

            model_used = FALLBACK_MODEL_NAME
            fallback_used = True

        except Exception as error:
            raise RuntimeError(
                f"Fallback prediction failed: {error}"
            ) from error

    # --------------------------------------------------
    # RESPONSE
    # --------------------------------------------------

    result = {
        "fraud_probability": probability,

        "model_used": model_used,

        "primary_model": MODEL_NAME,

        "fallback_used": fallback_used,

        "fallback_reason": fallback_reason if fallback_used else None,

        "dataset_type": DATASET_TYPE,

        "decision_policy": (
            "Top 2% review capacity selected on validation; "
            "requires batch ranking for actual allocation."
        ),

        "individual_risk_band": (
            "HIGH" if probability >= 0.05
            else "MEDIUM" if probability >= 0.01
            else "LOW"
        )
    }

    if transaction_id is not None:
        result["transaction_id"] = transaction_id

    return result


# --------------------------------------------------
# HEALTH STATUS
# --------------------------------------------------

def generator_v2_health_status():

    if primary_model is not None and preprocessor is not None:
        status = "healthy"
        active_model = MODEL_NAME

    elif fallback_model is not None and preprocessor is not None:
        status = "degraded"
        active_model = FALLBACK_MODEL_NAME

    else:
        status = "unavailable"
        active_model = None

    return {
        "status": status,

        "model_loaded": primary_model is not None,

        "primary_model_loaded": primary_model is not None,

        "fallback_model_loaded": fallback_model is not None,

        "preprocessor_loaded": preprocessor is not None,

        "fallback_configured": fallback_model is not None,

        "active_model": active_model,

        "primary_model": MODEL_NAME,

        "fallback_model": FALLBACK_MODEL_NAME,

        "dataset_type": DATASET_TYPE,

        "raw_input_features": len(RAW_FEATURES),

        "model_input_features": len(MODEL_FEATURES),

        "encoded_features": 42,

        "review_capacity_reference": REVIEW_CAPACITY
    }
