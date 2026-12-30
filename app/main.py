from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any
import math


from app.generator_v2_service import (
    predict_generator_v2,
    generator_v2_health_status,
    REVIEW_CAPACITY
)

from app.model_service import (
    predict_transaction,
    health_status
)

app = FastAPI(
    title="AlertIQ AML API",
    description="AML transaction fraud risk scoring API",
    version="1.0.0"
)


class PredictionRequest(BaseModel):
    transaction: dict[str, Any]


class BatchPredictionRequest(BaseModel):
    transactions: list[dict[str, Any]]


@app.get("/")
def home():
    return {
        "message": "Welcome to AlertIQ AML API",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return health_status()


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        result = predict_transaction(request.transaction)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/health/generator-v2")
def generator_v2_health():
    return generator_v2_health_status()


@app.post("/predict/generator-v2")
def predict_generator_v2_endpoint(request: PredictionRequest):
    try:
        result = predict_generator_v2(request.transaction)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Generator V2 prediction failed: {str(e)}"
        )


@app.post("/predict/generator-v2/batch")
def predict_generator_v2_batch(request: BatchPredictionRequest):
    transactions = request.transactions

    # Validate batch size
    if not transactions:
        raise HTTPException(
            status_code=400,
            detail="Batch must contain at least one transaction"
        )

    if len(transactions) > 10000:
        raise HTTPException(
            status_code=400,
            detail="Maximum batch size is 10000 transactions"
        )

    # Validate transaction IDs
    transaction_ids = []

    for index, transaction in enumerate(transactions):
        transaction_id = transaction.get("transaction_id")

        if transaction_id is None or str(transaction_id).strip() == "":
            raise HTTPException(
                status_code=400,
                detail=f"Transaction at index {index} requires transaction_id"
            )

        transaction_ids.append(str(transaction_id))

    if len(transaction_ids) != len(set(transaction_ids)):
        raise HTTPException(
            status_code=400,
            detail="Duplicate transaction IDs are not allowed"
        )

    try:
        scored_transactions = []

        # Score every transaction using the existing service
        for index, transaction in enumerate(transactions):
            result = predict_generator_v2(transaction)

            scored_transactions.append({
                **result,
                "_original_index": index
            })

        # Deterministic ranking:
        # 1. Higher probability first
        # 2. Transaction ID ascending for ties
        # 3. Original position as final fallback
        scored_transactions.sort(
            key=lambda item: (
                -item["fraud_probability"],
                str(item["transaction_id"]),
                item["_original_index"]
            )
        )

        # Calculate exact review allocation
        total_transactions = len(scored_transactions)

        review_count = math.ceil(
            total_transactions * REVIEW_CAPACITY
        )

        # Add rank and review decision
        ranked_transactions = []

        for rank, item in enumerate(scored_transactions, start=1):
            item = item.copy()
            item.pop("_original_index", None)

            item["rank"] = rank
            item["review_selected"] = rank <= review_count

            item["decision_policy"] = (
            "Transactions ranked by fraud probability within this batch; "
            "top 2% review capacity allocated for this request."
            )

            ranked_transactions.append(item)

        selected_probabilities = [
            item["fraud_probability"]
            for item in ranked_transactions
            if item["review_selected"]
        ]

        return {
            "status": "success",
            "model_used": (
                ranked_transactions[0]["model_used"]
                if ranked_transactions else None
            ),
            "fallback_used": (
                any(txn.get("fallback_used", False)
                    for txn in ranked_transactions)
            ),
            "dataset_type": "Synthetic Experimental",
            "review_capacity": REVIEW_CAPACITY,
            "total_transactions": total_transactions,
            "review_count": review_count,
            "not_selected_count": total_transactions - review_count,
            "actual_review_workload": review_count / total_transactions,
            "cutoff_probability": selected_probabilities[-1],
            "transactions": ranked_transactions
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Generator V2 batch prediction failed: {str(e)}"
        )
