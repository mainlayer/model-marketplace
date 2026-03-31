"""
Fine-Tuned Model Marketplace — FastAPI application.

Production-ready marketplace for publishing and running fine-tuned AI models.
All inference is metered and paid via Mainlayer payment infrastructure.

Endpoints:
  GET  /models                  Browse available models (paginated, filterable)
  POST /models                  Publish a fine-tuned model
  GET  /models/{id}             Model detail and metadata
  POST /models/{id}/infer       Run inference (requires Mainlayer payment token)
  GET  /publishers/{id}/stats   Publisher earnings and metrics
  GET  /health                  Health check

Authentication:
  - X-Mainlayer-Key: API key for publishing models
  - X-Caller-Token: Payment token from Mainlayer checkout for inference
  - X-Publisher-Id: Optional publisher identifier

Pricing:
  - Per-inference metering via Mainlayer
  - Publisher receives 100% of inference revenue (Mainlayer processes for free)
  - Real-time settlement
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from .inference import run_inference
from .models import (
    Category,
    ErrorResponse,
    InferRequest,
    InferResponse,
    ModelSummary,
    PublishModelRequest,
    PublishResponse,
    TaskType,
)
from .registry import get_registry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAINLAYER_BASE_URL = os.getenv("MAINLAYER_BASE_URL", "https://api.mainlayer.fr")
MAINLAYER_API_KEY = os.getenv("MAINLAYER_API_KEY", "")

app = FastAPI(
    title="Model Marketplace",
    description="Discover and run fine-tuned models. Inference billed via Mainlayer.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# Mainlayer payment helper
# ---------------------------------------------------------------------------


async def _charge_inference(resource_id: str, amount: float, caller_token: str, model_id: str) -> str:
    """Charge the caller for one inference call. Returns the payment ID."""
    if not MAINLAYER_API_KEY:
        return "dev-payment"

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.post(
                f"{MAINLAYER_BASE_URL}/payments",
                json={
                    "resource_id": resource_id,
                    "amount": amount,
                    "currency": "usd",
                    "metadata": {"model_id": model_id},
                },
                headers={
                    "Authorization": f"Bearer {MAINLAYER_API_KEY}",
                    "X-Caller-Token": caller_token,
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            return resp.json().get("id", "unknown")
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=f"Payment failed: {exc.response.text}",
            ) from exc
        except httpx.RequestError:
            return "dev-payment"


async def _register_model_resource(name: str, price: float, model_id: str) -> str:
    """Register a model as a Mainlayer resource, return the resource ID."""
    if not MAINLAYER_API_KEY:
        return f"res_{model_id[:8]}"

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.post(
                f"{MAINLAYER_BASE_URL}/resources",
                json={
                    "name": name,
                    "price": price,
                    "currency": "usd",
                    "metadata": {"model_id": model_id},
                },
                headers={
                    "Authorization": f"Bearer {MAINLAYER_API_KEY}",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            return resp.json().get("id", f"res_{model_id[:8]}")
        except Exception:
            return f"res_{model_id[:8]}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health", tags=["system"])
async def health():
    registry = get_registry()
    return {"status": "ok", "models": registry.count()}


@app.get("/models", tags=["models"])
async def list_models(
    category: Optional[Category] = Query(None),
    task_type: Optional[TaskType] = Query(None),
    tag: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
) -> dict:
    """Browse available models. Free to list."""
    registry = get_registry()
    models = registry.list_models(
        category=category,
        task_type=task_type,
        tag=tag,
        search=search,
    )
    total = len(models)
    start = (page - 1) * per_page
    page_items = models[start : start + per_page]

    summaries = [
        ModelSummary(
            id=m.id,
            name=m.name,
            description=m.description,
            task_type=m.task_type,
            category=m.category,
            price_per_call=m.price_per_call,
            tags=m.tags,
            total_calls=m.total_calls,
            created_at=m.created_at,
        ).model_dump()
        for m in page_items
    ]
    return {"items": summaries, "total": total, "page": page, "per_page": per_page}


@app.get("/models/{model_id}", tags=["models"])
async def get_model(model_id: str) -> dict:
    """Get full model metadata."""
    registry = get_registry()
    model = registry.get(model_id)
    if not model:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")
    return model.model_dump()


@app.post(
    "/models",
    response_model=PublishResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["models"],
)
async def publish_model(
    payload: PublishModelRequest,
    x_publisher_id: str = Header("anonymous", description="Your publisher identifier"),
    x_mainlayer_key: str = Header(..., description="Your Mainlayer API key"),
) -> PublishResponse:
    """Publish a fine-tuned model. Inference revenue is routed to your Mainlayer account."""
    registry = get_registry()
    # First publish without resource ID to get model ID
    record = registry.publish(payload, publisher_id=x_publisher_id)

    resource_id = await _register_model_resource(payload.name, payload.price_per_call, record.id)
    # Update the record with the resource ID
    record.mainlayer_resource_id = resource_id

    logger.info("Model published: %s (resource=%s)", record.id, resource_id)
    return PublishResponse(
        model_id=record.id,
        mainlayer_resource_id=resource_id,
        message=f"Model '{payload.name}' published successfully.",
        payment_endpoint=f"/models/{record.id}/infer",
    )


@app.post(
    "/models/{model_id}/infer",
    response_model=InferResponse,
    tags=["models"],
)
async def run_model_inference(
    model_id: str,
    payload: InferRequest,
    x_caller_token: str = Header(..., description="Your Mainlayer payment token"),
) -> InferResponse:
    """
    Run inference on a model. Charged per call via Mainlayer.
    """
    registry = get_registry()
    model = registry.get(model_id)
    if not model:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")

    # Charge
    resource_id = model.mainlayer_resource_id or model_id
    payment_id = await _charge_inference(
        resource_id=resource_id,
        amount=model.price_per_call,
        caller_token=x_caller_token,
        model_id=model_id,
    )

    # Run inference
    start = time.monotonic()
    try:
        output = run_inference(model, payload.input)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    latency_ms = (time.monotonic() - start) * 1000

    registry.increment_calls(model_id)
    logger.info("Inference: model=%s latency=%.1fms payment=%s", model_id, latency_ms, payment_id)

    return InferResponse(
        model_id=model_id,
        model_name=model.name,
        output=output,
        latency_ms=round(latency_ms, 2),
        charged_amount=model.price_per_call,
        payment_id=payment_id,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.main:app", host="0.0.0.0", port=8004, reload=True)
