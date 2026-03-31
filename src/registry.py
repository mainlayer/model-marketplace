"""
Model registry — in-memory store for published fine-tuned models.

Wraps models_db.py (the seeded data store) and adds publish/lookup helpers.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from .models import Category, ModelRecord, ModelSummary, PublishModelRequest, TASK_TO_CATEGORY
from .models_db import ModelsDB, get_db

# Singleton registry instance
_registry: Optional["ModelRegistry"] = None


class ModelRegistry:
    """Thin wrapper around ModelsDB with search and publish helpers."""

    def __init__(self) -> None:
        self._db: ModelsDB = get_db()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def publish(
        self,
        request: PublishModelRequest,
        publisher_id: str,
        mainlayer_resource_id: Optional[str] = None,
    ) -> ModelRecord:
        model_id = f"mdl_{uuid.uuid4().hex[:12]}"
        now = datetime.now(tz=timezone.utc)
        record = ModelRecord(
            id=model_id,
            name=request.name,
            description=request.description,
            task_type=request.task_type,
            category=TASK_TO_CATEGORY.get(request.task_type, Category.text),
            price_per_call=request.price_per_call,
            input_schema=request.input_schema,
            output_schema=request.output_schema,
            tags=request.tags,
            sample_input=request.sample_input,
            sample_output=request.sample_output,
            mainlayer_resource_id=mainlayer_resource_id,
            publisher_id=publisher_id,
            total_calls=0,
            created_at=now,
            updated_at=now,
        )
        self._db.create(record)
        return record

    def get(self, model_id: str) -> Optional[ModelRecord]:
        return self._db.get_by_id(model_id)

    def list_models(
        self,
        category: Optional[Category] = None,
        task_type: Optional[str] = None,
        tag: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[ModelRecord]:
        models = self._db.get_all()
        if category:
            models = [m for m in models if m.category == category]
        if task_type:
            models = [m for m in models if m.task_type == task_type]
        if tag:
            models = [m for m in models if tag.lower() in [t.lower() for t in m.tags]]
        if search:
            kw = search.lower()
            models = [m for m in models if kw in m.name.lower() or kw in m.description.lower()]
        return models

    def increment_calls(self, model_id: str) -> None:
        self._db.increment_calls(model_id)

    def count(self) -> int:
        return len(self._db.get_all())


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
