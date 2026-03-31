"""
Pydantic models for the model marketplace API.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    text_classification = "text_classification"
    sentiment_analysis = "sentiment_analysis"
    named_entity_recognition = "named_entity_recognition"
    text_generation = "text_generation"
    summarization = "summarization"
    translation = "translation"
    image_classification = "image_classification"
    image_generation = "image_generation"
    audio_transcription = "audio_transcription"
    audio_classification = "audio_classification"
    question_answering = "question_answering"
    embeddings = "embeddings"
    token_classification = "token_classification"
    zero_shot_classification = "zero_shot_classification"


class Category(str, Enum):
    text = "text"
    image = "image"
    audio = "audio"
    multimodal = "multimodal"


TASK_TO_CATEGORY: dict[str, Category] = {
    TaskType.text_classification: Category.text,
    TaskType.sentiment_analysis: Category.text,
    TaskType.named_entity_recognition: Category.text,
    TaskType.text_generation: Category.text,
    TaskType.summarization: Category.text,
    TaskType.translation: Category.text,
    TaskType.question_answering: Category.text,
    TaskType.embeddings: Category.text,
    TaskType.token_classification: Category.text,
    TaskType.zero_shot_classification: Category.text,
    TaskType.image_classification: Category.image,
    TaskType.image_generation: Category.image,
    TaskType.audio_transcription: Category.audio,
    TaskType.audio_classification: Category.audio,
}


class PublishModelRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=100)
    description: str = Field(..., min_length=10, max_length=1000)
    task_type: TaskType
    price_per_call: float = Field(..., gt=0, description="Price in USD per inference call")
    input_schema: dict[str, Any] = Field(..., description="JSON Schema describing the input")
    output_schema: dict[str, Any] = Field(..., description="JSON Schema describing the output")
    tags: list[str] = Field(default_factory=list)
    sample_input: dict[str, Any] | None = None
    sample_output: dict[str, Any] | None = None


class ModelRecord(BaseModel):
    id: str
    name: str
    description: str
    task_type: TaskType
    category: Category
    price_per_call: float
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    tags: list[str]
    sample_input: dict[str, Any] | None
    sample_output: dict[str, Any] | None
    mainlayer_resource_id: str | None
    publisher_id: str
    total_calls: int
    created_at: datetime
    updated_at: datetime


class ModelSummary(BaseModel):
    id: str
    name: str
    description: str
    task_type: TaskType
    category: Category
    price_per_call: float
    tags: list[str]
    total_calls: int
    created_at: datetime


class InferRequest(BaseModel):
    input: dict[str, Any] = Field(..., description="Input matching the model's input_schema")


class InferResponse(BaseModel):
    model_id: str
    model_name: str
    output: dict[str, Any]
    latency_ms: float
    charged_amount: float
    payment_id: str | None = None


class PublishResponse(BaseModel):
    model_id: str
    mainlayer_resource_id: str
    message: str
    payment_endpoint: str


class CategoryInfo(BaseModel):
    category: Category
    label: str
    description: str
    task_types: list[TaskType]
    model_count: int


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None


# ============================================================================
# Marketplace & Payment Models
# ============================================================================


class PublisherMetrics(BaseModel):
    """Publisher revenue and usage statistics."""
    publisher_id: str
    total_models: int
    total_revenue_usd: float
    this_month_usd: float
    total_inferences: int
    average_rating: float
    joined_at: datetime


class InferenceTransaction(BaseModel):
    """Record of an inference call and associated payment."""
    transaction_id: str
    model_id: str
    publisher_id: str
    amount_usd: float
    caller_id: str
    timestamp: datetime
    latency_ms: float
    status: str  # 'completed', 'failed', 'pending'


class ModelDiscoveryFilters(BaseModel):
    """Filters for browsing and discovering models."""
    category: Category | None = None
    task_type: TaskType | None = None
    tags: list[str] | None = None
    min_price: float | None = None
    max_price: float | None = None
    search_text: str | None = None
    sort_by: str = "popularity"  # 'popularity', 'newest', 'highest_rated', 'cheapest'
    page: int = 1
    limit: int = 20


class ModelPublishResponse(BaseModel):
    """Enhanced response when publishing a model."""
    model_id: str
    mainlayer_resource_id: str
    message: str
    payment_endpoint: str
    dashboard_url: str
    documentation_url: str
