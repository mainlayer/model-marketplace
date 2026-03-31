"""
In-memory model registry with 10 pre-seeded sample models.
Swap this module for a real database (Postgres, MongoDB, etc.) in production.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from .models import Category, ModelRecord, TaskType, TASK_TO_CATEGORY


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# Seed data — 10 sample fine-tuned models
# ---------------------------------------------------------------------------

_SEED_MODELS: list[dict[str, Any]] = [
    {
        "name": "FinBERT Sentiment Analyzer",
        "description": (
            "Fine-tuned BERT model for financial news sentiment classification. "
            "Trained on 500k earnings call transcripts and news articles. "
            "Returns positive, negative, or neutral with confidence scores."
        ),
        "task_type": TaskType.sentiment_analysis,
        "price_per_call": 0.002,
        "tags": ["finance", "bert", "sentiment", "news"],
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Financial text to analyze"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": ["positive", "negative", "neutral"]},
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "scores": {
                    "type": "object",
                    "properties": {
                        "positive": {"type": "number"},
                        "negative": {"type": "number"},
                        "neutral": {"type": "number"},
                    },
                },
            },
        },
        "sample_input": {"text": "Apple reported record quarterly earnings, beating analyst expectations by 12%."},
        "sample_output": {
            "label": "positive",
            "score": 0.94,
            "scores": {"positive": 0.94, "negative": 0.03, "neutral": 0.03},
        },
    },
    {
        "name": "LegalNER Entity Extractor",
        "description": (
            "Named entity recognition model fine-tuned on 200k legal documents. "
            "Identifies parties, dates, monetary values, jurisdictions, statutes, "
            "and case citations with high precision."
        ),
        "task_type": TaskType.named_entity_recognition,
        "price_per_call": 0.005,
        "tags": ["legal", "ner", "contracts", "litigation"],
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Legal text to process"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "label": {"type": "string"},
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                            "confidence": {"type": "number"},
                        },
                    },
                }
            },
        },
        "sample_input": {"text": "Pursuant to 42 U.S.C. § 1983, plaintiff John Doe filed suit against the City of Springfield on March 15, 2024, seeking $2.5 million in damages."},
        "sample_output": {
            "entities": [
                {"text": "42 U.S.C. § 1983", "label": "STATUTE", "start": 12, "end": 28, "confidence": 0.99},
                {"text": "John Doe", "label": "PERSON", "start": 48, "end": 56, "confidence": 0.97},
                {"text": "City of Springfield", "label": "ORG", "start": 70, "end": 89, "confidence": 0.95},
                {"text": "March 15, 2024", "label": "DATE", "start": 93, "end": 107, "confidence": 0.98},
                {"text": "$2.5 million", "label": "MONEY", "start": 117, "end": 129, "confidence": 0.99},
            ]
        },
    },
    {
        "name": "MedCode ICD-10 Classifier",
        "description": (
            "Clinical text classifier that maps medical notes to ICD-10 diagnosis codes. "
            "Fine-tuned on 1M de-identified clinical records. Returns top-5 ICD-10 codes "
            "with confidence scores for each prediction."
        ),
        "task_type": TaskType.text_classification,
        "price_per_call": 0.008,
        "tags": ["medical", "icd-10", "clinical", "healthcare"],
        "input_schema": {
            "type": "object",
            "properties": {
                "clinical_note": {"type": "string", "description": "Clinical note or diagnosis text"},
            },
            "required": ["clinical_note"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "predictions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "icd10_code": {"type": "string"},
                            "description": {"type": "string"},
                            "confidence": {"type": "number"},
                        },
                    },
                    "maxItems": 5,
                }
            },
        },
        "sample_input": {"clinical_note": "Patient presents with persistent cough, fever of 101°F, and bilateral infiltrates on chest X-ray."},
        "sample_output": {
            "predictions": [
                {"icd10_code": "J18.9", "description": "Pneumonia, unspecified organism", "confidence": 0.87},
                {"icd10_code": "J22", "description": "Unspecified acute lower respiratory infection", "confidence": 0.06},
                {"icd10_code": "J06.9", "description": "Acute upper respiratory infection, unspecified", "confidence": 0.04},
                {"icd10_code": "R05", "description": "Cough", "confidence": 0.02},
                {"icd10_code": "R50.9", "description": "Fever, unspecified", "confidence": 0.01},
            ]
        },
    },
    {
        "name": "ToxicGuard Content Moderator",
        "description": (
            "Multi-label toxicity classifier for online content moderation. "
            "Detects hate speech, harassment, threats, sexual content, and spam "
            "with sub-100ms latency. Fine-tuned on 3M labeled social media posts."
        ),
        "task_type": TaskType.text_classification,
        "price_per_call": 0.001,
        "tags": ["moderation", "safety", "toxicity", "social-media"],
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Content to moderate"},
            },
            "required": ["text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "is_toxic": {"type": "boolean"},
                "categories": {
                    "type": "object",
                    "properties": {
                        "hate_speech": {"type": "number"},
                        "harassment": {"type": "number"},
                        "threats": {"type": "number"},
                        "sexual_content": {"type": "number"},
                        "spam": {"type": "number"},
                    },
                },
                "action": {"type": "string", "enum": ["allow", "review", "block"]},
            },
        },
        "sample_input": {"text": "Great product! Highly recommend to everyone."},
        "sample_output": {
            "is_toxic": False,
            "categories": {
                "hate_speech": 0.01,
                "harassment": 0.01,
                "threats": 0.00,
                "sexual_content": 0.00,
                "spam": 0.03,
            },
            "action": "allow",
        },
    },
    {
        "name": "E-commerce Intent Classifier",
        "description": (
            "Customer support intent classifier trained on 800k e-commerce support tickets. "
            "Classifies queries into 24 intent categories including returns, shipping, "
            "payment issues, and product inquiries for automated routing."
        ),
        "task_type": TaskType.zero_shot_classification,
        "price_per_call": 0.002,
        "tags": ["e-commerce", "intent", "customer-support", "routing"],
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Customer support query"},
                "candidate_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional custom labels (uses default 24 categories if omitted)",
                },
            },
            "required": ["query"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "intent": {"type": "string"},
                "confidence": {"type": "number"},
                "all_scores": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "score": {"type": "number"},
                        },
                    },
                },
            },
        },
        "sample_input": {"query": "My package was supposed to arrive yesterday but I still haven't received it."},
        "sample_output": {
            "intent": "shipping_delay",
            "confidence": 0.91,
            "all_scores": [
                {"label": "shipping_delay", "score": 0.91},
                {"label": "order_status", "score": 0.06},
                {"label": "missing_package", "score": 0.02},
            ],
        },
    },
    {
        "name": "CodeDocWriter",
        "description": (
            "Code documentation generator fine-tuned on 10M GitHub repositories. "
            "Generates accurate docstrings, inline comments, and README sections "
            "for Python, JavaScript, TypeScript, Go, and Rust."
        ),
        "task_type": TaskType.text_generation,
        "price_per_call": 0.004,
        "tags": ["code", "documentation", "developer-tools", "github"],
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Source code to document"},
                "language": {
                    "type": "string",
                    "enum": ["python", "javascript", "typescript", "go", "rust"],
                    "description": "Programming language",
                },
                "style": {
                    "type": "string",
                    "enum": ["google", "numpy", "sphinx", "jsdoc"],
                    "default": "google",
                },
            },
            "required": ["code", "language"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "documented_code": {"type": "string"},
                "summary": {"type": "string"},
                "tokens_generated": {"type": "integer"},
            },
        },
        "sample_input": {
            "code": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
            "language": "python",
            "style": "google",
        },
        "sample_output": {
            "documented_code": 'def fibonacci(n: int) -> int:\n    """Compute the nth Fibonacci number using recursion.\n\n    Args:\n        n: The position in the Fibonacci sequence (0-indexed).\n\n    Returns:\n        The nth Fibonacci number.\n\n    Raises:\n        RecursionError: For very large values of n.\n    """\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)',
            "summary": "Recursive Fibonacci implementation.",
            "tokens_generated": 87,
        },
    },
    {
        "name": "ResumeSummarizer Pro",
        "description": (
            "Extracts structured information from resumes and CVs. "
            "Identifies skills, work experience, education, certifications, and contact details. "
            "Fine-tuned on 500k anonymized resumes across 50 industries."
        ),
        "task_type": TaskType.summarization,
        "price_per_call": 0.003,
        "tags": ["hr", "resume", "extraction", "recruitment"],
        "input_schema": {
            "type": "object",
            "properties": {
                "resume_text": {"type": "string", "description": "Raw resume or CV text"},
                "max_length": {"type": "integer", "default": 300, "description": "Max summary length in words"},
            },
            "required": ["resume_text"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "skills": {"type": "array", "items": {"type": "string"}},
                "years_of_experience": {"type": "number"},
                "education_level": {"type": "string"},
                "top_roles": {"type": "array", "items": {"type": "string"}},
            },
        },
        "sample_input": {"resume_text": "Jane Smith | jane@email.com\n\nSenior Software Engineer with 8 years of experience...\nSkills: Python, Kubernetes, AWS, React\nMS Computer Science, Stanford 2015"},
        "sample_output": {
            "summary": "Senior Software Engineer with 8 years of full-stack and cloud experience. Strong background in Python, Kubernetes, and AWS.",
            "skills": ["Python", "Kubernetes", "AWS", "React"],
            "years_of_experience": 8,
            "education_level": "Masters",
            "top_roles": ["Senior Software Engineer", "Backend Engineer", "Cloud Architect"],
        },
    },
    {
        "name": "MultiLang Translator EN↔15",
        "description": (
            "High-quality neural machine translation model supporting 15 language pairs "
            "with English as pivot language. Optimized for technical and business documents. "
            "Fine-tuned with domain-specific corpora for accuracy on specialized vocabulary."
        ),
        "task_type": TaskType.translation,
        "price_per_call": 0.003,
        "tags": ["translation", "multilingual", "nlp", "business"],
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to translate"},
                "source_lang": {
                    "type": "string",
                    "description": "ISO 639-1 source language code",
                    "enum": ["en", "es", "fr", "de", "it", "pt", "nl", "ja", "ko", "zh", "ar", "hi", "ru", "pl", "tr"],
                },
                "target_lang": {
                    "type": "string",
                    "description": "ISO 639-1 target language code",
                    "enum": ["en", "es", "fr", "de", "it", "pt", "nl", "ja", "ko", "zh", "ar", "hi", "ru", "pl", "tr"],
                },
            },
            "required": ["text", "source_lang", "target_lang"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "translated_text": {"type": "string"},
                "detected_language": {"type": "string"},
                "confidence": {"type": "number"},
                "character_count": {"type": "integer"},
            },
        },
        "sample_input": {"text": "The quarterly earnings report exceeded market expectations.", "source_lang": "en", "target_lang": "es"},
        "sample_output": {
            "translated_text": "El informe de ganancias trimestrales superó las expectativas del mercado.",
            "detected_language": "en",
            "confidence": 0.99,
            "character_count": 58,
        },
    },
    {
        "name": "ProductVision Classifier",
        "description": (
            "Image classification model fine-tuned on 2M e-commerce product images. "
            "Returns top-5 product categories with confidence scores. "
            "Supports JPEG, PNG, and WebP up to 5MB. Ideal for catalog automation."
        ),
        "task_type": TaskType.image_classification,
        "price_per_call": 0.005,
        "tags": ["image", "e-commerce", "product", "computer-vision"],
        "input_schema": {
            "type": "object",
            "properties": {
                "image_url": {"type": "string", "format": "uri", "description": "Public URL of the product image"},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            },
            "required": ["image_url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "predictions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string"},
                            "subcategory": {"type": "string"},
                            "confidence": {"type": "number"},
                        },
                    },
                },
                "processing_time_ms": {"type": "number"},
            },
        },
        "sample_input": {"image_url": "https://example.com/product.jpg", "top_k": 3},
        "sample_output": {
            "predictions": [
                {"category": "Electronics", "subcategory": "Wireless Headphones", "confidence": 0.92},
                {"category": "Electronics", "subcategory": "Audio Equipment", "confidence": 0.06},
                {"category": "Accessories", "subcategory": "Personal Audio", "confidence": 0.02},
            ],
            "processing_time_ms": 45,
        },
    },
    {
        "name": "WhisperFine Medical Transcriber",
        "description": (
            "Speech-to-text model fine-tuned on clinical dictations and medical terminology. "
            "Achieves 96.4% word accuracy on medical audio. Automatically formats output "
            "with speaker diarization and punctuation for clinical documentation workflows."
        ),
        "task_type": TaskType.audio_transcription,
        "price_per_call": 0.012,
        "tags": ["audio", "medical", "transcription", "speech-to-text"],
        "input_schema": {
            "type": "object",
            "properties": {
                "audio_url": {"type": "string", "format": "uri", "description": "Public URL to audio file (MP3, WAV, M4A, max 25MB)"},
                "include_timestamps": {"type": "boolean", "default": False},
                "diarize": {"type": "boolean", "default": False, "description": "Identify different speakers"},
            },
            "required": ["audio_url"],
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "transcript": {"type": "string"},
                "segments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "speaker": {"type": "string"},
                            "text": {"type": "string"},
                            "start_ms": {"type": "integer"},
                            "end_ms": {"type": "integer"},
                        },
                    },
                },
                "duration_seconds": {"type": "number"},
                "word_count": {"type": "integer"},
            },
        },
        "sample_input": {"audio_url": "https://example.com/dictation.mp3", "diarize": True},
        "sample_output": {
            "transcript": "Patient is a 45-year-old male presenting with chest pain radiating to the left arm. Blood pressure 140 over 90. Recommend ECG and troponin levels.",
            "segments": [
                {"speaker": "Physician", "text": "Patient is a 45-year-old male presenting with chest pain radiating to the left arm.", "start_ms": 0, "end_ms": 4200},
                {"speaker": "Physician", "text": "Blood pressure 140 over 90.", "start_ms": 4300, "end_ms": 5800},
            ],
            "duration_seconds": 8.1,
            "word_count": 28,
        },
    },
]


class ModelsDB:
    """In-memory model registry. Replace with a real database for production."""

    def __init__(self) -> None:
        self._models: dict[str, ModelRecord] = {}
        self._seed()

    def _seed(self) -> None:
        for data in _SEED_MODELS:
            task_type = data["task_type"]
            model = ModelRecord(
                id=str(uuid.uuid4()),
                name=data["name"],
                description=data["description"],
                task_type=task_type,
                category=TASK_TO_CATEGORY[task_type],
                price_per_call=data["price_per_call"],
                input_schema=data["input_schema"],
                output_schema=data["output_schema"],
                tags=data["tags"],
                sample_input=data.get("sample_input"),
                sample_output=data.get("sample_output"),
                mainlayer_resource_id=f"res_{uuid.uuid4().hex[:16]}",
                publisher_id="system",
                total_calls=0,
                created_at=_now(),
                updated_at=_now(),
            )
            self._models[model.id] = model

    # ------------------------------------------------------------------
    # CRUD helpers
    # ------------------------------------------------------------------

    def get_all(self) -> list[ModelRecord]:
        return list(self._models.values())

    def get_by_id(self, model_id: str) -> ModelRecord | None:
        return self._models.get(model_id)

    def create(self, record: ModelRecord) -> ModelRecord:
        self._models[record.id] = record
        return record

    def increment_calls(self, model_id: str) -> None:
        model = self._models.get(model_id)
        if model:
            self._models[model_id] = model.model_copy(
                update={"total_calls": model.total_calls + 1, "updated_at": _now()}
            )


# Singleton instance used by FastAPI dependency injection
_db_instance: ModelsDB | None = None


def get_db() -> ModelsDB:
    global _db_instance
    if _db_instance is None:
        _db_instance = ModelsDB()
    return _db_instance
