"""
Mock inference engine for the model marketplace.

In production, route to the actual model serving infrastructure
(e.g., Hugging Face Inference API, vLLM, TorchServe, etc.).
"""
from __future__ import annotations

import random
import time
from typing import Any, Dict

from .models import ModelRecord, TaskType


def run_inference(model: ModelRecord, input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run mock inference for a model.

    Returns a plausible output matching the model's task type.
    Raises ValueError if required input fields are missing.
    """
    _validate_input(model, input_data)

    task = model.task_type
    if task == TaskType.sentiment_analysis:
        return _sentiment(input_data)
    elif task == TaskType.text_classification:
        return _text_classification(input_data, model)
    elif task == TaskType.named_entity_recognition:
        return _ner(input_data)
    elif task in (TaskType.text_generation, TaskType.summarization):
        return _text_generation(input_data, task)
    elif task == TaskType.translation:
        return _translation(input_data)
    elif task == TaskType.embeddings:
        return _embeddings(input_data)
    elif task == TaskType.question_answering:
        return _qa(input_data)
    elif task == TaskType.zero_shot_classification:
        return _zero_shot(input_data)
    elif task == TaskType.image_classification:
        return _image_classification(model)
    elif task == TaskType.image_generation:
        return _image_generation(input_data)
    elif task == TaskType.audio_transcription:
        return _audio_transcription()
    else:
        # Generic output for unrecognised task types
        return {"result": "Inference complete", "model": model.name}


def _validate_input(model: ModelRecord, input_data: Dict[str, Any]) -> None:
    required = model.input_schema.get("required", [])
    missing = [field for field in required if field not in input_data]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")


# ---------------------------------------------------------------------------
# Task-specific mock outputs
# ---------------------------------------------------------------------------


def _sentiment(inp: Dict[str, Any]) -> Dict[str, Any]:
    labels = ["positive", "negative", "neutral"]
    label = random.choice(labels)
    scores = {l: round(random.uniform(0.1, 0.9), 4) for l in labels}
    scores[label] = round(1.0 - sum(v for k, v in scores.items() if k != label), 4)
    return {"label": label, "score": scores[label], "scores": scores}


def _text_classification(inp: Dict[str, Any], model: ModelRecord) -> Dict[str, Any]:
    labels = model.tags or ["class_a", "class_b", "class_c"]
    chosen = random.choice(labels)
    return {
        "label": chosen,
        "score": round(random.uniform(0.6, 0.99), 4),
        "all_scores": {l: round(random.uniform(0.01, 0.4), 4) for l in labels},
    }


def _ner(inp: Dict[str, Any]) -> Dict[str, Any]:
    text = inp.get("text", "")
    words = text.split()
    entities = []
    entity_types = ["PERSON", "ORG", "GPE", "DATE", "MONEY"]
    for i, word in enumerate(words):
        if word[0].isupper() and len(word) > 2:
            entities.append({
                "word": word,
                "entity": random.choice(entity_types),
                "score": round(random.uniform(0.7, 0.99), 4),
                "start": sum(len(w) + 1 for w in words[:i]),
                "end": sum(len(w) + 1 for w in words[:i]) + len(word),
            })
    return {"entities": entities[:5]}


def _text_generation(inp: Dict[str, Any], task: TaskType) -> Dict[str, Any]:
    prompt = inp.get("text") or inp.get("prompt") or ""
    continuation = f"{prompt[:50]}... [generated continuation follows here]"
    return {
        "generated_text": continuation,
        "tokens_generated": random.randint(20, 200),
    }


def _translation(inp: Dict[str, Any]) -> Dict[str, Any]:
    text = inp.get("text", "")
    return {
        "translation_text": f"[Translated] {text}",
        "source_language": inp.get("source_lang", "en"),
        "target_language": inp.get("target_lang", "fr"),
    }


def _embeddings(inp: Dict[str, Any]) -> Dict[str, Any]:
    text = inp.get("text", "")
    dim = 768
    vector = [round(random.gauss(0, 0.1), 6) for _ in range(dim)]
    return {"embedding": vector, "dimensions": dim, "model": "mock-embedding-v1"}


def _qa(inp: Dict[str, Any]) -> Dict[str, Any]:
    question = inp.get("question", "")
    context = inp.get("context", "")
    words = context.split()
    answer_words = words[:8] if len(words) >= 8 else words
    return {
        "answer": " ".join(answer_words),
        "score": round(random.uniform(0.5, 0.99), 4),
        "start": 0,
        "end": len(" ".join(answer_words)),
    }


def _zero_shot(inp: Dict[str, Any]) -> Dict[str, Any]:
    labels = inp.get("candidate_labels", ["yes", "no", "maybe"])
    scores = {l: round(random.uniform(0.1, 1.0), 4) for l in labels}
    total = sum(scores.values())
    scores = {k: round(v / total, 4) for k, v in scores.items()}
    best = max(scores, key=scores.__getitem__)
    return {"label": best, "score": scores[best], "labels": labels, "scores": list(scores.values())}


def _image_classification(model: ModelRecord) -> Dict[str, Any]:
    classes = model.tags or ["cat", "dog", "bird", "car", "tree"]
    chosen = random.choice(classes)
    return {
        "label": chosen,
        "score": round(random.uniform(0.6, 0.99), 4),
        "top_k": [{
            "label": c,
            "score": round(random.uniform(0.01, 0.3), 4)
        } for c in classes[:3]],
    }


def _image_generation(inp: Dict[str, Any]) -> Dict[str, Any]:
    prompt = inp.get("prompt", "")
    return {
        "image_url": f"https://images.mainlayer.fr/generated/{hash(prompt) % 99999:05d}.png",
        "seed": random.randint(0, 2**31),
        "prompt": prompt,
    }


def _audio_transcription() -> Dict[str, Any]:
    return {
        "text": "This is a mock transcription of the provided audio file.",
        "language": "en",
        "duration_seconds": round(random.uniform(5.0, 120.0), 1),
        "word_count": random.randint(10, 200),
    }
