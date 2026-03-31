# model-marketplace
![CI](https://github.com/mainlayer/model-marketplace/actions/workflows/ci.yml/badge.svg) ![License](https://img.shields.io/badge/license-MIT-blue)

Fine-tuned model marketplace. Publish models, set a price per inference call, and let Mainlayer handle billing automatically.

## Install

```bash
pip install mainlayer fastapi uvicorn httpx
```

## Quickstart

```python
import httpx

# Browse available models
models = httpx.get("http://localhost:8004/models").json()["items"]
model_id = models[0]["id"]

# Run inference — charged per call via Mainlayer
result = httpx.post(
    f"http://localhost:8004/models/{model_id}/infer",
    headers={"x-caller-token": "your-mainlayer-token"},
    json={"input": {"text": "Apple earnings beat expectations by 15%"}},
).json()
print(result["output"])       # {"label": "positive", "score": 0.94}
print(result["payment_id"])   # Mainlayer transaction reference
```

## Features

- Pre-seeded with 10 realistic fine-tuned models across text, image, and audio tasks
- Publish your own models and earn per-inference revenue
- Mock inference engine (swap with real serving infra in production)
- Per-call Mainlayer billing with 402 on payment failure
- Full-text search and category/task-type filtering

## Run locally

```bash
MAINLAYER_API_KEY=... uvicorn src.main:app --port 8004 --reload
```

📚 [mainlayer.fr](https://mainlayer.fr)
