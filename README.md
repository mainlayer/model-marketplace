# Model Marketplace

![CI](https://github.com/mainlayer/model-marketplace/actions/workflows/ci.yml/badge.svg) ![License](https://img.shields.io/badge/license-MIT-blue)

Production-ready marketplace for publishing and running fine-tuned AI models. Supports per-inference metering with Mainlayer payment infrastructure.

## Features

**For Model Users**
- Browse models by category, task type, and tags
- Search full-text across model names and descriptions
- Run inference with instant per-call billing
- View pricing, ratings, and documentation
- Automatic payment verification

**For Model Publishers**
- Publish fine-tuned models in minutes
- Set custom price per inference call
- Real-time earnings dashboard
- Comprehensive API documentation
- Automatic settlement via Mainlayer

## Quick Start

### Prerequisites
- Python 3.11+
- Mainlayer account and API key from https://docs.mainlayer.fr

### Installation

```bash
git clone https://github.com/mainlayer/model-marketplace
cd model-marketplace
pip install -e .
```

### Run Locally

```bash
export MAINLAYER_API_KEY="sk_test_xxx"
uvicorn src.main:app --port 8004 --reload
```

Open http://localhost:8004/docs for interactive API documentation.

## Usage Examples

### Browse Models

```python
import httpx

response = httpx.get(
    "http://localhost:8004/models",
    params={
        "category": "text",
        "sort_by": "popularity",
        "limit": 10
    }
)
models = response.json()["items"]
for model in models:
    print(f"{model['name']}: ${model['price_per_call']}/call")
```

### Run Inference (Paid)

```python
import httpx

# 1. Get your payment token from Mainlayer checkout
caller_token = "tok_paid_xxx"

# 2. Run inference — charged per call
response = httpx.post(
    "http://localhost:8004/models/sentiment-v2/infer",
    headers={"X-Caller-Token": caller_token},
    json={"input": {"text": "Apple earnings beat expectations by 15%"}}
)

if response.status_code == 402:
    # Payment required - user must complete checkout
    print("Checkout required")
else:
    result = response.json()
    print(f"Output: {result['output']}")
    print(f"Cost: ${result['charged_amount']}")
    print(f"Latency: {result['latency_ms']}ms")
    print(f"Payment ID: {result['payment_id']}")
```

### Publish a Model

```python
import httpx

response = httpx.post(
    "http://localhost:8004/models",
    headers={
        "X-Publisher-Id": "pub_123",
        "X-Mainlayer-Key": "sk_test_xxx"
    },
    json={
        "name": "Fine-tuned Sentiment Classifier",
        "description": "Accurately classifies sentiment in product reviews",
        "task_type": "sentiment_analysis",
        "price_per_call": 0.05,  # $0.05 per inference
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"]
        },
        "output_schema": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "score": {"type": "number"}
            }
        },
        "tags": ["sentiment-analysis", "nlp", "production"],
        "sample_input": {"text": "Great product!"},
        "sample_output": {"label": "positive", "score": 0.95}
    }
)

published = response.json()
print(f"Model ID: {published['model_id']}")
print(f"Dashboard: {published['dashboard_url']}")
```

### Get Publisher Earnings

```python
import httpx

response = httpx.get(
    "http://localhost:8004/publishers/pub_123/stats",
    headers={"X-Mainlayer-Key": "sk_test_xxx"}
)

stats = response.json()
print(f"Total earnings: ${stats['total_revenue_usd']}")
print(f"This month: ${stats['this_month_usd']}")
print(f"Total inferences: {stats['total_inferences']}")
```

## API Reference

### Browse Models

**GET /models**

Paginate, search, and filter available models.

**Query Parameters**
- `category`: Filter by category (text, image, audio, multimodal)
- `task_type`: Filter by task type (e.g., sentiment_analysis, image_classification)
- `tags`: Filter by tags (comma-separated)
- `search`: Full-text search on name and description
- `page`: Page number (default: 1)
- `per_page`: Results per page (default: 20, max: 100)
- `sort_by`: Sort order (popularity, newest, highest_rated, cheapest)

**Response**
```json
{
  "items": [
    {
      "id": "sentiment-v2",
      "name": "Fine-tuned Sentiment Classifier",
      "description": "Accurately classifies sentiment...",
      "task_type": "sentiment_analysis",
      "category": "text",
      "price_per_call": 0.05,
      "tags": ["nlp", "sentiment"],
      "total_calls": 12543,
      "created_at": "2024-01-15T10:30:00Z"
    }
  ],
  "total": 42,
  "page": 1,
  "per_page": 20
}
```

### Run Inference

**POST /models/{model_id}/infer**

Execute inference on a model. Charges the caller's account.

**Headers**
- `X-Caller-Token` (required): Mainlayer payment token from checkout

**Body**
```json
{
  "input": {
    "text": "Apple earnings beat expectations by 15%"
  }
}
```

**Response (200)**
```json
{
  "model_id": "sentiment-v2",
  "model_name": "Fine-tuned Sentiment Classifier",
  "output": {
    "label": "positive",
    "score": 0.94
  },
  "latency_ms": 45.32,
  "charged_amount": 0.05,
  "payment_id": "pay_xxx"
}
```

**Response (402 - Payment Required)**
```json
{
  "detail": "Payment failed: Insufficient funds"
}
```

### Publish Model

**POST /models**

Register a new fine-tuned model and set pricing.

**Headers**
- `X-Publisher-Id`: Your publisher identifier
- `X-Mainlayer-Key` (required): Your Mainlayer API key

**Body**
```json
{
  "name": "Fine-tuned Sentiment Classifier",
  "description": "Accurate sentiment analysis for product reviews",
  "task_type": "sentiment_analysis",
  "price_per_call": 0.05,
  "input_schema": {...},
  "output_schema": {...},
  "tags": ["nlp", "sentiment"],
  "sample_input": {...},
  "sample_output": {...}
}
```

**Response (201)**
```json
{
  "model_id": "sentiment-v2",
  "mainlayer_resource_id": "res_xxx",
  "message": "Model 'Fine-tuned Sentiment Classifier' published successfully.",
  "payment_endpoint": "/models/sentiment-v2/infer",
  "dashboard_url": "https://app.mainlayer.fr/publisher/models",
  "documentation_url": "https://docs.mainlayer.fr/models"
}
```

### Get Publisher Stats

**GET /publishers/{publisher_id}/stats**

Retrieve earnings and performance metrics.

**Headers**
- `X-Mainlayer-Key` (required): Your Mainlayer API key

**Response**
```json
{
  "publisher_id": "pub_123",
  "total_models": 5,
  "total_revenue_usd": 1234.56,
  "this_month_usd": 234.50,
  "total_inferences": 23450,
  "average_rating": 4.7,
  "joined_at": "2024-01-01T00:00:00Z"
}
```

## Architecture

```
model-marketplace/
├── src/
│   ├── main.py              # FastAPI application
│   ├── models.py            # Pydantic schemas
│   ├── registry.py          # In-memory model registry
│   ├── inference.py         # Mock inference engine
│   ├── models_db.py         # Persistent storage
│   └── __init__.py
├── tests/                   # Test suite
├── examples/                # Usage examples
├── pyproject.toml          # Project config
└── README.md
```

## Integrating with Your Serving Infrastructure

Replace `run_inference()` in `src/inference.py` with your actual serving infra:

```python
async def run_inference(model: ModelRecord, input_data: dict) -> dict:
    # Option 1: Call your inference API
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"https://serving.internal/models/{model.id}/predict",
            json=input_data
        )
        return resp.json()

    # Option 2: Load model from HuggingFace and run locally
    # from transformers import pipeline
    # pipe = pipeline(model.id)
    # return {"output": pipe(input_data)}
```

## Database Setup (Production)

Replace in-memory registry with persistent storage:

```python
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

engine = create_engine("postgresql://...")
Base.metadata.create_all(engine)

async def publish_model(payload: PublishModelRequest):
    with Session(engine) as session:
        model = ModelRecord(**payload.dict(), publisher_id=publisher_id)
        session.add(model)
        session.commit()
        return model
```

## Environment Variables

```env
MAINLAYER_API_KEY=sk_test_xxx          # Your API key
MAINLAYER_BASE_URL=https://api.mainlayer.fr
NODE_ENV=production
```

## Testing

```bash
pytest tests/                    # Run all tests
pytest tests/ -v               # Verbose
pytest tests/ --cov           # With coverage
```

## Cost Structure

- **Per-inference metering**: Pay only for what you use
- **Mainlayer processing**: Free (covered by platform margins)
- **Publisher settlement**: 100% of inference revenue
- **Withdrawals**: Available in publisher dashboard

## Security

- API keys validated server-side only
- Payment verification via Mainlayer SDK
- Input validation on all endpoints
- CORS configured appropriately
- No sensitive data in responses

## Support & Documentation

- **Mainlayer Docs**: https://docs.mainlayer.fr
- **GitHub Issues**: https://github.com/mainlayer/model-marketplace/issues
- **Examples**: See `/examples` directory

## License

MIT
