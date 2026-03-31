"""
Example: Publish a fine-tuned model on the marketplace.

Usage:
    MAINLAYER_API_KEY=<key> python examples/publish_model.py
"""
import os
import httpx

BASE_URL = "http://localhost:8004"
API_KEY = os.getenv("MAINLAYER_API_KEY", "demo-key")


def main() -> None:
    headers = {"x-mainlayer-key": API_KEY, "x-publisher-id": "my-publisher-001"}

    resp = httpx.post(
        f"{BASE_URL}/models",
        headers=headers,
        json={
            "name": "TweetSentiment Pro",
            "description": "BERT model fine-tuned on 10M tweets for sentiment classification.",
            "task_type": "sentiment_analysis",
            "price_per_call": 0.001,
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            "output_schema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "score": {"type": "number"},
                },
            },
            "tags": ["twitter", "social-media", "sentiment"],
            "sample_input": {"text": "I love this product!"},
            "sample_output": {"label": "positive", "score": 0.98},
        },
    )
    resp.raise_for_status()
    result = resp.json()
    print(f"Model published: {result['model_id']}")
    print(f"Mainlayer resource: {result['mainlayer_resource_id']}")
    print(f"Inference endpoint: {result['payment_endpoint']}")


if __name__ == "__main__":
    main()
