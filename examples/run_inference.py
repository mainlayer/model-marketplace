"""
Example: Browse models and run inference.

Usage:
    MAINLAYER_TOKEN=<your-token> python examples/run_inference.py
"""
import os
import httpx

BASE_URL = "http://localhost:8004"
TOKEN = os.getenv("MAINLAYER_TOKEN", "demo-token")


def main() -> None:
    # Browse models
    resp = httpx.get(f"{BASE_URL}/models", params={"task_type": "sentiment_analysis"})
    resp.raise_for_status()
    models = resp.json()["items"]
    print(f"Found {len(models)} sentiment analysis model(s)\n")

    if not models:
        print("No models available.")
        return

    model = models[0]
    print(f"Using: {model['name']} — ${model['price_per_call']}/call")
    print(f"ID: {model['id']}\n")

    # Run inference
    resp = httpx.post(
        f"{BASE_URL}/models/{model['id']}/infer",
        headers={"x-caller-token": TOKEN},
        json={"input": {"text": "This quarterly report exceeded all expectations. Outstanding results!"}},
    )
    if resp.status_code == 402:
        print("Payment required. Top up your Mainlayer balance at https://mainlayer.fr")
        return
    resp.raise_for_status()

    result = resp.json()
    print(f"Output: {result['output']}")
    print(f"Latency: {result['latency_ms']:.1f}ms")
    print(f"Charged: ${result['charged_amount']}")
    print(f"Payment ID: {result['payment_id']}")


if __name__ == "__main__":
    main()
