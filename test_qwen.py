"""
test_qwen.py
Quick test script for Qwen3.5-0.8B via llama-server.

First, start the server in another terminal:
  ./llama-server -m qwen3.5-0.8b-q4.gguf -c 1024 --threads 4 --port 8080 --reasoning off
"""

import requests

BASE_URL = "http://localhost:8080"


def chat(prompt, system="Answer directly and concisely."):
    """Send one message to the model and return the answer text."""
    response = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": "qwen3.5-0.8b",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 256,
        },
    )
    return response.json()["choices"][0]["message"]["content"]


if __name__ == "__main__":
    # Basic test
    print("=== Basic test ===")
    print(chat("What is a stop-loss?"))

    # Trading test
    print("\n=== Trading test ===")
    print(
        chat(
            "RSI: 28, MACD crossed up, price at support. What does this suggest?",
            system="You are a technical trading analyst. Answer in at most 3 sentences.",
        )
    )

    # Calculation test
    print("\n=== Calculation test ===")
    print(
        chat(
            "If I bought 100 shares at $50 and sold at $57, what was my percentage gain?"
        )
    )

    # Interactive mode
    print("\n=== Interactive chat (type 'exit' to quit) ===")
    while True:
        question = input("\nYou: ")
        if question.lower() in ["exit", "quit"]:
            break
        answer = chat(question)
        print(f"Qwen: {answer}")
