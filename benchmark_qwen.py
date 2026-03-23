"""
benchmark_qwen.py
Benchmark Qwen3.5-0.8B with quality scoring plus RAM/CPU/speed profiling.

First, start the server:
  ./llama-server -m qwen3.5-0.8b-q4.gguf -c 1024 --threads 4 --port 8080 --reasoning off

Usage:
  python3 benchmark_qwen.py
"""

import json
import os
import subprocess
import time

import requests

BASE_URL = "http://localhost:8080"
RESULTS_FILE = "benchmark_results.json"

# ===== TESTS =====
TESTS = [
    # Concepts
    {
        "category": "Concepts",
        "question": "What is a stop-loss?",
        "expected_answer": "an order that closes a position to limit losses",
        "keywords": ["order", "loss", "limit", "close", "price"],
    },
    {
        "category": "Concepts",
        "question": "What is the difference between a limit order and a market order?",
        "expected_answer": "limit executes at a specific price, market executes at current price",
        "keywords": ["price", "specific", "current", "immediate", "guarantee"],
    },
    {
        "category": "Concepts",
        "question": "What is leverage in trading?",
        "expected_answer": "using borrowed capital to increase exposure",
        "keywords": ["borrowed", "margin", "exposure", "amplify", "risk"],
    },
    # Indicators
    {
        "category": "Indicators",
        "question": "What does an RSI of 28 indicate?",
        "expected_answer": "oversold, possible bullish rebound",
        "keywords": ["oversold", "30", "buy", "rebound"],
    },
    {
        "category": "Indicators",
        "question": "What does an RSI of 82 indicate?",
        "expected_answer": "overbought, possible bearish correction",
        "keywords": ["overbought", "70", "sell", "correction"],
    },
    {
        "category": "Indicators",
        "question": "What is a golden cross between MA50 and MA200?",
        "expected_answer": "bullish signal when MA50 crosses above MA200",
        "keywords": ["bullish", "cross", "above", "buy"],
    },
    # Calculations
    {
        "category": "Calculation",
        "question": "I bought 100 shares at $50 and sold at $57. What was my percentage gain?",
        "expected_answer": "14%",
        "keywords": ["14"],
    },
    {
        "category": "Calculation",
        "question": "Account: $50,000. Risk: 2%. Stop-loss is $3 from entry. How many shares should I buy?",
        "expected_answer": "333 shares",
        "keywords": ["333"],
    },
    {
        "category": "Calculation",
        "question": "Win rate: 40%, average win $600, average loss $300. What is expectancy per trade?",
        "expected_answer": "expectancy = 0.4*600 - 0.6*300 = 240 - 180 = +$60",
        "keywords": ["60"],
    },
    {
        "category": "Calculation",
        "question": "Price goes up 10% and then down 10%. What is the final price if it started at $100?",
        "expected_answer": "$99 (not unchanged)",
        "keywords": ["99"],
    },
    # Scenarios
    {
        "category": "Scenario",
        "question": "RSI: 28, MACD crossed up, price at support, high volume. What should I do?",
        "expected_answer": "buy signal with multiple confirmations",
        "keywords": ["buy", "bullish", "support", "confirm", "entry"],
    },
    {
        "category": "Scenario",
        "question": "Price breaks resistance with 3x average volume. What does it indicate?",
        "expected_answer": "volume-confirmed breakout, strong bullish signal",
        "keywords": ["breakout", "bullish", "volume", "confirm"],
    },
    # Patterns
    {
        "category": "Patterns",
        "question": "Describe the double top pattern.",
        "expected_answer": "bearish reversal pattern with two highs at similar levels",
        "keywords": ["bearish", "high", "reversal", "resistance", "two"],
    },
    {
        "category": "Patterns",
        "question": "What does a hammer candlestick indicate?",
        "expected_answer": "possible bullish reversal with long lower wick",
        "keywords": ["reversal", "bullish", "wick", "lower", "shadow"],
    },
    # Risk management
    {
        "category": "Risk",
        "question": "Explain the 1-2% risk management rule.",
        "expected_answer": "do not risk more than 1-2% of account capital per trade",
        "keywords": ["1%", "2%", "capital", "account", "trade", "risk"],
    },
]


def get_system_stats():
    """Capture RAM/CPU stats and llama-server process usage."""
    stats = {}

    try:
        mem = subprocess.run(["free", "-m"], capture_output=True, text=True)
        lines = mem.stdout.strip().split("\n")
        parts = lines[1].split()
        stats["ram_total_mb"] = int(parts[1])
        stats["ram_used_mb"] = int(parts[2])
        stats["ram_free_mb"] = int(parts[3])
        stats["ram_available_mb"] = int(parts[6])
    except Exception:
        stats["ram_total_mb"] = 0
        stats["ram_used_mb"] = 0

    try:
        load = os.getloadavg()
        stats["cpu_load_1min"] = round(load[0], 2)
        stats["cpu_load_5min"] = round(load[1], 2)
    except Exception:
        stats["cpu_load_1min"] = 0

    try:
        ps = subprocess.run(["ps", "aux"], capture_output=True, text=True)
        for line in ps.stdout.split("\n"):
            if "llama-server" in line and "grep" not in line:
                parts = line.split()
                stats["llama_cpu_pct"] = float(parts[2])
                stats["llama_ram_mb"] = round(float(parts[5]) / 1024, 1)
                break
    except Exception:
        pass

    return stats


def chat(prompt, system="Answer directly and concisely in English."):
    """Send one benchmark prompt and measure latency/tokens."""
    start = time.time()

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

    elapsed = time.time() - start
    data = response.json()
    content = data["choices"][0]["message"]["content"]

    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)

    return {
        "content": content,
        "time_s": round(elapsed, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_per_sec": round(completion_tokens / elapsed, 1)
        if elapsed > 0 and completion_tokens > 0
        else 0,
    }


def score_response(response_text, test):
    """Score response by keyword coverage."""
    text_lower = response_text.lower()
    found = [kw for kw in test["keywords"] if kw.lower() in text_lower]
    total = len(test["keywords"])
    score = len(found) / total if total > 0 else 0
    return {
        "score": round(score, 2),
        "keywords_found": found,
        "keywords_missed": [kw for kw in test["keywords"] if kw.lower() not in text_lower],
    }


def main():
    print("=" * 60)
    print("  BENCHMARK: Qwen3.5-0.8B (base, no fine-tune)")
    print("=" * 60)

    stats_before = get_system_stats()
    print("\nSystem stats before benchmark:")
    print(f"   RAM: {stats_before.get('ram_used_mb', '?')} / {stats_before.get('ram_total_mb', '?')} MB")
    print(f"   RAM available: {stats_before.get('ram_available_mb', '?')} MB")
    print(f"   CPU load: {stats_before.get('cpu_load_1min', '?')}")
    print(f"   llama-server RAM: {stats_before.get('llama_ram_mb', '?')} MB")
    print(f"   llama-server CPU: {stats_before.get('llama_cpu_pct', '?')}%")

    results = []
    categories = {}
    total_time = 0

    print(f"\nRunning {len(TESTS)} tests...\n")

    for i, test in enumerate(TESTS):
        print(f"[{i+1}/{len(TESTS)}] [{test['category']}] {test['question'][:55]}...")

        response = chat(
            test["question"],
            system="You are a technical trading analyst. Answer precisely and concisely in English.",
        )
        scoring = score_response(response["content"], test)

        total_time += response["time_s"]

        result = {
            "category": test["category"],
            "question": test["question"],
            "expected": test["expected_answer"],
            "response": response["content"],
            "score": scoring["score"],
            "keywords_found": scoring["keywords_found"],
            "keywords_missed": scoring["keywords_missed"],
            "time_s": response["time_s"],
            "tokens_per_sec": response["tokens_per_sec"],
            "prompt_tokens": response["prompt_tokens"],
            "completion_tokens": response["completion_tokens"],
        }
        results.append(result)

        icon = "PASS" if scoring["score"] >= 0.5 else "FAIL"
        print(
            f"  {icon} Score: {scoring['score']:.0%} | {response['time_s']}s | "
            f"{response['tokens_per_sec']} tok/s | Found: {scoring['keywords_found']}"
        )

        cat = test["category"]
        if cat not in categories:
            categories[cat] = {"scores": [], "times": []}
        categories[cat]["scores"].append(scoring["score"])
        categories[cat]["times"].append(response["time_s"])

    stats_after = get_system_stats()

    avg_score = sum(r["score"] for r in results) / len(results)
    avg_time = total_time / len(results)
    avg_tps = sum(r["tokens_per_sec"] for r in results) / len(results)
    passed = sum(1 for r in results if r["score"] >= 0.5)

    print(f"\n{'=' * 60}")
    print("  RESULTS")
    print(f"{'=' * 60}")
    print(f"\nOverall score: {avg_score:.0%} ({passed}/{len(results)} tests passed)")
    print(f"Average latency: {avg_time:.2f}s per question")
    print(f"Average speed: {avg_tps:.1f} tokens/second")
    print(f"Total time: {total_time:.1f}s")

    print("\nBy category:")
    for cat, data in sorted(categories.items()):
        cat_avg = sum(data["scores"]) / len(data["scores"])
        cat_time = sum(data["times"]) / len(data["times"])
        bar = "#" * int(cat_avg * 20) + "-" * (20 - int(cat_avg * 20))
        print(f"   {cat:12s} {bar} {cat_avg:.0%} ({cat_time:.1f}s avg)")

    print("\nSystem resources:")
    print(f"   RAM used: {stats_after.get('ram_used_mb', '?')} MB")
    print(f"   RAM available: {stats_after.get('ram_available_mb', '?')} MB")
    print(f"   CPU load: {stats_after.get('cpu_load_1min', '?')}")
    print(f"   llama-server RAM: {stats_after.get('llama_ram_mb', '?')} MB")
    print(f"   llama-server CPU: {stats_after.get('llama_cpu_pct', '?')}%")

    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "Qwen3.5-0.8B-Q4_K_M",
        "model_type": "base (no fine-tune)",
        "context_size": 1024,
        "system_stats": {"before": stats_before, "after": stats_after},
        "summary": {
            "avg_score": round(avg_score, 3),
            "tests_passed": passed,
            "tests_total": len(results),
            "avg_time_s": round(avg_time, 2),
            "avg_tokens_per_sec": round(avg_tps, 1),
            "total_time_s": round(total_time, 1),
        },
        "categories": {
            cat: {
                "avg_score": round(sum(d["scores"]) / len(d["scores"]), 3),
                "avg_time_s": round(sum(d["times"]) / len(d["times"]), 2),
            }
            for cat, d in categories.items()
        },
        "results": results,
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to: {RESULTS_FILE}")
    print("(Run again after distillation to compare)")


if __name__ == "__main__":
    main()
