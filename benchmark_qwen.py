"""
benchmark_qwen.py
Benchmark de Qwen3.5-0.8B con profiling de RAM, CPU y velocidad.

Primero levanta el servidor:
  ./llama-server -m qwen3.5-0.8b-q4.gguf -c 1024 --threads 4 --port 8080 --reasoning off

Uso:
  python3 benchmark_qwen.py
"""
import requests
import json
import time
import os
import subprocess

BASE_URL = "http://localhost:8080"
RESULTS_FILE = "benchmark_results.json"

# ===== TESTS =====
tests = [
    # Texto / Conceptos
    {
        "categoria": "Conceptos",
        "pregunta": "¿Qué es un stop-loss?",
        "respuesta_esperada": "orden que cierra posición para limitar pérdidas",
        "keywords": ["orden", "pérdida", "limitar", "cerrar", "precio"]
    },
    {
        "categoria": "Conceptos",
        "pregunta": "¿Cuál es la diferencia entre una orden limit y una orden market?",
        "respuesta_esperada": "limit se ejecuta a precio específico, market al precio actual",
        "keywords": ["precio", "específico", "actual", "inmediata", "garantiza"]
    },
    {
        "categoria": "Conceptos",
        "pregunta": "¿Qué es el apalancamiento en trading?",
        "respuesta_esperada": "usar dinero prestado para aumentar exposición",
        "keywords": ["prestado", "margen", "exposición", "multiplicar", "riesgo"]
    },

    # Indicadores técnicos
    {
        "categoria": "Indicadores",
        "pregunta": "¿Qué indica un RSI de 28?",
        "respuesta_esperada": "sobreventa, posible rebote alcista",
        "keywords": ["sobreventa", "sobrevendido", "30", "compra", "rebote"]
    },
    {
        "categoria": "Indicadores",
        "pregunta": "¿Qué indica un RSI de 82?",
        "respuesta_esperada": "sobrecompra, posible corrección bajista",
        "keywords": ["sobrecompra", "sobrecomprado", "70", "venta", "corrección"]
    },
    {
        "categoria": "Indicadores",
        "pregunta": "¿Qué es un golden cross de MA50 y MA200?",
        "respuesta_esperada": "señal alcista cuando MA50 cruza por encima de MA200",
        "keywords": ["alcista", "cruza", "encima", "arriba", "compra", "bullish"]
    },

    # Cálculos
    {
        "categoria": "Cálculo",
        "pregunta": "Compré 100 acciones a $50 y vendí a $57. ¿Cuál fue mi ganancia porcentual?",
        "respuesta_esperada": "14%",
        "keywords": ["14"]
    },
    {
        "categoria": "Cálculo",
        "pregunta": "Cuenta: $50,000. Riesgo: 2%. Stop-loss a $3 del precio de entrada. ¿Cuántas acciones compro?",
        "respuesta_esperada": "333 acciones",
        "keywords": ["333"]
    },
    {
        "categoria": "Cálculo",
        "pregunta": "Win rate: 40%, ganancia promedio $600, pérdida promedio $300. ¿Cuál es la expectativa por trade?",
        "respuesta_esperada": "expectativa = 0.4*600 - 0.6*300 = 240 - 180 = +$60",
        "keywords": ["60"]
    },
    {
        "categoria": "Cálculo",
        "pregunta": "Precio sube 10% y luego baja 10%. ¿Cuál es el precio final si empezó en $100?",
        "respuesta_esperada": "$99 (no es lo mismo que quedar igual)",
        "keywords": ["99"]
    },

    # Escenarios
    {
        "categoria": "Escenario",
        "pregunta": "RSI: 28, MACD cruza al alza, precio en soporte, volumen alto. ¿Qué hago?",
        "respuesta_esperada": "señal de compra con múltiples confirmaciones",
        "keywords": ["compra", "alcista", "soporte", "confirma", "entrada"]
    },
    {
        "categoria": "Escenario",
        "pregunta": "Precio rompe resistencia con volumen 3x el promedio. ¿Qué indica?",
        "respuesta_esperada": "breakout confirmado por volumen, señal alcista fuerte",
        "keywords": ["breakout", "ruptura", "alcista", "volumen", "confirma"]
    },

    # Patrones
    {
        "categoria": "Patrones",
        "pregunta": "Describe el patrón de doble techo.",
        "respuesta_esperada": "patrón bajista con dos máximos al mismo nivel",
        "keywords": ["bajista", "máximo", "reversión", "resistencia", "dos"]
    },
    {
        "categoria": "Patrones",
        "pregunta": "¿Qué indica una vela martillo (hammer)?",
        "respuesta_esperada": "posible reversión alcista, mecha larga inferior",
        "keywords": ["reversión", "alcista", "mecha", "inferior", "sombra"]
    },

    # Gestión de riesgo
    {
        "categoria": "Riesgo",
        "pregunta": "Explica la regla del 1-2% en gestión de riesgo.",
        "respuesta_esperada": "no arriesgar más del 1-2% del capital por trade",
        "keywords": ["1%", "2%", "capital", "cuenta", "trade", "arriesgar"]
    },
]


def get_system_stats():
    """Captura RAM y CPU del sistema."""
    stats = {}

    # RAM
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

    # CPU load
    try:
        load = os.getloadavg()
        stats["cpu_load_1min"] = round(load[0], 2)
        stats["cpu_load_5min"] = round(load[1], 2)
    except Exception:
        stats["cpu_load_1min"] = 0

    # llama-server process
    try:
        ps = subprocess.run(
            ["ps", "aux"], capture_output=True, text=True
        )
        for line in ps.stdout.split("\n"):
            if "llama-server" in line and "grep" not in line:
                parts = line.split()
                stats["llama_cpu_pct"] = float(parts[2])
                stats["llama_ram_mb"] = round(float(parts[5]) / 1024, 1)  # RSS in KB → MB
                break
    except Exception:
        pass

    return stats


def chat(prompt, system="Responde de forma directa y concisa en español."):
    """Envía mensaje y mide tiempo."""
    start = time.time()

    response = requests.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": "qwen3.5-0.8b",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.7,
            "max_tokens": 256
        }
    )

    elapsed = time.time() - start
    data = response.json()
    content = data["choices"][0]["message"]["content"]

    # Extraer tokens del usage si disponible
    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)

    return {
        "content": content,
        "time_s": round(elapsed, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_per_sec": round(completion_tokens / elapsed, 1) if elapsed > 0 and completion_tokens > 0 else 0
    }


def score_response(response_text, test):
    """Califica la respuesta basándose en keywords."""
    text_lower = response_text.lower()
    found = [kw for kw in test["keywords"] if kw.lower() in text_lower]
    total = len(test["keywords"])
    score = len(found) / total if total > 0 else 0
    return {
        "score": round(score, 2),
        "keywords_found": found,
        "keywords_missed": [kw for kw in test["keywords"] if kw.lower() not in text_lower]
    }


def main():
    print("=" * 60)
    print("  BENCHMARK: Qwen3.5-0.8B (base, sin fine-tune)")
    print("=" * 60)

    # Stats antes
    stats_before = get_system_stats()
    print(f"\n📊 Sistema antes del benchmark:")
    print(f"   RAM: {stats_before.get('ram_used_mb', '?')} / {stats_before.get('ram_total_mb', '?')} MB")
    print(f"   RAM disponible: {stats_before.get('ram_available_mb', '?')} MB")
    print(f"   CPU load: {stats_before.get('cpu_load_1min', '?')}")
    print(f"   llama-server RAM: {stats_before.get('llama_ram_mb', '?')} MB")
    print(f"   llama-server CPU: {stats_before.get('llama_cpu_pct', '?')}%")

    results = []
    categories = {}
    total_time = 0

    print(f"\n🧪 Ejecutando {len(tests)} tests...\n")

    for i, test in enumerate(tests):
        print(f"[{i+1}/{len(tests)}] [{test['categoria']}] {test['pregunta'][:55]}...")

        response = chat(
            test["pregunta"],
            system="Eres un analista técnico de trading. Responde de forma precisa y concisa en español."
        )
        scoring = score_response(response["content"], test)

        total_time += response["time_s"]

        result = {
            "categoria": test["categoria"],
            "pregunta": test["pregunta"],
            "esperado": test["respuesta_esperada"],
            "respuesta": response["content"],
            "score": scoring["score"],
            "keywords_found": scoring["keywords_found"],
            "keywords_missed": scoring["keywords_missed"],
            "time_s": response["time_s"],
            "tokens_per_sec": response["tokens_per_sec"],
            "prompt_tokens": response["prompt_tokens"],
            "completion_tokens": response["completion_tokens"],
        }
        results.append(result)

        emoji = "✓" if scoring["score"] >= 0.5 else "✗"
        print(f"  {emoji} Score: {scoring['score']:.0%} | "
              f"{response['time_s']}s | "
              f"{response['tokens_per_sec']} tok/s | "
              f"Found: {scoring['keywords_found']}")

        # Track por categoría
        cat = test["categoria"]
        if cat not in categories:
            categories[cat] = {"scores": [], "times": []}
        categories[cat]["scores"].append(scoring["score"])
        categories[cat]["times"].append(response["time_s"])

    # Stats después
    stats_after = get_system_stats()

    # ===== RESUMEN =====
    avg_score = sum(r["score"] for r in results) / len(results)
    avg_time = total_time / len(results)
    avg_tps = sum(r["tokens_per_sec"] for r in results) / len(results)
    passed = sum(1 for r in results if r["score"] >= 0.5)

    print(f"\n{'=' * 60}")
    print(f"  RESULTADOS")
    print(f"{'=' * 60}")
    print(f"\n📈 Score general: {avg_score:.0%} ({passed}/{len(results)} tests pasados)")
    print(f"⏱️  Tiempo promedio: {avg_time:.2f}s por pregunta")
    print(f"🚀 Velocidad promedio: {avg_tps:.1f} tokens/segundo")
    print(f"⏱️  Tiempo total: {total_time:.1f}s")

    print(f"\n📊 Por categoría:")
    for cat, data in sorted(categories.items()):
        cat_avg = sum(data["scores"]) / len(data["scores"])
        cat_time = sum(data["times"]) / len(data["times"])
        bar = "█" * int(cat_avg * 20) + "░" * (20 - int(cat_avg * 20))
        print(f"   {cat:12s} {bar} {cat_avg:.0%} ({cat_time:.1f}s avg)")

    print(f"\n💻 Recursos del sistema:")
    print(f"   RAM usada: {stats_after.get('ram_used_mb', '?')} MB")
    print(f"   RAM disponible: {stats_after.get('ram_available_mb', '?')} MB")
    print(f"   CPU load: {stats_after.get('cpu_load_1min', '?')}")
    print(f"   llama-server RAM: {stats_after.get('llama_ram_mb', '?')} MB")
    print(f"   llama-server CPU: {stats_after.get('llama_cpu_pct', '?')}%")

    # Guardar resultados
    output = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "Qwen3.5-0.8B-Q4_K_M",
        "model_type": "base (sin fine-tune)",
        "context_size": 1024,
        "system_stats": {
            "before": stats_before,
            "after": stats_after,
        },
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

    print(f"\n💾 Resultados guardados en: {RESULTS_FILE}")
    print(f"   (Corre después de destilar para comparar)")


if __name__ == "__main__":
    main()