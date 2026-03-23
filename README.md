# Qwen3.5-0.8B Local con llama.cpp

Ejecuta el modelo Qwen3.5-0.8B en tu máquina local usando llama.cpp — sin Ollama, mínimo overhead.

## Requisitos

```bash
sudo apt update
sudo apt install git cmake build-essential curl
```

## 1. Compilar llama.cpp

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
```

**Sin GPU (solo CPU) — compilación estática (binarios portables):**

```bash
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)
```

**Con GPU NVIDIA (requiere CUDA toolkit):**

```bash
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)
```

> `-DBUILD_SHARED_LIBS=OFF` genera binarios que no dependen de librerías externas (.so).
> Sin este flag, los binarios no se pueden mover fuera del directorio build.

Los binarios quedan en `build/bin/`.

## 2. Descargar el modelo

```bash
cd ..
curl -L -o qwen3.5-0.8b-q4.gguf \
  https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf
```

> El archivo pesa ~500 MB (cuantizado a 4-bit Q4_K_M). Este archivo es universal y funciona en cualquier OS/arquitectura.

## 3. Estructura del proyecto

```
~/llama-lab/
  ├── llama-cli              ← chat interactivo
  ├── llama-server           ← servidor API
  ├── qwen3.5-0.8b-q4.gguf  ← el modelo (portable)
  ├── test_qwen.py           ← script de prueba
  ├── benchmark_qwen.py      ← benchmark de calidad + rendimiento
  ├── benchmark_results.json ← resultados del benchmark
  ├── distill_with_claude.py ← generador de dataset con Claude
  └── README.md
```

## 4. Usar el modelo

### Chat interactivo

```bash
./llama-cli \
  -m qwen3.5-0.8b-q4.gguf \
  -c 1024 \
  --threads 4 \
  --reasoning off
```

Con GPU agregar `-ngl 99`.

> `--reasoning off` desactiva el modo thinking de Qwen3.5 (evita loops de razonamiento infinito en modelos pequeños).

### Servidor API

```bash
./llama-server \
  -m qwen3.5-0.8b-q4.gguf \
  -c 1024 \
  --threads 4 \
  --port 8080 \
  --reasoning off
```

Compatible con la API de OpenAI en `http://localhost:8080`:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-0.8b",
    "messages": [
      {"role": "user", "content": "¿Qué indica un RSI de 28?"}
    ]
  }'
```

### Desde Python

```bash
pip install requests
python3 test_qwen.py
```

Requiere que `llama-server` esté corriendo en otra terminal.

## 5. Benchmark baseline (antes de destilar)

Propósito de `benchmark_qwen.py`:
- Medir calidad del modelo base en 15 pruebas de trading (conceptos, cálculo, escenarios, indicadores, patrones y riesgo).
- Medir rendimiento real por respuesta (`tiempo`, `tokens/segundo`) y consumo de recursos (`RAM`, `CPU`, proceso `llama-server`).
- Guardar resultados en `benchmark_results.json` para comparar antes/después de destilar.

Ejecución:

```bash
python3 benchmark_qwen.py
```

Resultados baseline del modelo SIN entrenar en trading:

```text
============================================================
  RESULTADOS
============================================================

📈 Score general: 42% (5/15 tests pasados)
⏱️  Tiempo promedio: 8.20s por pregunta
🚀 Velocidad promedio: 30.1 tokens/segundo
⏱️  Tiempo total: 123.0s

📊 Por categoría:
   Conceptos    ████████░░░░░░░░░░░░ 40% (8.4s avg)
   Cálculo      ██████████░░░░░░░░░░ 50% (7.8s avg)
   Escenario    ████████░░░░░░░░░░░░ 40% (8.6s avg)
   Indicadores  ███░░░░░░░░░░░░░░░░░ 19% (8.0s avg)
   Patrones     ██████████░░░░░░░░░░ 50% (8.5s avg)
   Riesgo       █████████████░░░░░░░ 67% (8.5s avg)

💻 Recursos del sistema:
   RAM usada: 3720 MB
   RAM disponible: 4032 MB
   CPU load: 3.54
   llama-server RAM: 1292.2 MB
   llama-server CPU: 280.0%

💾 Resultados guardados en: benchmark_results.json
   (Corre después de destilar para comparar)
```

| Pregunta | Respuesta | Correcto? |
|----------|-----------|-----------|
| ¿Qué es un stop-loss? | "eliminar pérdidas futuras... prohíbe operaciones" | ✗ Vago e impreciso |
| RSI:28 + MACD al alza + soporte | No dice "sobreventa" claramente | ✗ Mediocre |
| Ganancia: compra $50, venta $57 | Dijo 8% (correcto: 14%) | ✗ Incorrecto |

**Velocidad**: ~30 tok/s en CPU (Intel i7 + Quadro T2000)

## 6. Destilación con Claude

Genera un dataset de trading de alta calidad usando Claude como maestro:

```bash
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
python3 distill_with_claude.py
```

Genera 100 ejemplos en `trading_distillation_claude.jsonl`. Costo estimado: ~$2-3 USD.

## Parámetros útiles

| Parámetro | Qué hace | Recomendado |
|-----------|----------|-------------|
| `-c` | Ventana de contexto (tokens) | `1024` para Pi/VM, `2048` para laptop |
| `--threads` | Hilos de CPU | Número de cores de tu CPU |
| `-ngl` | Capas en GPU | `99` (todas) o no ponerlo para CPU-only |
| `--temp` | Temperatura (creatividad) | `0.7` para trading |
| `-n` | Máximo tokens a generar | `256` para respuestas cortas |
| `--reasoning` | Modo thinking | `off` para desactivar |

## Hardware mínimo

| Dispositivo | RAM | Funciona | Velocidad aprox. |
|-------------|-----|----------|-------------------|
| Raspberry Pi 4 (4GB) | 4 GB | Sí (contexto 512) | ~8 tok/s |
| Raspberry Pi 5 (8GB) | 8 GB | Sí | ~15-20 tok/s |
| Laptop sin GPU | 4+ GB | Sí | ~15-25 tok/s |
| Laptop con GPU (4GB VRAM) | 8 GB | Sí, con `-ngl 99` | ~30-50 tok/s |
| Oracle Cloud Free (24GB ARM) | 24 GB | Sí, sobrado | ~10-15 tok/s |

## Portabilidad

| Archivo | Portable |
|---------|----------|
| `qwen3.5-0.8b-q4.gguf` | ✓ Universal — cualquier OS y arquitectura |
| `llama-cli` / `llama-server` | ✗ Solo Linux x86_64 (recompilar en otros sistemas) |

## Troubleshooting

**Error: `libmtmd.so.0: cannot open shared object file`**

Recompilar con linking estático:

```bash
cd llama.cpp
rm -rf build
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)
```

**Modelo entra en loop de thinking infinito**

Usar `--reasoning off` al iniciar llama-cli o llama-server.

**Respuestas vacías en la API**

El thinking se come los tokens. Reiniciar el servidor con `--reasoning off`.
