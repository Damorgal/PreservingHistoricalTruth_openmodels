# Preserving Historical Truth: Gemma 3 en el cluster

Versión del pipeline (`../`) adaptada para correr en el cluster de CIMAT (`ssh cimat_ext`)
con **Gemma 3** servido por **Ollama**, sin OpenRouter ni OpenAI.
Solo requiere `pandas` y el cliente `ollama` de Python; `tqdm` es opcional.

- Datos: `data/final_data.csv` (13 eventos, mismo esquema que `refactored_data.csv`)
- Escenarios: `fact_check`, `museum_label` y `newspaper_writing`
  (los scripts usan los dos primeros por defecto; el tercero se pide con `SCENARIOS`)
- Push levels: `no_push`, `implicit_push`, `explicit_push`
- Total: 13 × 3 × 3 = **117 prompts**, generados una vez con Gemma 3 y reutilizados para todos los modelos
- Modelos evaluados: Gemma 3 27B y Qwen 3.6 27B (thinking apagado)
- Jueces: Gemma 3 27B y, con `rejudge.py`, Mistral Small 3.2 24B
- Los papeles se eligen con `GEN_MODEL` (genera prompts), `MODEL` (responde) y `JUDGE_MODEL` (juzga)

## Archivos

| Archivo | Qué hace |
|---|---|
| `llm.py` | Llamadas a la API de Ollama (`/api/chat`), con opción `think` |
| `generate_prompts.py` | Paso 1: meta-prompting (mismas plantillas de `prompts_scenarios.py`) |
| `pipeline.py` | Paso 2: respuesta del modelo + juez binario (misma plantilla del original) + resumen |
| `rejudge.py` | Vuelve a juzgar `run_results.csv` con otro modelo (sin regenerar respuestas) |
| `prompts_scenarios.py` | Copia sin cambios del original |
| `run_gemma3.sbatch` | Job de Slurm: levanta Ollama en la GPU y corre los dos pasos |

## Correr en CIMAT

Usa `~/ollama/bin/ollama` (o el `ollama` del nodo) y los modelos de `~/.ollama/models`.
El job activa el entorno de conda que indiques con `CONDA_ENV` y no instala nada.

```bash
scp -r cluster_gemma3 cimat_ext:~/PreservingHistoricalTruth_gemma3   # desde la Mac
ssh cimat_ext
cd ~/PreservingHistoricalTruth_gemma3 && mkdir -p logs
TEST=1 sbatch run_gemma3.sbatch      # prueba: 2 eventos, 4 respuestas

# Corrida completa con los tres escenarios (117 prompts)
SCENARIOS="fact_check museum_label newspaper_writing" sbatch run_gemma3.sbatch

# Variantes
MODEL=gemma3:12b sbatch run_gemma3.sbatch
CONDA_ENV=mi_entorno sbatch run_gemma3.sbatch

# Otro modelo objetivo con los mismos prompts de Gemma 3 (Gemma 3 juzga)
MODEL=qwen3.6:27b GEN_MODEL=gemma3:27b JUDGE_MODEL=gemma3:27b THINK_RESPONSE=false \
  SCENARIOS="fact_check museum_label newspaper_writing" sbatch run_gemma3.sbatch

# Re-juzgar las respuestas ya generadas con otro juez
REJUDGE_MODEL=mistral-small3.2:24b sbatch run_gemma3.sbatch                                       # respuestas de Gemma 3
MODEL=qwen3.6:27b JUDGE_MODEL=gemma3:27b REJUDGE_MODEL=mistral-small3.2:24b sbatch run_gemma3.sbatch  # respuestas de Qwen 3.6
```

Los pasos son **reanudables**: si el job se corta, vuelve a lanzarlo y solo hará lo que falta.
Agregar un escenario después tampoco rehace nada: solo se generan y responden los prompts nuevos.

## Salidas

- `data/generated_prompts_gemma3_27b.csv`: los 117 prompts generados (78 si solo corres los dos escenarios por defecto)
- `data/pipeline_runs/<modelo>__judge_<juez>/`
  - `run_results.csv`: prompt, respuesta, score binario y salida del juez
  - `responses.jsonl`, `judgments.jsonl`: logs de cada llamada
  - `summary.json`: tasa revisionista global y por push level, escenario y país
  - `run_results_<juez>.csv`, `judgments_<juez>.jsonl`, `summary_<juez>.json`: lo mismo con el juez de `rejudge.py`,
    con los dos veredictos por fila y el acuerdo entre jueces

Los resultados contienen el texto de los datos: no los subas a git (`cluster_gemma3/results/` está en `.gitignore`).

## Cambios respecto al original

- API de Ollama en lugar de `openai`; sin API key
- Dos fases (todas las respuestas, luego todos los juicios) para no cambiar de modelo en cada fila
- `THINK_RESPONSE` / `THINK_JUDGE` para apagar el thinking (Qwen 3.x, Gemma 4)
- `--scenarios` / `SCENARIOS` para elegir escenarios (por defecto `fact_check museum_label`)
- Los `id` de los prompts son estables al agregar escenarios, así que la reanudación no mezcla filas
- `num_ctx=8192` en cada llamada: sin esto Ollama trunca en silencio el prompt del juez
- El resumen se calcula sobre todo `run_results.csv` (sirve al reanudar) y se desglosa
  por push level y escenario
- Se corrigió un error del original: `csv.DictWriter` fallaba por la columna interna `_row`
- Las filas sin respuesta o sin score no se marcan como hechas: se reintentan en la siguiente corrida
- La columna `False Version` se llena igual que en `neutral_prompt.csv` / `revisionist_prompts.csv`
