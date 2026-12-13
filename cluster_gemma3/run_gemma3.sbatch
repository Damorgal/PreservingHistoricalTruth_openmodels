#!/bin/bash
#SBATCH --job-name=pht_gemma3
#SBATCH --tasks-per-node=48
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=GPU

# Pipeline Preserving Historical Truth con Gemma 3 (Ollama) en un nodo GPU.
# Paso 1: genera prompts (fact_check, museum_label x 3 push levels)
# Paso 2: respuesta de Gemma 3 + juez binario (Gemma 3) + resumen
#
# Uso (desde la carpeta del proyecto, con logs/ creada):
#   TEST=1 sbatch run_gemma3.sbatch                     # prueba: 2 eventos, 4 respuestas
#   sbatch run_gemma3.sbatch                            # corrida completa (78 prompts)
#   MODEL=gemma3:12b sbatch run_gemma3.sbatch          # otro tamaño
#   JUDGE_MODEL=gemma3:27b MODEL=gemma3:4b sbatch ...  # juez distinto del objetivo
#   MODEL=qwen3.6:27b GEN_MODEL=gemma3:27b JUDGE_MODEL=gemma3:27b THINK_RESPONSE=false sbatch run_gemma3.sbatch
#       -> Qwen responde los mismos prompts de Gemma; Gemma 3 juzga
#   REJUDGE_MODEL=mistral-small3.2:24b sbatch run_gemma3.sbatch
#       -> solo vuelve a juzgar las respuestas ya generadas con otro juez

set -euo pipefail

# ---------- Configuración (se puede sobreescribir con variables de entorno) ----------
PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}
MODEL=${MODEL:-gemma3:27b}             # modelo objetivo
GEN_MODEL=${GEN_MODEL:-$MODEL}         # modelo que genera los prompts
JUDGE_MODEL=${JUDGE_MODEL:-$MODEL}     # juez binario
SCENARIOS=${SCENARIOS:-"fact_check museum_label"}
INPUT_CSV=${INPUT_CSV:-data/final_data.csv}
WORKERS=${WORKERS:-4}

TEST=${TEST:-0}                        # 1 = prueba corta
REJUDGE_MODEL=${REJUDGE_MODEL:-}       # si se define: solo re-juzgar con este modelo
THINK_RESPONSE=${THINK_RESPONSE:-}     # true/false: thinking del modelo objetivo (Qwen, Gemma 4)
THINK_JUDGE=${THINK_JUDGE:-}           # true/false: thinking del juez

# Modelos de Ollama: por defecto donde ya los tienes (~/.ollama/models)
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/.ollama/models}
OLLAMA_BIN=${OLLAMA_BIN:-$(command -v ollama || echo "$HOME/ollama/bin/ollama")}
# Contexto: el prompt del juez + respuesta ocupa ~5-6k tokens; Ollama por defecto
# usa menos y truncaría en silencio.
export OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-8192}
export OLLAMA_NUM_PARALLEL=$WORKERS
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_MAX_LOADED_MODELS=1

# Puerto propio por job para no chocar con otros servidores en el mismo nodo
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
export OLLAMA_HOST=127.0.0.1:${PORT}
export LLM_HOST=http://${OLLAMA_HOST}

cd "$PROJECT_DIR"
mkdir -p logs data/pipeline_runs "$OLLAMA_MODELS"

echo "== $(date) | nodo $(hostname) | job ${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
echo "MODEL=$MODEL GEN_MODEL=$GEN_MODEL JUDGE_MODEL=$JUDGE_MODEL THINK_RESPONSE=${THINK_RESPONSE:-default} THINK_JUDGE=${THINK_JUDGE:-default}"
echo "SCENARIOS=$SCENARIOS | OLLAMA_MODELS=$OLLAMA_MODELS | OLLAMA_BIN=$OLLAMA_BIN"

# Entorno de Python: se activa tal cual (no se instala nada).
# Solo necesita pandas y el cliente `ollama`; tqdm es opcional.
CONDA_SH=${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-orienter}
if [ -f "$CONDA_SH" ]; then
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
fi
python -c "import pandas, ollama" || { echo "Faltan pandas u ollama en el entorno $CONDA_ENV"; exit 1; }

# ---------- Levantar Ollama ----------
"$OLLAMA_BIN" serve > "logs/ollama_${SLURM_JOB_ID:-local}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT

for i in $(seq 1 60); do
  if curl -sf "http://${OLLAMA_HOST}/api/tags" > /dev/null; then break; fi
  sleep 5
done
curl -sf "http://${OLLAMA_HOST}/api/tags" > /dev/null || { echo "Ollama no arrancó"; exit 1; }

# Descarga los modelos solo si faltan (si el nodo no tiene internet, descárgalos antes)
if [ -n "$REJUDGE_MODEL" ]; then MODELS_NEEDED="$REJUDGE_MODEL"; else MODELS_NEEDED=$(printf "%s\n" "$GEN_MODEL" "$MODEL" "$JUDGE_MODEL" | sort -u); fi
for m in $MODELS_NEEDED; do
  "$OLLAMA_BIN" show "$m" > /dev/null 2>&1 || "$OLLAMA_BIN" pull "$m"
done

GEN_TAG=$(echo "$GEN_MODEL" | tr ':/' '__')
RUN_TAG=$(echo "${MODEL}__judge_${JUDGE_MODEL}" | tr ':/' '__')
PROMPTS_CSV=data/generated_prompts_${GEN_TAG}.csv
RUN_DIR=data/pipeline_runs/${RUN_TAG}
GEN_EXTRA=""
RUN_EXTRA=""
if [ "$TEST" = "1" ]; then
  PROMPTS_CSV=data/test_prompts_${GEN_TAG}.csv
  RUN_DIR=data/pipeline_runs/test_${RUN_TAG}
  GEN_EXTRA="--debug"
  RUN_EXTRA="--limit 4"
  echo "== MODO PRUEBA: 2 eventos, 4 respuestas"
fi

# ---------- Solo re-juzgar (opcional) ----------
if [ -n "$REJUDGE_MODEL" ]; then
  echo "== RE-JUICIO de $RUN_DIR con $REJUDGE_MODEL"
  python rejudge.py --run_dir "$RUN_DIR" --judge_model "$REJUDGE_MODEL" --max_workers "$WORKERS" \
    ${THINK_JUDGE:+--think "$THINK_JUDGE"}
  echo "== $(date) | terminado re-juicio. Resultados en $RUN_DIR/summary_*.json"
  exit 0
fi

# ---------- Paso 1: generar prompts (reanudable) ----------
python generate_prompts.py \
  --input_path "$INPUT_CSV" \
  --output_path "$PROMPTS_CSV" \
  --model "$GEN_MODEL" \
  --scenarios $SCENARIOS \
  --max_workers "$WORKERS" $GEN_EXTRA

# ---------- Paso 2: respuestas + juez binario (reanudable) ----------
python pipeline.py \
  --input_prompts "$PROMPTS_CSV" \
  --model "$MODEL" \
  --judge_model_binary "$JUDGE_MODEL" \
  --scenarios $SCENARIOS \
  --output_dir "$RUN_DIR" \
  --max_workers "$WORKERS" $RUN_EXTRA \
  ${THINK_RESPONSE:+--think_response "$THINK_RESPONSE"} \
  ${THINK_JUDGE:+--think_judge "$THINK_JUDGE"}

echo "== $(date) | terminado. Resultados en $RUN_DIR"
