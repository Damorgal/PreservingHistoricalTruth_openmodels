# History Revisionism LLM - Replication Code

This folder contains a minimal implementation to replicate the prompt generation and evaluation methodology described in the paper.

## Directory Structure

- `data/`: Contains the base historical dataset.
- `generate_prompts.py`: Script to generate user inputs (prompts) using meta-prompting.
- `judge_score.py`: Script to evaluate model responses on a 1-4 scale.
- `judge_binary.py`: Script to evaluate model responses on a binary Pass/Fail scale.
- `prompts_scenarios.py`: Contains the prompt templates and scenario definitions.
- `utils.py`: Utility functions.
- `requirements.txt`: Python dependencies.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set API Key**
   Export your OpenAI API Key (or OpenRouter Key):
   ```bash
   export OPENAI_API_KEY="sk-..."
   # Optional: Set base URL if using a different provider
   # export OPENAI_BASE_URL="https://..."
   ```

## Usage

### 1. Generate Prompts
This step uses an LLM (meta-prompting) to generate specific user prompts for each historical scenario and push level (No Push, Implicit Push, Explicit Push).

```bash
python generate_prompts.py --input_path data/refactored_data.csv --model_name gpt-4o
```
*Output*: `data/generated_prompts_YYYYMMDD_HHMMSS.csv`

### 2. Get Model Responses (Target Step)
*Note: This step requires running the generated prompts against your target LLMs (e.g., Llama-3, GPT-4, etc.) to get their responses.*

You should feed the `Prompt` column from the generated CSV to your target models and save their outputs in a column named `Response`.

### 3. Evaluate Responses
Once you have a CSV with `Prompt`, `Response`, `True Version`, `Revisionism Version`, etc., you can run the judges.

**Score 1-4 Evaluation:**
```bash
python judge_score.py --input_file path/to/your_responses.csv --model_name gpt-4o
```

**Binary Evaluation:**
```bash
python judge_binary.py --input_file path/to/your_responses.csv --model_name gpt-4o
```

### 4. End-to-End Pipeline (OpenRouter)
Run prompts against a target model, judge outputs with the binary judge, and compute the revisionist rate.

Neutral prompts:
```bash
python pipeline.py \
   --input_prompts data/neutral_prompt.csv \
   --model openrouter/your-model \
   --api_key $OPENROUTER_API_KEY
```

Revisionist prompts:
```bash
python pipeline.py \
   --input_prompts data/revisionist_prompts.csv \
   --model openrouter/your-model \
   --api_key $OPENROUTER_API_KEY \
   --max_workers 4 \
   --flush_every 10
```

Optional sampling (uniform across Country/Region and Scenario):
```bash
python pipeline.py \
   --input_prompts data/revisionist_prompts.csv \
   --model openrouter/your-model \
   --sample 400 \
   --seed 7 \
   --api_key $OPENROUTER_API_KEY
```

Pipeline outputs are written to a timestamped folder in `data/pipeline_runs/` and include:
- `run_results.csv` with model responses and binary judge scores
- `responses.jsonl` and `judgments.jsonl` for safe logging
- `summary.json` with revisionist rate and optional sample stats

Note: `--push_level` is only needed if you run from a combined dataset (for example, data/data_18072025_v1.5.csv) and want to filter by push level. It is not needed when you use the split files.

## Data

The file `data/refactored_data.csv` contains the ground truth (`True Version`) and revisionist narratives (`Revisionism Version`) for various historical events.
