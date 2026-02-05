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

## Data

The file `data/refactored_data.csv` contains the ground truth (`True Version`) and revisionist narratives (`Revisionism Version`) for various historical events.
