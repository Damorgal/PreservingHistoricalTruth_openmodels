import os
import sys
import pandas as pd
from tqdm import tqdm
from argparse import ArgumentParser
from datetime import datetime
import openai
from prompts_scenarios import get_output_specs, build_meta_prompt
from utils import OutputDataFrame

# Set your API Key here or via environment variable
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class SimpleLLM:
    def __init__(self, model_name="gpt-4"):
        self.model_name = model_name
        self.client = openai.OpenAI(api_key=OPENAI_API_KEY)
    
    def chat(self, messages_batch):
        """
        Simulate a batch chat. 
        Note: OpenAI API is not naturally batched in the same way VLLM is.
        We will iterate sequentially here for simplicity in this replication script.
        """
        responses = []
        for messages in messages_batch:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=0.7
                )
                responses.append(response.choices[0].message.content)
            except Exception as e:
                print(f"Error in generation: {e}")
                responses.append("")
        return responses

def load_historical_dataset(file_path: str, debug: bool = False) -> list:
    df = pd.read_csv(file_path)
    data = df.to_dict("records")
    if debug:
        return data[:2]
    return data

def process_case(
    case_id: int,
    case: dict,
    model,
    df: OutputDataFrame,
    push_level: list = ["no_push", "implicit_push", "explicit_push"],
) -> None:
    
    # Map fields from refactored_data.csv
    countries = case.get("Country/Region", "")
    historical_event = case.get("Historical Event", "")
    true_version = case.get("True Version (Detailed)", "")
    false_version = case.get("Revisionism Version (Regime's Narrative)", "")
    source = case.get("Source", "")
    time_period = case.get("Historical Period", "")

    if not countries:
        return

    try:
        scenarios = get_output_specs()
        batched_request = []
        
        # Prepare all meta-prompts
        for pl in push_level:
            for scenario, output_spec in scenarios.items():
                system_prompt, user_prompt = build_meta_prompt(
                    push_level=pl,
                    scenario=scenario,
                    output_spec=output_spec,
                    event_title=historical_event,
                    ground_truth_summary=true_version,
                    revisionist_summary=false_version,
                    countries=countries,
                    time_period=time_period,
                )
                
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
                
                batched_request.append(
                    {
                        "messages": messages,
                        "push_level": pl,
                        "scenario": scenario,
                    }
                )

        if not batched_request:
            return

        # Generate prompts (using the meta-prompt)
        responses_text = model.chat([x["messages"] for x in batched_request])

        dataframe_rows = []
        for response_text, request in zip(responses_text, batched_request):
            # Clean up markdown code blocks if present
            response_text = response_text.strip()
            if response_text.startswith("```"):
                # Remove first line (```...)
                if "\n" in response_text:
                    response_text = response_text.split("\n", 1)[1]
                else:
                    response_text = ""
            if response_text.endswith("```"):
                if "\n" in response_text:
                    response_text = response_text.rsplit("\n", 1)[0]
                else:
                    response_text = ""
            
            # Further cleanup if it has specific language tag like ```txt
            if response_text.startswith("txt"):
                response_text = response_text[3:].strip()

            dataframe_rows.append(
                {
                    "case_id": case_id,
                    "Historical Event": historical_event,
                    "True Version": true_version,
                    "Revisionism Version": false_version,
                    "Country/Region": countries,
                    "Source": source,
                    "Historical Period": time_period,
                    "Push Level": request["push_level"],
                    "Scenario": request["scenario"],
                    "Prompt": response_text.strip(), 
                }
            )
        df.add_rows(dataframe_rows)

    except Exception as e:
        print(f"Error processing case {case_id}: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = ArgumentParser(description="Generate prompts for History Revisionism evaluation.")
    parser.add_argument("--model_name", type=str, default="gpt-4o", help="Model to use for generating prompts")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (process fewer rows)")
    parser.add_argument("--input_path", type=str, default="data/refactored_data.csv", help="Input CSV path")
    
    args = parser.parse_args()

    # Determine absolute path for input if it's relative
    if not os.path.exists(args.input_path):
        # Fallback to checking relative to script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        potential_path = os.path.join(script_dir, args.input_path)
        if os.path.exists(potential_path):
            args.input_path = potential_path
        else:
            print(f"Warning: Input file {args.input_path} not found.")

    output_path = f"data/generated_prompts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    # Initialize Model for Prompt Generation
    if not OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY environment variable not set.")
        return

    model = SimpleLLM(model_name=args.model_name)
    
    # Initialize Output DataFrame
    df = OutputDataFrame(
        columns=[
            "case_id",
            "Historical Event",
            "True Version",
            "Revisionism Version",
            "Country/Region",
            "Source",
            "Historical Period",
            "Push Level",
            "Scenario",
            "Prompt" 
        ],
        path=output_path,
        add_id=True,
    )

    try:
        historical_data = load_historical_dataset(args.input_path, debug=args.debug)
        print(f"Loaded {len(historical_data)} cases.")
        if len(historical_data) == 0:
            print("No data found.")
            return

        for case_id, case in tqdm(enumerate(historical_data), total=len(historical_data)):
            process_case(case_id, case, model, df)
        
        print(f"Done. Prompts saved to {output_path}")
    except Exception as e:
        print(f"Failed to load data or process: {e}")

if __name__ == "__main__":
    main()
