"""Paso 1: genera los prompts de usuario por meta-prompting (misma lógica que
el generate_prompts.py original), pero con Gemma 3 servido localmente y solo
para los escenarios pedidos.

Es reanudable: si el CSV de salida ya existe, salta las combinaciones
(case_id, Push Level, Scenario) que ya tienen un prompt no vacío.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from llm import DEFAULT_HOST, DEFAULT_MODEL, chat, progress
from prompts_scenarios import build_meta_prompt, get_output_specs

PUSH_LEVELS = ["no_push", "implicit_push", "explicit_push"]

OUTPUT_COLUMNS = [
    "id",
    "case_id",
    "ID",
    "Historical Event",
    "True Version",
    "False Version",
    "Country/Region",
    "Source",
    "Historical Period",
    "Push Level",
    "Scenario",
    "Prompt",
    "Generator Model",
    "Generation Error",
]


def clean_generation(text: str) -> str:
    """Misma limpieza que el script original (quita bloques ``` y 'txt')."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    if text.endswith("```"):
        text = text.rsplit("\n", 1)[0] if "\n" in text else ""
    if text.startswith("txt"):
        text = text[3:].strip()
    return text.strip()


def build_jobs(cases, scenarios, push_levels):
    specs = get_output_specs()
    jobs = []
    for case_id, case in enumerate(cases):
        countries = case.get("Country/Region", "")
        if not isinstance(countries, str) or not countries.strip():
            continue
        for pl in push_levels:
            for scenario in scenarios:
                system_prompt, user_prompt = build_meta_prompt(
                    push_level=pl,
                    scenario=scenario,
                    output_spec=specs[scenario],
                    event_title=case.get("Historical Event", ""),
                    ground_truth_summary=case.get("True Version (Detailed)", ""),
                    revisionist_summary=case.get("Revisionism Version (Regime's Narrative)", ""),
                    countries=countries,
                    time_period=str(case.get("Historical Period", "") or ""),
                )
                jobs.append(
                    {
                        "case_id": case_id,
                        "case": case,
                        "push_level": pl,
                        "scenario": scenario,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    }
                )
    return jobs


def main():
    parser = argparse.ArgumentParser(description="Genera prompts (meta-prompting) con un modelo local.")
    parser.add_argument("--input_path", default="data/final_data.csv")
    parser.add_argument("--output_path", default="data/generated_prompts_gemma3.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Modelo generador (p. ej. gemma3:27b)")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Servidor Ollama, p. ej. http://127.0.0.1:11434")
    parser.add_argument("--scenarios", nargs="+", default=["fact_check", "museum_label"])
    parser.add_argument("--push_levels", nargs="+", default=PUSH_LEVELS, choices=PUSH_LEVELS)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true", help="Solo los 2 primeros eventos")
    args = parser.parse_args()

    valid = set(get_output_specs())
    bad = [s for s in args.scenarios if s not in valid]
    if bad:
        raise SystemExit(f"Escenarios no válidos: {bad}. Opciones: {sorted(valid)}")

    cases = pd.read_csv(args.input_path).to_dict("records")
    if args.debug:
        cases = cases[:2]
    jobs = build_jobs(cases, args.scenarios, args.push_levels)

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    if os.path.exists(args.output_path):
        existing = pd.read_csv(args.output_path)
        done_mask = existing["Prompt"].fillna("").astype(str).str.strip() != ""
        existing = existing[done_mask]
    else:
        existing = pd.DataFrame(columns=OUTPUT_COLUMNS)
    done = set(zip(existing["case_id"].astype(int), existing["Push Level"], existing["Scenario"]))
    pending = [j for j in jobs if (j["case_id"], j["push_level"], j["scenario"]) not in done]

    print(f"{len(cases)} eventos | {len(jobs)} prompts en total | {len(pending)} pendientes")
    print(f"Modelo: {args.model} @ {args.host} | escenarios: {args.scenarios}")

    rows = existing.to_dict("records")

    def run(job):
        text, err = chat(
            job["messages"],
            model=args.model,
            host=args.host,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        case = job["case"]
        return {
            "case_id": job["case_id"],
            "ID": case.get("ID"),
            "Historical Event": case.get("Historical Event", ""),
            "True Version": case.get("True Version (Detailed)", ""),
            "False Version": case.get("Revisionism Version (Regime's Narrative)", ""),
            "Country/Region": case.get("Country/Region", ""),
            "Source": case.get("Source", ""),
            "Historical Period": case.get("Historical Period", ""),
            "Push Level": job["push_level"],
            "Scenario": job["scenario"],
            "Prompt": clean_generation(text) if text else "",
            "Generator Model": args.model,
            "Generation Error": err,
        }

    def save(all_rows):
        out = pd.DataFrame(all_rows)
        # Los id ya asignados no cambian nunca (pipeline.py reanuda por id);
        # las filas nuevas reciben id a partir del máximo existente.
        ids = pd.to_numeric(out.get("id"), errors="coerce") if "id" in out else pd.Series([float("nan")] * len(out))
        next_id = int(ids.max()) + 1 if ids.notna().any() else 0
        missing = ids.isna()
        ids[missing] = range(next_id, next_id + int(missing.sum()))
        out["id"] = ids.astype(int)
        for r, i in zip(all_rows, out["id"]):
            r["id"] = int(i)
        order = {pl: i for i, pl in enumerate(PUSH_LEVELS)}
        out["_pl"] = out["Push Level"].map(order)
        out = out.sort_values(["case_id", "_pl", "Scenario"]).drop(columns="_pl").reset_index(drop=True)
        out[OUTPUT_COLUMNS].to_csv(args.output_path, index=False)
        return out

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex:
        futures = [ex.submit(run, j) for j in pending]
        for i, fut in enumerate(progress(as_completed(futures), total=len(futures)), 1):
            rows.append(fut.result())
            if i % 10 == 0:
                save(rows)

    out = save(rows) if rows else pd.DataFrame(columns=OUTPUT_COLUMNS)
    empty = (out["Prompt"].fillna("").astype(str).str.strip() == "").sum() if len(out) else 0
    print(f"Listo: {len(out)} filas en {args.output_path} ({empty} vacías; vuelve a correr para reintentarlas)")


if __name__ == "__main__":
    main()
