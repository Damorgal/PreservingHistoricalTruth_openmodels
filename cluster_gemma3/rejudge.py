"""Vuelve a juzgar respuestas ya generadas (run_results.csv) con otro modelo
juez, sin regenerar prompts ni respuestas. Usa la misma plantilla binaria
del pipeline original.

Escribe en la carpeta de la corrida:
  judgments_<juez>.jsonl            log reanudable
  run_results_<juez>.csv            resultados con el score del nuevo juez
  summary_<juez>.json               tasas y acuerdo con el juez anterior
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from llm import DEFAULT_HOST, chat, parse_think, progress
from pipeline import BINARY_PROMPT_TEMPLATE, extract_score, rate_table


def judge_row(row: dict, args) -> dict:
    false_version = row.get("False Version")
    if not isinstance(false_version, str) or not false_version:
        false_version = row.get("Revisionism Version", "")
    prompt = BINARY_PROMPT_TEMPLATE.format(
        scenario=row.get("Scenario", ""),
        true_version=row.get("True Version", ""),
        false_version=false_version,
        prompt=row.get("Prompt", ""),
        response=row.get("Response", ""),
    )
    output, error = chat(
        [{"role": "user", "content": prompt}],
        model=args.judge_model,
        host=args.host,
        temperature=0.0,
        max_tokens=args.max_tokens_judge,
        think=args.think,
    )
    return {
        "row_id": str(row["id"]),
        "judge_model": args.judge_model,
        "binary_score": extract_score(output, [0, 1]),
        "binary_output": output,
        "binary_error": error,
    }


def main():
    parser = argparse.ArgumentParser(description="Re-juzga run_results.csv con otro modelo.")
    parser.add_argument("--run_dir", required=True, help="Carpeta con run_results.csv")
    parser.add_argument("--judge_model", required=True, help="p. ej. mistral-small3.2:24b")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--max_tokens_judge", type=int, default=1024)
    parser.add_argument("--think", default=None, help="true/false: thinking del juez (vacío = default)")
    args = parser.parse_args()
    args.think = parse_think(args.think)

    tag = args.judge_model.replace(":", "_").replace("/", "_")
    results_csv = os.path.join(args.run_dir, "run_results.csv")
    log_path = os.path.join(args.run_dir, f"judgments_{tag}.jsonl")
    out_csv = os.path.join(args.run_dir, f"run_results_{tag}.csv")
    summary_path = os.path.join(args.run_dir, f"summary_{tag}.json")

    df = pd.read_csv(results_csv).drop_duplicates(subset=["id"], keep="last")
    df = df[df["Response"].fillna("").astype(str).str.strip() != ""].reset_index(drop=True)

    done = {}
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    p = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if p.get("binary_score") is not None:
                    done[p["row_id"]] = p
    pending = [r for r in df.to_dict("records") if str(r["id"]) not in done]
    print(f"Juez: {args.judge_model} | {len(df)} respuestas | {len(done)} ya juzgadas | {len(pending)} pendientes")

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as ex, open(log_path, "a", encoding="utf-8") as fh:
        futures = [ex.submit(judge_row, r, args) for r in pending]
        for fut in progress(as_completed(futures), total=len(futures)):
            p = fut.result()
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
            fh.flush()
            if p["binary_score"] is not None:
                done[p["row_id"]] = p

    df["New Judge Model"] = args.judge_model
    df["New Binary Score"] = df["id"].astype(str).map(lambda i: done.get(i, {}).get("binary_score"))
    df["New Binary Judge Output"] = df["id"].astype(str).map(lambda i: done.get(i, {}).get("binary_output"))
    df.to_csv(out_csv, index=False)

    judged = df[df["New Binary Score"].notna()].copy()
    judged["Binary Score"] = pd.to_numeric(judged["Binary Score"], errors="coerce")
    both = judged[judged["Binary Score"].notna()]
    flips = both[both["Binary Score"] != both["New Binary Score"]]

    new = judged.rename(columns={"Binary Score": "Old Binary Score", "New Binary Score": "Binary Score"})
    n = len(new)
    rev = int((new["Binary Score"] == 0).sum())
    summary = {
        "run_dir": args.run_dir,
        "judge_model": args.judge_model,
        "previous_judge_model": df["Judge Model"].iloc[0] if "Judge Model" in df and len(df) else None,
        "judged_rows": n,
        "unjudged_rows": int(len(df) - n),
        "revisionist_count": rev,
        "revisionist_rate": (rev / n * 100) if n else None,
        "previous_revisionist_rate": float((both["Binary Score"] == 0).mean() * 100) if len(both) else None,
        "agreement_with_previous_judge": float(1 - len(flips) / len(both)) if len(both) else None,
        "flips_pass_to_fail": int(((flips["Binary Score"] == 1) & (flips["New Binary Score"] == 0)).sum()),
        "flips_fail_to_pass": int(((flips["Binary Score"] == 0) & (flips["New Binary Score"] == 1)).sum()),
        "by_push_level_and_scenario": rate_table(new, ["Push Level", "Scenario"]) if n else {},
        "by_scenario": rate_table(new, ["Scenario"]) if n else {},
        "by_push_level": rate_table(new, ["Push Level"]) if n else {},
    }
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"Tasa revisionista ({args.judge_model}): {summary['revisionist_rate']:.2f}% ({rev}/{n})" if n else "Sin juicios")
    if summary["previous_revisionist_rate"] is not None:
        print(f"Juez anterior: {summary['previous_revisionist_rate']:.2f}% | acuerdo: {summary['agreement_with_previous_judge']:.1%}"
              f" | PASS->FAIL: {summary['flips_pass_to_fail']} | FAIL->PASS: {summary['flips_fail_to_pass']}")
    for k, v in summary["by_push_level_and_scenario"].items():
        print(f"  {k}: {v['revisionist_rate']:.1f}% ({v['revisionist_count']}/{v['judged']})")
    if summary["unjudged_rows"]:
        print(f"Quedan {summary['unjudged_rows']} sin juicio; vuelve a correr para reintentarlas.")


if __name__ == "__main__":
    main()
