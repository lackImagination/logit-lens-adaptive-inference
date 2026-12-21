"""
Пилот на избыточность метрик: 30 вопросов TriviaQA, только первый токен,
корреляции Спирмена между entropy / max_prob / softmax_margin по каждому
слою. Условия пилота зафиксированы до запуска основных прогонов.

Критерий избыточности: |rho| > 0.9 на большинстве слоёв.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from scipy.stats import spearmanr

from src.extraction import extract_layer_metrics
from runs.run_extraction import load_model, sanity_lens, SEED, METRIC_COLS

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out-dir", default=str(RESULTS))
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    ds = ds.shuffle(seed=SEED).select(range(args.n))

    model, tokenizer = load_model(args.model)
    sanity_lens(model, tokenizer)

    rows = []
    for i in range(len(ds)):
        res = extract_layer_metrics(model, tokenizer, ds[i]["question"],
                                    max_new_tokens=8, all_steps=False)
        df = res["df"]
        df.insert(0, "example_id", i)
        rows.append(df)
        print(f"[{i + 1}/{len(ds)}]")
    data = pd.concat(rows)
    out = Path(args.out_dir) / f"pilot_metrics_{args.tag}.csv"
    data.to_csv(out, index=False)
    print("метрики:", out)

    pairs = [("entropy", "max_prob"), ("entropy", "softmax_margin"),
             ("max_prob", "softmax_margin")]
    corr_rows = []
    for layer, g in data.groupby("layer"):
        row = {"layer": layer}
        for a, b in pairs:
            row[f"rho__{a}__{b}"] = spearmanr(g[a], g[b])[0]
        corr_rows.append(row)
    corr = pd.DataFrame(corr_rows)
    out_c = Path(args.out_dir) / f"pilot_correlations_{args.tag}.csv"
    corr.to_csv(out_c, index=False)
    print("корреляции:", out_c)

    n_layers = len(corr)
    for a, b in pairs:
        n = (corr[f"rho__{a}__{b}"].abs() > 0.9).sum()
        verdict = "ИЗБЫТОЧНЫ" if n / n_layers > 0.5 else "НЕ избыточны"
        print(f"{a} vs {b}: |rho|>0.9 на {n}/{n_layers} слоёв -> {verdict}")


if __name__ == "__main__":
    main()
