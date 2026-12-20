"""
Анализ условного acceptance: связь с пробой неопределённости 3B.

Проверяет, может ли проба 3B а-приори предсказать, где спекулятивное
декодирование 3B→7B окупится: корреляции acceptance с пробой,
с правильностью 3B/7B и с совпадением ответов; сравнение с бесплатными
метриками финальных логитов.

Вход:  conditional_acceptance.csv + main_gsm8k_{steps,examples}.csv +
       main_gsm8k_qwen7b_examples.csv в --data-dir
Выход: acceptance_analysis.csv, fig_acceptance.png в --out-dir
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ablate_gate_cost import FREE_METRICS, oof_scores
from probe_classifier import build_features, load_run
from simulate_adaptive_sampling import probe_scores
from src.evaluation import extract_final_number


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    acc = pd.read_csv(data_dir / "conditional_acceptance.csv").set_index("example_id")
    ex_s = pd.read_csv(data_dir / "main_gsm8k_examples.csv").set_index("example_id")
    ex_l = pd.read_csv(data_dir / "main_gsm8k_qwen7b_examples.csv").set_index("example_id")
    probe = probe_scores(data_dir, "").set_index("example_id").probe

    steps, labels = load_run(data_dir, "gsm8k", "")
    X, y, names, layers = build_features(steps, labels, "gsm8k")
    ids = np.sort(steps.example_id.unique())
    last = max(layers.index)
    Xf = pd.DataFrame(X, index=ids, columns=names)[
        [f"{m}@l{last}" for m in FREE_METRICS]].to_numpy()
    free = pd.Series(oof_scores(Xf, y), index=ids)

    ans_s = ex_s.prediction.map(lambda t: extract_final_number(t) if isinstance(t, str) else None)
    ans_l = ex_l.prediction.map(lambda t: extract_final_number(t) if isinstance(t, str) else None)

    df = pd.DataFrame({
        "acceptance": acc.acceptance, "probe": probe, "free": free,
        "ok_s": ex_s.correct.astype(bool), "ok_l": ex_l.label.astype(bool),
        "same_ans": (ans_s == ans_l).astype(float),
        "n_tokens": acc.n_tokens,
    }).dropna()
    df.to_csv(out_dir / "acceptance_analysis.csv", index=True)

    print(f"n={len(df)} | средний acceptance: {df.acceptance.mean():.3f}")
    for col in ["probe", "free", "ok_s", "ok_l", "same_ans", "n_tokens"]:
        r = spearmanr(df[col], df.acceptance)
        print(f"  {col:9s} vs acceptance: rho={r.statistic:+.3f}, p={r.pvalue:.1e}")

    df["terc"] = pd.qcut(df.probe, 3, labels=["низ", "сер", "выс"])
    print("\nпо терцилям пробы:")
    print(df.groupby("terc", observed=True)
            .agg(n=("acceptance", "size"), acceptance=("acceptance", "mean"),
                 same_ans=("same_ans", "mean")).round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, col, title in [(axes[0], "probe", "проба (все слои)"),
                           (axes[1], "free", "бесплатные метрики")]:
        ax.scatter(df[col], df.acceptance, s=14, alpha=0.6)
        m, b = np.polyfit(df[col], df.acceptance, 1)
        xs = np.linspace(df[col].min(), df[col].max(), 50)
        ax.plot(xs, m * xs + b, "r--", lw=1)
        r = spearmanr(df[col], df.acceptance)
        ax.set_xlabel(f"скор: {title}")
        ax.set_title(f"ρ={r.statistic:.2f} (p={r.pvalue:.0e})")
    axes[0].set_ylabel("условный acceptance 7B")
    fig.suptitle("Предсказуемость acceptance спекуляции 3B→7B")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_acceptance.png", dpi=150)
    print("\nсохранено:", out_dir / "acceptance_analysis.csv")


if __name__ == "__main__":
    main()
