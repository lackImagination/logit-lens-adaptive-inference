"""
CNN/DailyMail: корреляция неопределённости по слоям с качеством реферата.

Метка качества непрерывная (rougeL, bertscore) — поэтому Spearman по слоям
(вместо AUROC, как в задачах с бинарной меткой). Агрегация метрик: среднее
по всем шагам генерации реферата.

Вход: results/main_cnndm_<tag>_steps.csv, results/main_cnndm_<tag>_quality.csv
Выход: results/cnndm_spearman.csv, results/fig_cnndm_spearman.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

METRICS = ["entropy", "max_prob", "softmax_margin",
           "agreement_with_final", "saturation_consecutive"]
TARGETS = ["rougeL", "bertscore"]
MODEL_NAMES = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "mistral7b": "Mistral-7B"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["qwen7b"])
    ap.add_argument("--data-dir", default=str(ROOT.parent / "code" / "results"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    res, out_dir = Path(args.data_dir), Path(args.out_dir)

    rows = []
    for tag in args.tags:
        st = pd.read_csv(res / f"main_cnndm_{tag}_steps.csv")
        q = pd.read_csv(res / f"main_cnndm_{tag}_quality.csv")
        agg = st.groupby(["example_id", "layer", "rel_depth"],
                         as_index=False)[METRICS].mean()
        agg = agg.merge(q, on="example_id")
        print(f"{tag}: n={agg.example_id.nunique()}, "
              f"rougeL mean={q.rougeL.mean():.3f}, bertscore mean={q.bertscore.mean():.3f}")
        for layer, g in agg.groupby("layer"):
            row = {"model": tag, "layer": layer, "rel_depth": g.rel_depth.iloc[0]}
            for m in METRICS:
                for t in TARGETS:
                    row[f"rho__{m}__{t}"] = g[m].corr(g[t], method="spearman")
            rows.append(row)

    sp = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.to_csv(out_dir / "cnndm_spearman.csv", index=False)
    print("сохранено:", out_dir / "cnndm_spearman.csv")

    n_t = len(args.tags)
    fig, axes = plt.subplots(n_t, 2, figsize=(13, 4.2 * n_t), sharex=True, squeeze=False)
    for r, tag in enumerate(args.tags):
        for c, t in enumerate(TARGETS):
            ax = axes[r][c]
            d = sp[sp.model == tag]
            for m in METRICS:
                ax.plot(d.rel_depth, d[f"rho__{m}__{t}"], marker=".", ms=3, label=m)
            ax.axhline(0, color="gray", lw=0.7)
            if r == 0:
                ax.set_title(f"ρ(метрика, {t})", fontsize=10)
            if c == 0:
                ax.set_ylabel(MODEL_NAMES.get(tag, tag), fontsize=10)
            if r == n_t - 1:
                ax.set_xlabel("относительная глубина", fontsize=9)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("CNN/DailyMail: корреляция Спирмена метрик неопределённости "
                 "с качеством реферата (среднее по шагам)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cnndm_spearman.png", dpi=150)
    print("сохранено:", out_dir / "fig_cnndm_spearman.png")

    print("\nМаксимальные |ρ| по метрикам (rougeL):")
    for tag in args.tags:
        d = sp[sp.model == tag]
        for m in METRICS:
            col = d[f"rho__{m}__rougeL"]
            i = col.abs().idxmax()
            print(f"  {tag:10s} {m:22s} {col[i]:+.2f} на rel_depth={d.rel_depth[i]:.2f}")


if __name__ == "__main__":
    main()
