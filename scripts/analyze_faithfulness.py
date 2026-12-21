"""
CNN/DailyMail: предсказывает ли неопределённость галлюцинации (faithfulness).

Метка бинарная (unfaithful по вердикту LLM-судьи, runs/run_faithfulness.py) —
AUROC метрик неопределённости по слоям, как в задачах с бинарной меткой,
плюс Spearman с числом ошибок. Отдельно: различают ли rougeL/bertscore
фактичные и содержащие галлюцинации рефераты (проверка, что поверхностные
метрики этого не ловят).

Вход: results/faithfulness_<tag>.csv, main_cnndm_<tag>_steps.csv,
      main_cnndm_<tag>_quality.csv (в --data-dir)
Выход: results/faithfulness_auroc.csv, results/fig_faithfulness.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent

METRICS = ["entropy", "max_prob", "softmax_margin",
           "agreement_with_final", "saturation_consecutive"]
MODEL_NAMES = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B",
               "mistral7b": "Mistral-7B"}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC через ранги (Mann-Whitney), без sklearn."""
    pos, neg = labels.sum(), (1 - labels).sum()
    if pos == 0 or neg == 0:
        return np.nan
    rs = rankdata(scores)[labels == 1].sum()
    return (rs - pos * (pos + 1) / 2) / (pos * neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["qwen3b", "qwen7b", "mistral7b"])
    ap.add_argument("--data-dir", default=str(ROOT.parent / "code" / "results"))
    ap.add_argument("--faith-dir", default=str(ROOT / "results"),
                    help="каталог с faithfulness_<tag>.csv")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    data_dir, faith_dir, out_dir = (Path(args.data_dir), Path(args.faith_dir),
                                    Path(args.out_dir))

    rows, summary = [], []
    for tag in args.tags:
        f = pd.read_csv(faith_dir / f"faithfulness_{tag}.csv").dropna(
            subset=["unfaithful"])
        st = pd.read_csv(data_dir / f"main_cnndm_{tag}_steps.csv")
        q = pd.read_csv(data_dir / f"main_cnndm_{tag}_quality.csv")
        f = f.merge(q, on="example_id", how="left")
        rate = f.unfaithful.mean()

        # ловят ли поверхностные метрики галлюцинации
        q_auc = {t: auroc(-f[t].to_numpy(), f.unfaithful.to_numpy())
                 for t in ["rougeL", "bertscore"]}
        summary.append({"model": tag, "n": len(f), "unfaithful_rate": rate,
                        "errors_mean": f.n_errors.mean(),
                        "auroc_rougeL": q_auc["rougeL"],
                        "auroc_bertscore": q_auc["bertscore"]})
        print(f"{tag}: unfaithful {rate:.1%}, ошибок/реферат "
              f"{f.n_errors.mean():.2f}, AUROC rougeL {q_auc['rougeL']:.2f}, "
              f"bertscore {q_auc['bertscore']:.2f}")

        # сигнал по слоям vs метка
        agg = st.groupby(["example_id", "layer", "rel_depth"],
                         as_index=False)[METRICS].mean()
        agg = agg.merge(f[["example_id", "unfaithful", "n_errors"]],
                        on="example_id")
        for layer, g in agg.groupby("layer"):
            y = g.unfaithful.to_numpy()
            row = {"model": tag, "layer": layer,
                   "rel_depth": g.rel_depth.iloc[0]}
            for m in METRICS:
                row[f"auroc__{m}"] = auroc(g[m].to_numpy(), y)
                row[f"rho_errors__{m}"] = g[m].corr(g.n_errors,
                                                    method="spearman")
            rows.append(row)

    au = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    au.to_csv(out_dir / "faithfulness_auroc.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "faithfulness_summary.csv",
                                 index=False)
    print("сохранено:", out_dir / "faithfulness_auroc.csv,",
          out_dir / "faithfulness_summary.csv")

    n_t = len(args.tags)
    fig, axes = plt.subplots(n_t, 2, figsize=(13, 4.2 * n_t), sharex=True,
                             squeeze=False)
    for r, tag in enumerate(args.tags):
        d = au[au.model == tag]
        for m in METRICS:
            axes[r][0].plot(d.rel_depth, d[f"auroc__{m}"], marker=".", ms=3,
                            label=m)
            axes[r][1].plot(d.rel_depth, d[f"rho_errors__{m}"], marker=".",
                            ms=3, label=m)
        axes[r][0].axhline(0.5, color="gray", lw=0.7)
        axes[r][1].axhline(0, color="gray", lw=0.7)
        if r == 0:
            axes[r][0].set_title("AUROC(метрика → галлюцинации)", fontsize=10)
            axes[r][1].set_title("ρ(метрика, число ошибок)", fontsize=10)
        axes[r][0].set_ylabel(MODEL_NAMES.get(tag, tag), fontsize=10)
        if r == n_t - 1:
            for c in range(2):
                axes[r][c].set_xlabel("относительная глубина", fontsize=9)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("CNN/DailyMail: сигнал неопределённости vs фактичность "
                 "реферата (вердикт LLM-судьи)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_faithfulness.png", dpi=150)
    print("сохранено:", out_dir / "fig_faithfulness.png")

    print("\nМаксимальные |AUROC-0.5| по метрикам:")
    for tag in args.tags:
        d = au[au.model == tag]
        for m in METRICS:
            col = d[f"auroc__{m}"]
            i = (col - 0.5).abs().idxmax()
            print(f"  {tag:10s} {m:22s} {col[i]:.2f} на "
                  f"rel_depth={d.rel_depth[i]:.2f}")


if __name__ == "__main__":
    main()
