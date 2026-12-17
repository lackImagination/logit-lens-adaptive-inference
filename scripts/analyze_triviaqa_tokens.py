"""
TriviaQA: зависит ли AUROC от того, какие токены агрегируются.

В основном анализе для сравнимости моделей использовался только первый
токен ответа. Здесь для моделей с полными послойными данными (Qwen2.5-7B,
Mistral-7B) сравниваются три агрегации:
- первый токен (step == 0);
- среднее по всем токенам ответа;
- последний токен ответа.

Вход: сырые *_steps.csv (локально; передать --data-dir).
Выход: results/auroc_triviaqa_tokens.csv, results/fig_triviaqa_tokens.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

METRICS = ["entropy", "max_prob", "softmax_margin",
           "agreement_with_final", "saturation_consecutive"]
MODELS = [("qwen7b", "Qwen2.5-7B"), ("mistral7b", "Mistral-7B")]
AGGS = ["первый токен", "среднее по токенам", "последний токен"]


def auroc(s, y):
    s = np.asarray(s, float)
    y = np.asarray(y, bool)
    m = ~np.isnan(s)
    s, y = s[m], y[m]
    pos, neg = y.sum(), (~y).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def aggregate(st, mode):
    if mode == "первый токен":
        st = st[st.step == 0]
        return st[["example_id", "layer", "rel_depth"] + METRICS]
    if mode == "последний токен":
        st = st[st.step == st.groupby("example_id").step.transform("max")]
        return st[["example_id", "layer", "rel_depth"] + METRICS]
    return st.groupby(["example_id", "layer", "rel_depth"], as_index=False)[METRICS].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "results"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    res, out_dir = Path(args.data_dir), Path(args.out_dir)

    rows = []
    for tag, name in MODELS:
        st = pd.read_csv(res / f"main_triviaqa_{tag}_steps.csv")
        ex = pd.read_csv(res / f"main_triviaqa_{tag}_examples.csv")
        labels = ex.set_index("example_id").label
        n_tok = st.groupby("example_id").step.max() + 1
        print(f"{name}: n={st.example_id.nunique()}, "
              f"длина ответа: медиана {int(n_tok.median())} токенов "
              f"(min {int(n_tok.min())}, max {int(n_tok.max())})")
        for mode in AGGS:
            df = aggregate(st, mode)
            df["label"] = df.example_id.map(labels)
            for layer, g in df.groupby("layer"):
                row = {"model": tag, "agg": mode, "layer": layer,
                       "rel_depth": g.rel_depth.iloc[0]}
                for m in METRICS:
                    row[m] = auroc(g[m], g.label)
                rows.append(row)

    au = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    au.to_csv(out_dir / "auroc_triviaqa_tokens.csv", index=False)
    print("сохранено:", out_dir / "auroc_triviaqa_tokens.csv")

    fig, axes = plt.subplots(2, 5, figsize=(19, 7), sharex=True, sharey=True)
    for r, (tag, name) in enumerate(MODELS):
        for c, m in enumerate(METRICS):
            ax = axes[r][c]
            for mode in AGGS:
                d = au[(au.model == tag) & (au["agg"] == mode)]
                ax.plot(d.rel_depth, d[m], marker=".", ms=3, label=mode)
            ax.axhline(0.5, color="gray", ls="--", lw=0.7)
            ax.set_ylim(0.35, 0.85)
            if r == 0:
                ax.set_title(m, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{name}\nAUROC", fontsize=10)
            if r == 1:
                ax.set_xlabel("относительная глубина", fontsize=9)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("TriviaQA: AUROC при разных агрегациях по токенам ответа")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_triviaqa_tokens.png", dpi=150)
    print("сохранено:", out_dir / "fig_triviaqa_tokens.png")

    print("\nМаксимальный AUROC по слоям (сводка):")
    for (tag, mode), g in au.groupby(["model", "agg"]):
        best = max(METRICS, key=lambda m: g[m].max())
        print(f"  {tag:10s} {mode:22s} лучший {best}: {g[best].max():.3f}")


if __name__ == "__main__":
    main()
