"""
Сравнительный анализ: AUROC метрик по относительной глубине для трёх
моделей (Qwen2.5-3B, Qwen2.5-7B, Mistral-7B) x две задачи.

Единообразие сравнения:
- TriviaQA: метрики первого токена (у 3B сохранены только они) + метка
  em_contains / label;
- GSM8K: среднее по последним 20 шагам.

Выход: results/auroc_compare.csv, results/fig_compare_auroc.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

METRICS = ["entropy", "max_prob", "softmax_margin",
           "agreement_with_final", "saturation_consecutive"]
MODELS = [("qwen3b", "Qwen2.5-3B"), ("qwen7b", "Qwen2.5-7B"), ("mistral7b", "Mistral-7B")]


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


def load_triviaqa(tag):
    """Единый вид: example_id, layer, rel_depth, метрики, label.
    Для сравнимости между моделями — только первый токен (step==0)."""
    if tag == "qwen3b":
        df = pd.read_csv(RES / "main_triviaqa.csv")
        df = df.rename(columns={"em_contains": "label"})
        return df[["example_id", "layer", "rel_depth", "label"] + METRICS]
    st = pd.read_csv(RES / f"main_triviaqa_{tag}_steps.csv")
    ex = pd.read_csv(RES / f"main_triviaqa_{tag}_examples.csv")
    st = st[st.step == 0]
    return st.merge(ex[["example_id", "label"]], on="example_id")


def load_gsm8k(tag):
    """Среднее по последним 20 шагам генерации."""
    if tag == "qwen3b":
        st = pd.read_csv(RES / "main_gsm8k_steps.csv")
        ex = pd.read_csv(RES / "main_gsm8k_examples.csv")
        ex = ex.rename(columns={"correct": "label"})
    else:
        st = pd.read_csv(RES / f"main_gsm8k_{tag}_steps.csv")
        ex = pd.read_csv(RES / f"main_gsm8k_{tag}_examples.csv")
    st = st[st.step > st.groupby("example_id").step.transform("max") - 20]
    agg = st.groupby(["example_id", "layer", "rel_depth"], as_index=False)[METRICS].mean()
    return agg.merge(ex[["example_id", "label"]], on="example_id")


all_rows = []
for task, loader in [("triviaqa", load_triviaqa), ("gsm8k", load_gsm8k)]:
    for tag, name in MODELS:
        df = loader(tag)
        acc = df.groupby("example_id").label.first().mean()
        for layer, g in df.groupby("layer"):
            row = {"task": task, "model": tag, "layer": layer,
                   "rel_depth": g.rel_depth.iloc[0], "acc": acc}
            for m in METRICS:
                row[m] = auroc(g[m], g.label)
            all_rows.append(row)

au = pd.DataFrame(all_rows)
au.to_csv(RES / "auroc_compare.csv", index=False)
print("сохранено:", RES / "auroc_compare.csv")

fig, axes = plt.subplots(2, 5, figsize=(19, 7), sharex=True)
for r, task in enumerate(["triviaqa", "gsm8k"]):
    for c, m in enumerate(METRICS):
        ax = axes[r][c]
        for tag, name in MODELS:
            d = au[(au.task == task) & (au.model == tag)]
            ax.plot(d.rel_depth, d[m], marker=".", ms=3, label=name)
        ax.axhline(0.5, color="gray", ls="--", lw=0.7)
        ax.set_ylim(0.3, 0.85)
        if r == 0:
            ax.set_title(m, fontsize=10)
        if c == 0:
            ax.set_ylabel(f"{task}\nAUROC", fontsize=10)
        if r == 1:
            ax.set_xlabel("относительная глубина", fontsize=9)
axes[0][0].legend(fontsize=8)
fig.suptitle("AUROC «метрика предсказывает верность ответа» по глубине: 3 модели x 2 задачи")
fig.tight_layout()
fig.savefig(RES / "fig_compare_auroc.png", dpi=150)
print("сохранено:", RES / "fig_compare_auroc.png")

print("\nМаксимальный AUROC по метрикам (по всем слоям):")
for task in ["triviaqa", "gsm8k"]:
    print(f"  {task}:")
    for tag, name in MODELS:
        d = au[(au.task == task) & (au.model == tag)]
        acc = d.acc.iloc[0]
        best = {m: d[m].max() for m in METRICS}
        b = max(best, key=best.get)
        print(f"    {name:12s} acc={acc:.0%}  " +
              "  ".join(f"{m}={best[m]:.2f}" for m in METRICS) +
              f"   <- лучшая: {b}")
