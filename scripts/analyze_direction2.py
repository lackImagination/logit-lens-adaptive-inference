"""
Анализ направления 2: предсказывает ли неопределённость хода 1
неопределённость хода 2 (MT-Bench, 80 диалогов, 3 модели).

Для каждой модели, метрики и слоя — корреляция Спирмена между средним
значением метрики в ходе 1 и в ходе 2 по 80 диалогам (src/analysis.py,
context_effect). Дополнительно: сдвиг уровня метрики от хода 1 к ходу 2.

Выход: results/direction2_context.csv, results/fig_direction2.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analysis import context_effect

ROOT = Path(__file__).resolve().parent.parent

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--data-dir", default=str(ROOT.parent / "code" / "results"))
_ap.add_argument("--out-dir", default=str(ROOT / "results"))
_args = _ap.parse_args()
DATA = Path(_args.data_dir)   # сырые замеры
RES = Path(_args.out_dir)     # сюда пишем выход

METRICS = ["entropy", "max_prob", "softmax_margin",
           "agreement_with_final", "saturation_consecutive"]
MODELS = [("qwen3b", "Qwen2.5-3B"), ("qwen7b", "Qwen2.5-7B"), ("mistral7b", "Mistral-7B")]

rows = []
shifts = []
for tag, name in MODELS:
    st = pd.read_csv(DATA / f"mtbench_{tag}_steps.csv")
    # среднее по шагам внутри хода -> (example_id, turn, layer)
    agg = st.groupby(["example_id", "turn", "layer", "rel_depth"], as_index=False)[METRICS].mean()
    for m in METRICS:
        ce = context_effect(agg, metric_col=m)
        ce["model"] = tag
        ce["metric"] = m
        rows.append(ce)
    # сдвиг уровня метрик между ходами (среднее по диалогам и слоям)
    pv = agg.groupby("turn")[METRICS].mean()
    shifts.append({"model": tag, **{m: pv[m].to_dict() for m in METRICS}})

ctx = pd.concat(rows, ignore_index=True)
ctx.to_csv(RES / "direction2_context.csv", index=False)
print("сохранено:", RES / "direction2_context.csv")

fig, axes = plt.subplots(3, 5, figsize=(19, 9), sharex=True)
for r, (tag, name) in enumerate(MODELS):
    st = pd.read_csv(DATA / f"mtbench_{tag}_steps.csv")
    rel = st.groupby("layer").rel_depth.first()
    for c, m in enumerate(METRICS):
        ax = axes[r][c]
        d = ctx[(ctx.model == tag) & (ctx.metric == m)].set_index("layer")
        ax.plot(rel.loc[d.index], d.correlation, marker=".", ms=3)
        ax.axhline(0, color="gray", lw=0.7)
        ax.set_ylim(-0.2, 1.0)
        if r == 0:
            ax.set_title(m, fontsize=10)
        if c == 0:
            ax.set_ylabel(f"{name}\nρ(ход1, ход2)", fontsize=10)
        if r == 2:
            ax.set_xlabel("относительная глубина", fontsize=9)
fig.suptitle("Направление 2: корреляция Спирмена метрик хода 1 и хода 2 (MT-Bench, n=80)")
fig.tight_layout()
fig.savefig(RES / "fig_direction2.png", dpi=150)
print("сохранено:", RES / "fig_direction2.png")

print("\nСредняя корреляция по слоям (сила связи ход 1 -> ход 2):")
for (tag, m), g in ctx.groupby(["model", "metric"]):
    print(f"  {tag:10s} {m:22s} mean ρ = {g.correlation.mean():.2f}  "
          f"(слои 60-100% глубины: {g[g.layer >= g.layer.max()*0.6].correlation.mean():.2f})")

print("\nСдвиг уровня метрик ход 1 -> ход 2 (среднее по слоям/диалогам):")
for s in shifts:
    print(f"  {s['model']:10s} " + "  ".join(
        f"{m}: {s[m][1]:.3f} -> {s[m][2]:.3f}" for m in ["entropy", "max_prob"]))
