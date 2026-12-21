"""
Анализ направления 1: AUROC «метрика на слое l предсказывает, что финальный
ответ верен» по слоям, для TriviaQA и GSM8K (Qwen2.5-3B).

Вход: results/main_triviaqa.csv, results/main_gsm8k_steps.csv,
      results/main_gsm8k_examples.csv
Выход: results/auroc_triviaqa.csv, results/auroc_gsm8k_mean_steps.csv,
       results/fig_auroc_triviaqa.png, results/fig_auroc_gsm8k.png

Агрегация GSM8K: среднее метрики по всем шагам генерации.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "code" / "results"  # сырые замеры
RES = ROOT / "results"                   # сюда пишем выход

METRICS = [
    "entropy",
    "max_prob",
    "softmax_margin",
    "agreement_with_final",
    "saturation_consecutive",
]
# читаемые подписи для графиков
LABELS = {
    "entropy": "entropy",
    "max_prob": "max prob",
    "softmax_margin": "margin",
    "agreement_with_final": "top-1 agreement с финалом",
    "saturation_consecutive": "saturation (соседние)",
}


def auroc(scores, labels):
    """AUROC через ранговую статистику (Манн-Уитни), без sklearn.
    <0.5 — метрика предсказывает наоборот (высокое значение -> ошибка)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    mask = ~np.isnan(s)
    s, y = s[mask], y[mask]
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank().to_numpy()
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auroc_by_layer(df, label_col):
    rows = []
    for layer, g in df.groupby("layer"):
        row = {"layer": layer, "rel_depth": g.rel_depth.iloc[0]}
        for m in METRICS:
            row[m] = auroc(g[m], g[label_col])
        rows.append(row)
    return pd.DataFrame(rows)


def plot_auroc(au, title, out_png):
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in METRICS:
        ax.plot(au.rel_depth, au[m], marker=".", ms=4, label=LABELS[m])
    ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="случайный уровень")
    ax.set_xlabel("относительная глубина слоя (0 = эмбеддинг, 1 = последний)")
    ax.set_ylabel("AUROC")
    ax.set_title(title)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print("сохранено:", out_png)


# ---------- TriviaQA ----------
t = pd.read_csv(DATA / "main_triviaqa.csv")
acc_contains = t.groupby("example_id").em_contains.first().mean()
print(f"TriviaQA: n={t.example_id.nunique()}, accuracy (contains) = {acc_contains:.1%}")

au_t = auroc_by_layer(t, "em_contains")
au_t.to_csv(RES / "auroc_triviaqa.csv", index=False)

# сверка с превью
prev = pd.read_csv(DATA / "auroc_triviaqa_preview.csv")
diffs = []
for m in METRICS:
    d = (au_t[m] - prev.set_index("layer").reindex(au_t.layer)[m]).abs().max()
    diffs.append(d)
print(f"сверка с превью: max расхождение = {max(diffs):.2e}")

plot_auroc(
    au_t,
    f"TriviaQA: AUROC метрик по глубине (Qwen2.5-3B, первый токен, n=200, acc={acc_contains:.0%})",
    RES / "fig_auroc_triviaqa.png",
)

# ---------- GSM8K ----------
gs = pd.read_csv(DATA / "main_gsm8k_steps.csv")
ex = pd.read_csv(DATA / "main_gsm8k_examples.csv")
acc_gsm = ex.correct.mean()
n_trunc = int((ex.n_tokens >= 256).sum())
print(f"GSM8K: n={len(ex)}, accuracy = {acc_gsm:.1%}, уперлись в лимит 256 токенов: {n_trunc}/{len(ex)}")

# агрегация: среднее по шагам внутри примера
agg = gs.groupby(["example_id", "layer", "rel_depth"], as_index=False)[METRICS].mean()
agg = agg.merge(ex[["example_id", "correct"]], on="example_id")

au_g = auroc_by_layer(agg, "correct")
au_g.to_csv(RES / "auroc_gsm8k_mean_steps.csv", index=False)

plot_auroc(
    au_g,
    f"GSM8K: AUROC метрик по глубине (Qwen2.5-3B, среднее по шагам, n=100, acc={acc_gsm:.0%})",
    RES / "fig_auroc_gsm8k.png",
)

# ---------- сводка лучших слоёв ----------
print("\nЛучший AUROC по каждой метрике:")
for task, au in [("TriviaQA", au_t), ("GSM8K", au_g)]:
    for m in METRICS:
        i = au[m].idxmax()
        print(f"  {task:8s} {LABELS[m]:20s} max {au[m][i]:.3f} на rel_depth={au.rel_depth[i]:.2f}")
