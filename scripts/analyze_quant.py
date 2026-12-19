"""
Сравнение fp16 и 4-bit (NF4): сохраняется ли сигнал неопределённости.

Для каждой модели и задачи: accuracy fp16 vs 4bit, доля сменившихся меток,
кривые AUROC по глубине (GSM8K — среднее последних 20 шагов,
TriviaQA — первый токен, как в основном анализе).

Вход:  --data-dir с main_*_{steps,examples}.csv (fp16 и *_4bit_*)
Выход: quant_compare.csv, fig_quant_auroc.png в --out-dir
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = [
    "entropy",
    "max_prob",
    "softmax_margin",
    "agreement_with_final",
    "saturation_consecutive",
]
LABELS = {
    "entropy": "entropy",
    "max_prob": "max prob",
    "softmax_margin": "margin",
    "agreement_with_final": "top-1 agreement с финалом",
    "saturation_consecutive": "saturation (соседние)",
}

# теги в именах файлов: fp16 и 4-bit (у 3B fp16 без суффикса)
MODELS = {"qwen3b": ("", "_qwen3b_4bit"),
          "qwen7b": ("_qwen7b", "_qwen7b_4bit"),
          "mistral7b": ("_mistral7b", "_mistral7b_4bit")}
N_LAST = 20  # агрегация GSM8K: среднее последних N шагов


def auroc(scores, labels):
    """AUROC через ранговую статистику (Манн-Уитни), без sklearn."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    mask = ~np.isnan(s)
    s, y = s[mask], y[mask]
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank().to_numpy()
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def load_run(data_dir, task, tag):
    """Шаги + метки верности. У 3B-fp16 колонка correct/em_contains."""
    steps = pd.read_csv(data_dir / f"main_{task}{tag}_steps.csv") if tag else None
    if task == "triviaqa" and tag == "":
        df = pd.read_csv(data_dir / "main_triviaqa.csv")  # метки в том же файле
        steps = df[["example_id", "step", "layer", "rel_depth"] + METRICS]
        labels = df.groupby("example_id").em_contains.first()
        return steps, labels
    if steps is None:
        steps = pd.read_csv(data_dir / f"main_{task}_steps.csv")
    ex = pd.read_csv(data_dir / f"main_{task}{tag}_examples.csv")
    col = "correct" if "correct" in ex.columns else "label"
    labels = ex.set_index("example_id")[col]
    return steps, labels


def aggregate(steps, labels, task):
    """Метрики примера на каждом слое + метка."""
    if task == "gsm8k":
        last = steps.groupby("example_id").tail(N_LAST)
        agg = last.groupby(["example_id", "layer", "rel_depth"], as_index=False)[METRICS].mean()
    else:  # triviaqa: первый токен
        agg = steps[steps.step == 0].copy()
    agg["y"] = agg.example_id.map(labels).astype(bool)
    return agg


def auroc_by_layer(agg):
    rows = []
    for layer, g in agg.groupby("layer"):
        row = {"layer": layer, "rel_depth": g.rel_depth.iloc[0]}
        for m in METRICS:
            row[m] = auroc(g[m], g["y"])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    summary, curves = [], {}
    for model, (tag16, tag4) in MODELS.items():
        for task in ["gsm8k", "triviaqa"]:
            runs = {}
            for quant, suffix in [("fp16", tag16), ("4bit", tag4)]:
                steps, labels = load_run(data_dir, task, suffix)
                agg = aggregate(steps, labels, task)
                runs[quant] = (auroc_by_layer(agg), labels)
                curves[(model, task, quant)] = runs[quant][0]
            au16, y16 = runs["fp16"]
            au4, y4 = runs["4bit"]
            common = y16.index.intersection(y4.index)
            flips = int((y16[common] != y4[common]).sum())
            for m in METRICS:
                i16, i4 = au16[m].idxmax(), au4[m].idxmax()
                summary.append({
                    "model": model, "task": task, "metric": m,
                    "acc_fp16": y16.mean(), "acc_4bit": y4.mean(),
                    "n": len(common), "label_flips": flips,
                    "flip_rate": flips / len(common),
                    "auroc_fp16_max": au16[m][i16], "rel_depth_fp16": au16.rel_depth[i16],
                    "auroc_4bit_max": au4[m][i4], "rel_depth_4bit": au4.rel_depth[i4],
                })
            print(f"{model:9s} {task:8s} acc {y16.mean():.1%} -> {y4.mean():.1%}, "
                  f"смена меток {flips}/{len(common)} ({flips / len(common):.1%})")

    sm = pd.DataFrame(summary)
    sm.to_csv(out_dir / "quant_compare.csv", index=False)
    print("сохранено:", out_dir / "quant_compare.csv")

    # график: строки — задачи, столбцы — модели; сплошная fp16, пунктир 4bit
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    colors = dict(zip(METRICS, plt.cm.tab10.colors))
    for j, model in enumerate(MODELS):
        for i, task in enumerate(["gsm8k", "triviaqa"]):
            ax = axes[i][j]
            for m in METRICS:
                for quant, ls in [("fp16", "-"), ("4bit", "--")]:
                    au = curves[(model, task, quant)]
                    ax.plot(au.rel_depth, au[m], ls, color=colors[m], lw=1.2,
                            label=f"{LABELS[m]} ({quant})" if (i, j) == (0, 0) else None)
            ax.axhline(0.5, color="gray", ls=":", lw=0.8)
            ax.set_title(f"{model}, {task}")
            if i == 1:
                ax.set_xlabel("относительная глубина")
            if j == 0:
                ax.set_ylabel("AUROC")
    axes[0][0].legend(fontsize=7, ncol=2)
    fig.suptitle("AUROC метрик по глубине: fp16 (сплошная) vs 4-bit NF4 (пунктир)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_quant_auroc.png", dpi=150)
    print("сохранено:", out_dir / "fig_quant_auroc.png")

    print("\nМаксимальный AUROC (лучшая метрика на ячейку):")
    best = sm.loc[sm.groupby(["model", "task"]).auroc_fp16_max.idxmax()]
    for _, r in best.iterrows():
        print(f"  {r.model:9s} {r.task:8s} {LABELS[r.metric]:22s} "
              f"{r.auroc_fp16_max:.3f} -> {r.auroc_4bit_max:.3f}")


if __name__ == "__main__":
    main()
