"""
Бутстрэп-доверительные интервалы для кривых AUROC (направление 1).

Для каждого среза (модель x задача) примеры ресэмплируются с возвращением
B раз; на каждом ресэмпле AUROC пересчитывается по всем слоям и метрикам
(один и тот же ресэмпл для всех слоёв/метрик — интервалы согласованы).
Интервал — перцентили 2.5/97.5 распределения по ресэмплам.

Срезы те же, что в analyze_compare.py:
- TriviaQA: метрики первого токена, метка em_contains;
- GSM8K: среднее по последним 20 шагам.

Вход: сырые *_steps.csv (локально; в репозитории их нет — передать
      --data-dir с путём к ним).
Выход: results/auroc_compare_ci.csv, results/fig_compare_auroc_ci.png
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
MODELS = [("qwen3b", "Qwen2.5-3B"), ("qwen7b", "Qwen2.5-7B"), ("mistral7b", "Mistral-7B")]


def load_triviaqa(res, tag):
    """example_id, layer, rel_depth, метрики, label — только первый токен."""
    if tag == "qwen3b":
        df = pd.read_csv(res / "main_triviaqa.csv")
        df = df.rename(columns={"em_contains": "label"})
        return df[["example_id", "layer", "rel_depth", "label"] + METRICS]
    st = pd.read_csv(res / f"main_triviaqa_{tag}_steps.csv")
    ex = pd.read_csv(res / f"main_triviaqa_{tag}_examples.csv")
    st = st[st.step == 0]
    return st.merge(ex[["example_id", "label"]], on="example_id")


def load_gsm8k(res, tag):
    """Среднее по последним 20 шагам генерации."""
    if tag == "qwen3b":
        st = pd.read_csv(res / "main_gsm8k_steps.csv")
        ex = pd.read_csv(res / "main_gsm8k_examples.csv")
        ex = ex.rename(columns={"correct": "label"})
    else:
        st = pd.read_csv(res / f"main_gsm8k_{tag}_steps.csv")
        ex = pd.read_csv(res / f"main_gsm8k_{tag}_examples.csv")
    st = st[st.step > st.groupby("example_id").step.transform("max") - 20]
    agg = st.groupby(["example_id", "layer", "rel_depth"], as_index=False)[METRICS].mean()
    return agg.merge(ex[["example_id", "label"]], on="example_id")


def to_arrays(df):
    """DataFrame -> (S [n_examples, n_layers, n_metrics], y [n], layers,
    rel_depth [n_layers])."""
    layers = sorted(df.layer.unique())
    ids = np.sort(df.example_id.unique())
    S = np.full((len(ids), len(layers), len(METRICS)), np.nan)
    id_pos = {v: i for i, v in enumerate(ids)}
    lay_pos = {v: i for i, v in enumerate(layers)}
    ii = df.example_id.map(id_pos).to_numpy()
    jj = df.layer.map(lay_pos).to_numpy()
    for k, m in enumerate(METRICS):
        S[ii, jj, k] = df[m].to_numpy()
    y = df.groupby("example_id").label.first().reindex(ids).to_numpy(dtype=bool)
    rel = df.groupby("layer").rel_depth.first().reindex(layers).to_numpy()
    return S, y, layers, rel


def auroc_all(S, y):
    """AUROC для каждого (слой, метрика) векторно. S [n, L, M], y [n] bool.
    NaN в S -> nan в соответствующей ячейке результата."""
    n, L, M = S.shape
    pos, neg = int(y.sum()), int((~y).sum())
    out = np.full((L, M), np.nan)
    if pos == 0 or neg == 0:
        return out
    flat = S.reshape(n, L * M)
    valid = ~np.isnan(flat).all(axis=0)
    F = flat[:, valid]
    order = F.argsort(axis=0).argsort(axis=0) + 1  # ранги 1..n
    rs = order[y].sum(axis=0)
    auc = (rs - pos * (pos + 1) / 2) / (pos * neg)
    out.reshape(L * M)[valid] = auc
    return out


def bootstrap_ci(S, y, B, rng):
    n = len(y)
    boots = np.empty((B, S.shape[1], S.shape[2]))
    for b in range(B):
        idx = rng.integers(0, n, n)
        boots[b] = auroc_all(S[idx], y[idx])
    lo = np.nanpercentile(boots, 2.5, axis=0)
    hi = np.nanpercentile(boots, 97.5, axis=0)
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT.parent / "code" / "results"),
                    help="папка с сырыми *_steps.csv")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("-B", type=int, default=1000, help="число ресэмплов")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    res, out_dir = Path(args.data_dir), Path(args.out_dir)
    rng = np.random.default_rng(args.seed)

    rows = []
    curves = {}  # (task, tag) -> dict с rel и массивами
    for task, loader in [("triviaqa", load_triviaqa), ("gsm8k", load_gsm8k)]:
        for tag, name in MODELS:
            print(f"{task} / {tag}: загрузка...")
            df = loader(res, tag)
            S, y, layers, rel = to_arrays(df)
            point = auroc_all(S, y)
            lo, hi = bootstrap_ci(S, y, args.B, rng)
            curves[(task, tag)] = {"rel": rel, "point": point, "lo": lo, "hi": hi}
            for j, layer in enumerate(layers):
                for k, m in enumerate(METRICS):
                    rows.append({"task": task, "model": tag, "layer": layer,
                                 "rel_depth": rel[j], "metric": m,
                                 "auroc": point[j, k], "ci_lo": lo[j, k],
                                 "ci_hi": hi[j, k]})
            print(f"  n={len(y)}, acc={y.mean():.0%}, бутстрэп x{args.B} готов")

    ci = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    ci.to_csv(out_dir / "auroc_compare_ci.csv", index=False)
    print("сохранено:", out_dir / "auroc_compare_ci.csv")

    # график: те же 2x5, что fig_compare_auroc.png, с полосами CI
    fig, axes = plt.subplots(2, 5, figsize=(19, 7), sharex=True)
    for r, task in enumerate(["triviaqa", "gsm8k"]):
        for c, m in enumerate(METRICS):
            ax = axes[r][c]
            k = METRICS.index(m)
            for tag, name in MODELS:
                d = curves[(task, tag)]
                line, = ax.plot(d["rel"], d["point"][:, k], marker=".", ms=3,
                                label=name)
                ax.fill_between(d["rel"], d["lo"][:, k], d["hi"][:, k],
                                alpha=0.15, color=line.get_color())
            ax.axhline(0.5, color="gray", ls="--", lw=0.7)
            ax.set_ylim(0.3, 0.95)
            if r == 0:
                ax.set_title(m, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{task}\nAUROC", fontsize=10)
            if r == 1:
                ax.set_xlabel("относительная глубина", fontsize=9)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"AUROC по глубине с 95% бутстрэп-интервалами (B={args.B}): "
                 "3 модели x 2 задачи")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_compare_auroc_ci.png", dpi=150)
    print("сохранено:", out_dir / "fig_compare_auroc_ci.png")


if __name__ == "__main__":
    main()
