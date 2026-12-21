"""
Превью AUROC «метрика на слое предсказывает верность финального ответа»
по свежим CSV прогона — без бутстрэпа (полный анализ: auroc_bootstrap.py).

Для gsm8k-подобных файлов агрегация — среднее метрик по последним 20
шагам генерации; для triviaqa-подобных — первый токен (как в основном
анализе). Работает по любому префиксу: main (основной прогон), 4bit,
direct, val.

Вход:  <data-dir>/<prefix>_{triviaqa,gsm8k}_{tag}_{steps,examples}.csv
Выход: <out-dir>/auroc_{kind}_{tag}_preview.{csv,png} + таблица в stdout
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRIC_COLS = ["entropy", "max_prob", "softmax_margin",
               "agreement_with_final", "saturation_consecutive"]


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


def preview(data_dir: Path, out_dir: Path, kind: str, tag: str,
            prefix: str) -> pd.DataFrame | None:
    st_f = data_dir / f"{prefix}_{kind}_{tag}_steps.csv"
    ex_f = data_dir / f"{prefix}_{kind}_{tag}_examples.csv"
    if not st_f.exists():
        return None
    st = pd.read_csv(st_f)
    ex = pd.read_csv(ex_f)
    if kind == "gsm8k":  # среднее последних 20 шагов (решение из дневника)
        st = st[st.step > st.groupby("example_id").step.transform("max") - 20]
    else:  # первый токен, как в основном анализе
        st = st[st.step == 0]
    agg = st.groupby(["example_id", "layer", "rel_depth"], as_index=False)[METRIC_COLS].mean()
    agg = agg.merge(ex[["example_id", "label"]], on="example_id")
    rows = []
    for layer, g in agg.groupby("layer"):
        row = {"layer": layer, "rel_depth": g.rel_depth.iloc[0]}
        for m in METRIC_COLS:
            row[m] = auroc(g[m], g.label)
        rows.append(row)
    au = pd.DataFrame(rows)
    suffix = "" if prefix == "main" else f" ({prefix})"
    au.to_csv(out_dir / f"auroc_{kind}_{tag}_preview.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in METRIC_COLS:
        ax.plot(au.rel_depth, au[m], marker=".", ms=4, label=m)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("rel_depth")
    ax.set_ylabel("AUROC")
    ax.set_title(f"{kind} / {tag}{suffix} (превью, acc={ex.label.mean():.0%})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"auroc_{kind}_{tag}_preview.png", dpi=150)
    plt.close(fig)
    return au


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="main")
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag in args.tags:
        for kind in ["triviaqa", "gsm8k"]:
            au = preview(data_dir, out_dir, kind, tag, args.prefix)
            if au is None:
                continue
            best = au[METRIC_COLS].max()
            top = best.idxmax()
            print(f"{tag} {kind}: лучшая метрика {top} "
                  f"AUROC_max={best[top]:.3f} "
                  f"(rel_depth {au.loc[au[top].idxmax(), 'rel_depth']:.2f})")
    print("превью AUROC сохранены в", out_dir)


if __name__ == "__main__":
    main()
