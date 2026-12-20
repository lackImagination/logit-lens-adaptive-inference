"""
Трансфер пробы между моделями: обучение на одной модели, тест на другой.

Признаки выравниваются по относительной глубине (бины rel_depth), т.к.
число слоёв у моделей разное. Сравнение: трансферный AUROC против
внутримодельного OOF AUROC той же целевой модели.

Вход:  main_gsm8k<tag>_{steps,examples}.csv в --data-dir
Выход: transfer_probe.csv, fig_transfer_probe.png в --out-dir
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_classifier import METRICS, N_LAST, auroc, load_run

TAGS = {"qwen3b": "", "qwen7b": "_qwen7b", "mistral7b": "_mistral7b"}
N_BINS = 10


def binned_features(data_dir, tag):
    """Признаки (метрика, бин относительной глубины) — одинаковые для всех моделей."""
    steps, labels = load_run(data_dir, "gsm8k", tag)
    use = steps.groupby("example_id").tail(N_LAST)
    use = use.assign(depth_bin=(use.rel_depth * N_BINS).clip(0, N_BINS - 1).astype(int))
    agg = use.groupby(["example_id", "depth_bin"])[METRICS].mean().reset_index()
    X = agg.pivot(index="example_id", columns="depth_bin", values=METRICS)
    X.columns = [f"{m}@b{b}" for m, b in X.columns]
    # полный набор колонок, даже если какого-то бина нет
    full = pd.Index([f"{m}@b{b}" for m in METRICS for b in range(N_BINS)])
    X = X.reindex(columns=full)
    y = labels[X.index].astype(bool).to_numpy()
    return X.to_numpy(), y


def fit_scores(X_tr, y_tr, X_te):
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    pipe.fit(X_tr, y_tr)
    return pipe.predict_proba(X_te)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    data = {}
    for name, tag in TAGS.items():
        X, y = binned_features(data_dir, tag)
        data[name] = (X, y)
        print(f"{name}: n={len(y)}, жадный={y.mean():.1%}")

    rows = []
    names = list(TAGS)
    M = pd.DataFrame(index=names, columns=names, dtype=float)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr in names:
        for te in names:
            X_tr, y_tr = data[tr]
            X_te, y_te = data[te]
            if tr == te:
                pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                     StandardScaler(),
                                     LogisticRegression(C=1.0, max_iter=5000))
                s = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
            else:
                s = fit_scores(X_tr, y_tr, X_te)
            a = auroc(s, y_te)
            M.loc[tr, te] = a
            rows.append({"train": tr, "test": te, "auroc": a})
            print(f"train={tr} -> test={te}: AUROC={a:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "transfer_probe.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(M.to_numpy(dtype=float), cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(names)), names, rotation=20)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("тест")
    ax.set_ylabel("обучение")
    ax.set_title("Трансфер пробы между моделями (AUROC, GSM8K)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white", fontsize=10)
    fig.colorbar(im, label="AUROC")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_transfer_probe.png", dpi=150)
    print("сохранено:", out_dir / "transfer_probe.csv")


if __name__ == "__main__":
    main()
