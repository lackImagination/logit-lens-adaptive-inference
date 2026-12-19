"""
Проба-классификатор: предсказание верности ответа по набору метрик
неопределённости (все слои сразу), в сравнении с лучшей одиночной метрикой.

GSM8K — признаки: среднее метрик по последним 20 шагам на каждом слое.
TriviaQA — первый токен (как в основном анализе).
Модель: логистическая регрессия (L2) + градиентный бустинг;
оценка — стратифицированная K-fold CV (повторная), AUROC.

Вход:  --data-dir с main_*_{steps,examples}.csv
Выход: probe_results.csv, fig_probe_importance.png в --out-dir
"""

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

METRICS = [
    "entropy",
    "max_prob",
    "softmax_margin",
    "agreement_with_final",
    "saturation_consecutive",
]
MODELS = {"qwen3b": "", "qwen7b": "_qwen7b", "mistral7b": "_mistral7b"}
N_LAST = 20


def auroc(scores, labels):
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
    if task == "triviaqa" and tag == "":
        df = pd.read_csv(data_dir / "main_triviaqa.csv")
        steps = df[["example_id", "step", "layer", "rel_depth"] + METRICS]
        labels = df.groupby("example_id").em_contains.first()
        return steps, labels
    steps = pd.read_csv(data_dir / f"main_{task}{tag}_steps.csv")
    ex = pd.read_csv(data_dir / f"main_{task}{tag}_examples.csv")
    col = "correct" if "correct" in ex.columns else "label"
    return steps, ex.set_index("example_id")[col]


def build_features(steps, labels, task):
    """Признак = (метрика, слой): n примеров x (5 * L), плюс глубина слоя."""
    if task == "gsm8k":
        use = steps.groupby("example_id").tail(N_LAST)
        agg = use.groupby(["example_id", "layer", "rel_depth"])[METRICS].mean().reset_index()
    else:
        agg = steps[steps.step == 0].copy()
    X = agg.pivot(index="example_id", columns="layer", values=METRICS)
    X.columns = [f"{m}@l{l}" for m, l in X.columns]
    layers = agg.groupby("layer").rel_depth.first()
    y = labels[X.index].astype(bool).to_numpy()
    return X.to_numpy(), y, list(X.columns), layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    rows, importances = [], {}
    for model, tag in MODELS.items():
        for task in ["gsm8k", "triviaqa"]:
            steps, labels = load_run(data_dir, task, tag)
            X, y, cols, layers = build_features(steps, labels, task)

            # базовая линия: лучший одиночный признак на всей выборке
            base = max(auroc(X[:, j], y) for j in range(X.shape[1]))

            lr = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            hgb = HistGradientBoostingClassifier(max_iter=200, random_state=0)
            s_lr = cross_val_score(lr, X, y, cv=cv, scoring="roc_auc")
            s_hgb = cross_val_score(hgb, X, y, cv=cv, scoring="roc_auc")

            # важность признаков: |coef| логрега на всех данных, по слоям
            lr.fit(X, y)
            coef = pd.Series(np.abs(lr.named_steps["logisticregression"].coef_[0]), index=cols)
            per_layer = coef.groupby([c.split("@l")[1] for c in cols]).sum()
            per_layer.index = per_layer.index.astype(int)
            importances[(model, task)] = per_layer.reindex(layers.index).fillna(0).to_numpy()

            rows.append({
                "model": model, "task": task, "n": len(y), "acc": y.mean(),
                "n_features": X.shape[1],
                "best_single_auroc": base,
                "logreg_auroc_mean": s_lr.mean(), "logreg_auroc_std": s_lr.std(),
                "hgb_auroc_mean": s_hgb.mean(), "hgb_auroc_std": s_hgb.std(),
            })
            print(f"{model:9s} {task:8s} n={len(y)} одиночный max {base:.3f} | "
                  f"logreg {s_lr.mean():.3f}±{s_lr.std():.3f} | hgb {s_hgb.mean():.3f}±{s_hgb.std():.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "probe_results.csv", index=False)
    print("сохранено:", out_dir / "probe_results.csv")

    # важность слоёв (логрег): какие глубины несут сигнал
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for j, model in enumerate(MODELS):
        for i, task in enumerate(["gsm8k", "triviaqa"]):
            ax = axes[i][j]
            imp = importances[(model, task)]
            depth = np.linspace(0, 1, len(imp))
            ax.bar(depth, imp / imp.max(), width=0.8 / len(imp))
            ax.set_title(f"{model}, {task}")
            if i == 1:
                ax.set_xlabel("относительная глубина")
            if j == 0:
                ax.set_ylabel("важность (норм.)")
    fig.suptitle("Важность слоёв в пробе-классификаторе (|коэффициент| логрегрессии)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_probe_importance.png", dpi=150)
    print("сохранено:", out_dir / "fig_probe_importance.png")


if __name__ == "__main__":
    main()
