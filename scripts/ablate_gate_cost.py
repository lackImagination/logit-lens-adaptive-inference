"""
Абляция цены гейта адаптивного сэмплирования.

Сравниваются варианты гейта разной вычислительной цены:
- полная проба (все метрики x все слои, требует линзу на всех слоях);
- проба только по финальному слою (метрики логитов, линза не нужна);
- проба по «бесплатным» метрикам финального слоя (entropy, max_prob, margin);
- сырые одиночные метрики без классификатора (agreement, saturation).
Отдельно: чувствительность к k (4 против 8 путей голосования).

Вход:  gsm8k_samples_<tag>.csv + main_gsm8k<tag>_{steps,examples}.csv
Выход: ablate_gate_<tag>.csv, fig_ablate_gate_<tag>.png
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe_classifier import build_features, load_run
from simulate_adaptive_sampling import TAGS, voted_correct
from src.evaluation import extract_final_number

FREE_METRICS = ["entropy", "max_prob", "softmax_margin"]


def oof_scores(X, y):
    """Out-of-fold вероятность «ответ верен» (логрег, 5-fold)."""
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]


def gate_curve(score, greedy, nums, ref, k, rng, B):
    """Точность/цена по сетке порогов: неуверенные -> голосование по k путям."""
    rows = []
    for theta in np.quantile(score, np.linspace(0, 1, 21)):
        gate_in = score < theta
        accs = []
        for _ in range(B if k < len(next(iter(nums.values()))) else 1):
            acc = np.mean([
                g if not inn else voted_correct(nums[i], ref[i], rng, k)
                for i, g, inn in zip(greedy.index, greedy, gate_in)])
            accs.append(acc)
        cost = float((~gate_in).sum() * 1 + gate_in.sum() * k) / len(greedy)
        rows.append({"cost": cost, "acc": np.mean(accs)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--tag", default="qwen7b")
    ap.add_argument("--samples-prefix", default="gsm8k_samples_",
                    help="префикс файла сэмплов: <prefix><tag>.csv (k=16: gsm8k_samples16_)")
    ap.add_argument("--out-suffix", default="", help="суффикс имён выходных файлов (напр. _k16)")
    ap.add_argument("--B", type=int, default=100)
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    tag = TAGS[args.tag]

    steps, labels = load_run(data_dir, "gsm8k", tag)
    X, y, names, layers = build_features(steps, labels, "gsm8k")
    X = pd.DataFrame(X, index=np.sort(steps.example_id.unique()), columns=names)
    last = max(layers.index)
    col = lambda m, l=last: f"{m}@l{l}"

    smp = pd.read_csv(data_dir / f"{args.samples_prefix}{args.tag}.csv")
    K = int(smp.groupby("example_id").sample_idx.max().iloc[0]) + 1
    smp["num"] = smp.prediction.map(
        lambda t: extract_final_number(t) if isinstance(t, str) else None)
    ref = smp.groupby("example_id").reference.first().map(
        lambda t: extract_final_number(t.split("####")[-1]))
    nums = smp.groupby("example_id").num.apply(
        lambda s: s.to_numpy(dtype=float)).to_dict()

    keep = X.index.isin(nums)
    X, y = X[keep], y[keep]
    greedy = pd.Series(y, index=X.index)
    print(f"{args.tag}: n={len(X)}, жадный={greedy.mean():.1%}, K={K}")

    # agreement@fin вырожден (финальный слой всегда совпадает с финалом),
    # поэтому сырую метрику берём на глубине 0.75
    l75 = layers.sub(0.75).abs().idxmin()

    variants = {
        "проба (все слои)": oof_scores(X.to_numpy(), y),
        "проба (финальный слой)": oof_scores(
            X[[c for c in X.columns if c.endswith(f"@l{last}")]].to_numpy(), y),
        "проба (бесплатные метрики)": oof_scores(
            X[[col(m) for m in FREE_METRICS]].to_numpy(), y),
        f"сырой agreement@0.75": X[f"agreement_with_final@l{l75}"].to_numpy(),
        "сырая saturation@fin": X[col("saturation_consecutive")].to_numpy(),
    }

    rng = np.random.default_rng(0)
    out = []
    curves = {}
    for name, score in variants.items():
        d = gate_curve(np.asarray(score), greedy, nums, ref, K, rng, args.B)
        curves[name] = d
        best = d.loc[d.acc.idxmax()]
        cheap = d[d.acc >= d.acc.max() - 0.005].cost.min()
        print(f"{name}: max acc={best.acc:.1%} при цене {best.cost:.2f} | "
              f"цена при acc≥max-0.5%: {cheap:.2f}")
        out.append({"gate": name, "acc_max": best.acc, "cost_at_max": best.cost,
                    "cost_at_max_minus_0.5": cheap})

    # чувствительность к k для полной пробы
    for k in (4, K):
        d = gate_curve(np.asarray(variants["проба (все слои)"]), greedy, nums, ref,
                       k, rng, args.B)
        curves[f"проба, k={k}"] = d
        best = d.loc[d.acc.idxmax()]
        print(f"проба, k={k}: max acc={best.acc:.1%} при цене {best.cost:.2f}")
        out.append({"gate": f"проба, k={k}", "acc_max": best.acc,
                    "cost_at_max": best.cost, "cost_at_max_minus_0.5": np.nan})

    res = pd.DataFrame(out)
    res.to_csv(out_dir / f"ablate_gate_{args.tag}{args.out_suffix}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    styles = {"проба (все слои)": ("tab:blue", "o-"),
              "проба (финальный слой)": ("tab:cyan", "s-"),
              "проба (бесплатные метрики)": ("tab:green", "^-"),
              "сырой agreement@0.75": ("tab:orange", "x--"),
              "сырая saturation@fin": ("tab:red", "d--"),
              "проба, k=4": ("tab:purple", "v:"),
              f"проба, k={K}": ("tab:blue", "o-")}
    for name, d in curves.items():
        c, fmt = styles.get(name, ("gray", ".-"))
        d = d.sort_values("cost")
        ax.plot(d.cost, d.acc, fmt, color=c, ms=4, lw=1.2, label=name)
    ax.plot([1], [greedy.mean()], "k*", ms=14, label=f"жадный ({greedy.mean():.0%})")
    ax.set_xlabel(f"средняя цена на пример (генераций, K={K})")
    ax.set_ylabel("accuracy на GSM8K")
    ax.set_title(f"Абляция цены гейта ({args.tag})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_ablate_gate_{args.tag}{args.out_suffix}.png", dpi=150)
    print("сохранено:", out_dir / f"ablate_gate_{args.tag}{args.out_suffix}.csv")


if __name__ == "__main__":
    main()
