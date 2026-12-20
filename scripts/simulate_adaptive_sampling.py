"""
Симуляция адаптивного сэмплирования (self-consistency с проба-гейтом).

Проба на метриках жадного прогона даёт скор уверенности; уверенные примеры
остаются жадными (1 генерация), неуверенные получают k путей с majority
vote по извлечённым числам. Кривая «точность vs средняя цена в генерациях»
сравнивается с равномерным self-consistency и с идеальным (oracle) гейтом.
Скоры пробы — out-of-fold (5-fold), без утечки.

Вход:  gsm8k_samples_<tag>.csv + main_gsm8k<tag>_{steps,examples}.csv
Выход: adaptive_sampling_<tag>.csv, fig_adaptive_sampling_<tag>.png
"""

import argparse
import sys
from collections import Counter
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

from probe_classifier import METRICS, N_LAST, build_features, load_run
from src.evaluation import extract_final_number

TAGS = {"qwen3b": "", "qwen7b": "_qwen7b", "mistral7b": "_mistral7b"}


def probe_scores(data_dir, tag):
    """Out-of-fold вероятность «ответ верен» для каждого примера."""
    steps, labels = load_run(data_dir, "gsm8k", tag)
    X, y, _, _ = build_features(steps, labels, "gsm8k")
    ids = np.sort(steps.example_id.unique())  # порядок pivot в build_features
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return pd.DataFrame({"example_id": ids, "probe": p, "greedy_correct": y})


def voted_correct(nums, ref, rng=None, k=None):
    """Majority vote по извлечённым числам k сэмплов; None не голосуют."""
    if k is not None:
        nums = rng.choice(nums, size=k, replace=False)
    votes = [n for n in nums if n is not None and not np.isnan(n)]
    if not votes:
        return False
    return Counter(votes).most_common(1)[0][0] == ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--tag", default="qwen7b")
    ap.add_argument("--samples-prefix", default="gsm8k_samples_",
                    help="префикс файла сэмплов: <prefix><tag>.csv (k=16: gsm8k_samples16_)")
    ap.add_argument("--out-suffix", default="", help="суффикс имён выходных файлов (напр. _k16)")
    ap.add_argument("--B", type=int, default=200, help="ресэмплов подвыборки k из K")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    tag = TAGS[args.tag]

    sc = probe_scores(data_dir, tag)
    print(f"проба: n={len(sc)}, AUROC(OOF) = "
          f"{__import__('probe_classifier').auroc(sc.probe, sc.greedy_correct):.3f}")

    smp = pd.read_csv(data_dir / f"{args.samples_prefix}{args.tag}.csv")
    K = int(smp.groupby("example_id").sample_idx.max().iloc[0]) + 1
    # число каждого сэмпла и эталон
    smp["num"] = smp.prediction.map(
        lambda t: extract_final_number(t) if isinstance(t, str) else None)
    ref = smp.groupby("example_id").reference.first().map(
        lambda t: extract_final_number(t.split("####")[-1]))
    nums = smp.groupby("example_id").num.apply(
        lambda s: s.to_numpy(dtype=float)).to_dict()

    sc = sc.set_index("example_id").loc[sorted(nums)].reset_index()
    greedy_acc = sc.greedy_correct.mean()
    print(f"жадный baseline: acc={greedy_acc:.1%}, цена=1 | K={K} путей")

    rng = np.random.default_rng(0)
    rows = []
    # равномерный self-consistency: всем k путей
    for k in range(2, K + 1):
        accs = [np.mean([voted_correct(nums[i], ref[i], rng, k) for i in sc.example_id])
                for _ in range(args.B)] if k < K else \
               [np.mean([voted_correct(nums[i], ref[i]) for i in sc.example_id])]
        rows.append({"gate": f"uniform k={k}", "cost": k,
                     "acc_mean": np.mean(accs), "acc_std": np.std(accs)})
        print(f"uniform k={k}: acc={np.mean(accs):.1%}±{np.std(accs):.2%}, цена={k}")

    # адаптивный гейт по пробе: уверенные -> жадный (цена 1), остальным k=K
    for name, score in [("probe", sc.probe),
                        ("oracle", sc.greedy_correct.astype(float))]:
        for theta in np.quantile(sc.probe, np.linspace(0, 1, 21)):
            gate_in = score < theta  # неуверенные -> голосование
            acc = np.mean([
                g if not inn else voted_correct(nums[i], ref[i])
                for i, g, inn in zip(sc.example_id, sc.greedy_correct, gate_in)])
            cost = float((~gate_in).sum() * 1 + gate_in.sum() * K) / len(sc)
            rows.append({"gate": f"{name} k={K}", "cost": cost,
                         "acc_mean": acc, "acc_std": np.nan,
                         "theta": theta, "frac_voted": gate_in.mean()})

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / f"adaptive_sampling_{args.tag}{args.out_suffix}.csv", index=False)
    print("сохранено:", out_dir / f"adaptive_sampling_{args.tag}{args.out_suffix}.csv")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    uni = res[res.gate.str.startswith("uniform")]
    ax.errorbar(uni.cost, uni.acc_mean, yerr=uni.acc_std, fmt="s--",
                color="gray", capsize=3, label="равномерный self-consistency")
    for name, c in [("probe", "tab:blue"), ("oracle", "tab:green")]:
        d = res[res.gate == f"{name} k={K}"].sort_values("cost")
        ax.plot(d.cost, d.acc_mean, ".-", color=c,
                label=f"адаптивный гейт ({'проба' if name == 'probe' else 'идеальный'})")
    ax.plot([1], [greedy_acc], "k*", ms=14, label=f"жадный ({greedy_acc:.0%})")
    ax.set_xlabel(f"средняя цена на пример (генераций, K={K})")
    ax.set_ylabel("accuracy на GSM8K")
    ax.set_title(f"Адаптивное сэмплирование ({args.tag}): точность vs цена")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_adaptive_sampling_{args.tag}{args.out_suffix}.png", dpi=150)
    print("сохранено:", out_dir / f"fig_adaptive_sampling_{args.tag}{args.out_suffix}.png")


if __name__ == "__main__":
    main()
