"""
Utility-анализ: предсказывает ли внутренний сигнал ПОЛЬЗУ дополнительных
вычислений, а не просто ошибку жадного ответа.

Классы примеров (жадный ответ -> majority vote k=16):
  stable   1->1  (вычисления не нужны)
  saved    0->1  (вычисления полезны — пример спасаем)
  hopeless 0->0  (вычисления бесполезны — ошибка устойчива)
  harmed   1->0  (вычисления вредны — голосование дестабилизирует)

Что считается:
1. Распределение классов по моделям.
2. OOF AUROC пробы на трёх целях: correctness (baseline), saved-vs-hopeless
   среди жадно-неверных, change (saved+harmed) против остальных.
3. Spearman rho(скор пробы, benefit) — сравнение со слабыми корреляциями
   ACTSC (0.06-0.30) из литературы.
4. Политики роутинга на SC(k=16): гейт по P(correct), по utility-скору
   (1-p_correct)*p_saved, идеальный utility-гейт; кривые точность-цена.

Всё на существующих данных, без GPU.
Вход:  gsm8k_samples16_<tag>.csv + main_gsm8k<tag>_{steps,examples}.csv
Выход: utility_classes.csv, utility_probe.csv, utility_policy.csv,
       fig_utility_policy.png в --out-dir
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
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe_classifier import auroc, build_features, load_run
from src.evaluation import extract_final_number

TAGS = {"qwen3b": "", "qwen7b": "_qwen7b", "mistral7b": "_mistral7b"}


def oof_proba(X, y, seed=0):
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]


def vote(nums):
    votes = [n for n in nums if n is not None and not np.isnan(n)]
    if not votes:
        return None
    return Counter(votes).most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    class_rows, probe_rows, policy_rows = [], [], []
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)

    for ax, (model, tag) in zip(axes, TAGS.items()):
        steps, labels = load_run(data_dir, "gsm8k", tag)
        X, y, _, _ = build_features(steps, labels, "gsm8k")
        ids = np.sort(steps.example_id.unique())

        smp = pd.read_csv(data_dir / f"gsm8k_samples16_{model}.csv")
        smp["num"] = smp.prediction.map(
            lambda t: extract_final_number(t) if isinstance(t, str) else None)
        ref = smp.groupby("example_id").reference.first().map(
            lambda t: extract_final_number(t.split("####")[-1]))
        K = int(smp.sample_idx.max()) + 1
        nums16 = smp.groupby("example_id").num.apply(
            lambda s: s.to_numpy(dtype=float)).to_dict()
        nums8 = {i: v[:8] for i, v in nums16.items()}

        df = pd.DataFrame({"example_id": ids, "greedy": y.astype(bool)})
        df["sc16"] = [vote(nums16[i]) == ref[i] for i in ids]
        df["sc8"] = [vote(nums8[i]) == ref[i] for i in ids]

        def cls(row, col):
            if row.greedy and row[col]:
                return "stable"
            if not row.greedy and row[col]:
                return "saved"
            if not row.greedy and not row[col]:
                return "hopeless"
            return "harmed"

        df["class16"] = df.apply(cls, axis=1, col="sc16")
        df["class8"] = df.apply(cls, axis=1, col="sc8")
        df["benefit16"] = df.sc16.astype(int) - df.greedy.astype(int)

        # --- пробы на трёх целях (OOF) ---
        df["p_correct"] = oof_proba(X, y)
        wrong = ~df.greedy
        n_saved = int((df.class16 == "saved").sum())
        if n_saved >= 10 and (wrong.sum() - n_saved) >= 10:
            df.loc[wrong, "p_saved"] = oof_proba(X[wrong.to_numpy()],
                                                 (df.class16 == "saved")[wrong].to_numpy())
            au_saved = auroc(df.loc[wrong, "p_saved"], df.loc[wrong, "class16"] == "saved")
            # лучший одиночный признак для сравнения
            base_saved = max(auroc(X[wrong.to_numpy(), j],
                                   (df.class16 == "saved")[wrong].to_numpy())
                             for j in range(X.shape[1]))
        else:
            df["p_saved"] = np.nan
            au_saved = base_saved = float("nan")
        df["utility"] = (1 - df.p_correct) * df.p_saved.fillna(0.5)

        au_corr = auroc(df.p_correct, df.greedy)
        changed = df.class16.isin(["saved", "harmed"])
        au_change = auroc(df.p_correct, changed)
        rho, rho_p = spearmanr(df.p_correct, df.benefit16)

        probe_rows.append({"model": model, "n": len(df), "n_wrong": int(wrong.sum()),
                           "n_saved": n_saved,
                           "auroc_correctness": au_corr,
                           "auroc_saved_vs_hopeless": au_saved,
                           "best_single_saved": base_saved,
                           "auroc_change": au_change,
                           "spearman_probe_benefit": rho, "spearman_p": rho_p})
        print(f"{model:9s} классы k=16: {df.class16.value_counts().to_dict()} | "
              f"AUROC corr {au_corr:.3f}, saved {au_saved:.3f} (n={int(wrong.sum())}), "
              f"rho(benefit) {rho:+.3f} (p={rho_p:.1e})")

        for c, n in df.class16.value_counts().items():
            class_rows.append({"model": model, "k": 16, "class": c, "n": n,
                               "share": n / len(df)})
        for c, n in df.class8.value_counts().items():
            class_rows.append({"model": model, "k": 8, "class": c, "n": n,
                               "share": n / len(df)})

        # --- политики роутинга ---
        greedy_acc = df.greedy.mean()
        for k_line in range(2, K + 1, 2):
            accs = []
            rng = np.random.default_rng(0)
            for _ in range(50):
                accs.append(np.mean([vote(rng.choice(nums16[i], size=k_line,
                                                     replace=False)) == ref[i]
                                     for i in ids]))
            policy_rows.append({"model": model, "gate": "uniform", "cost": k_line,
                                "acc": np.mean(accs)})
        gates = {"P(correct)": df.p_correct.to_numpy(),
                 "utility": -df.utility.to_numpy(),  # минус: неуверенные -> SC
                 "oracle-utility": (~(df.class16 == "saved")).astype(float).to_numpy()}
        for name, score in gates.items():
            for theta in np.quantile(score, np.linspace(0, 1, 21)):
                gate_in = score < theta
                acc = np.mean([g if not inn else s
                               for g, s, inn in zip(df.greedy, df.sc16, gate_in)])
                cost = float((~gate_in).sum() + gate_in.sum() * K) / len(df)
                policy_rows.append({"model": model, "gate": name, "cost": cost,
                                    "acc": acc, "frac_voted": gate_in.mean()})

        pol = pd.DataFrame([r for r in policy_rows if r["model"] == model])
        uni = pol[pol.gate == "uniform"]
        ax.plot(uni.cost, uni.acc, "s--", color="gray", ms=4, label="uniform SC")
        for name, c in [("P(correct)", "tab:blue"), ("utility", "tab:orange"),
                        ("oracle-utility", "tab:green")]:
            d = pol[pol.gate == name].sort_values("cost")
            ax.plot(d.cost, d.acc, ".-", color=c, ms=4, label=name)
        ax.plot([1], [greedy_acc], "k*", ms=12)
        ax.set_title(f"{model} (saved={n_saved}, harmed={(df.class16 == 'harmed').sum()})")
        ax.set_xlabel("средняя цена (генераций)")
        if model == "qwen3b":
            ax.set_ylabel("accuracy GSM8K")
            ax.legend(fontsize=8)

    fig.suptitle("Роутинг на SC(k=16): гейт по ошибке vs по пользе вычислений")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_utility_policy.png", dpi=150)

    pd.DataFrame(class_rows).to_csv(out_dir / "utility_classes.csv", index=False)
    pd.DataFrame(probe_rows).to_csv(out_dir / "utility_probe.csv", index=False)
    pd.DataFrame(policy_rows).to_csv(out_dir / "utility_policy.csv", index=False)
    print("сохранено:", out_dir / "utility_classes.csv, utility_probe.csv, "
          "utility_policy.csv, fig_utility_policy.png")


if __name__ == "__main__":
    main()
