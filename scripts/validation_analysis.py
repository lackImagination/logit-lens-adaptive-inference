"""
Чистая валидация и direct-vs-CoT.

1. ВАЛИДАЦИЯ: проба обучается на старых 100 примерах GSM8K (qwen7b),
   порог гибридной политики (проба+ASC, m=1) выбирается на них же
   (минимум цены при точности >= uniform k=16). Затем ОДИН тест на новых
   100 примерах (индексы 100-199): AUROC пробы, accuracy и цена политики,
   парные бутстрэп-ДИ разницы с uniform k=16.

2. DIRECT vs CoT: на одних и тех же 100 основных примерах сравниваются
   жадный прогон с CoT (main_gsm8k) и прямой короткий ответ (direct_gsm8k).
   Контроль гипотезы «сигнал — про ошибку процесса, а не знания»:
   accuracy, AUROC пробы (OOF), AUROC лучшей одиночной метрики.

Вход:  code/results/{main,val,direct}_gsm8k*
Выход: validation_results.csv, direct_vs_cot.csv в --out-dir
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe_classifier import METRICS, N_LAST, auroc, build_features, load_run
from gate_cost_analysis import asc_run, lens_price, vote
from src.evaluation import extract_final_number

K = 16


def make_probe(X, y):
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    return pipe.fit(X, y)


def load_any(data_dir, prefix, tag=""):
    steps = pd.read_csv(data_dir / f"{prefix}{tag}_steps.csv")
    ex = pd.read_csv(data_dir / f"{prefix}{tag}_examples.csv")
    col = "correct" if "correct" in ex.columns else "label"
    return steps, ex.set_index("example_id")[col]


def load_samples(data_dir, name):
    smp = pd.read_csv(data_dir / name)
    smp["num"] = smp.prediction.map(
        lambda t: extract_final_number(t) if isinstance(t, str) else None)
    ref = smp.groupby("example_id").reference.first().map(
        lambda t: extract_final_number(t.split("####")[-1]))
    nums = smp.groupby("example_id").num.apply(
        lambda s: s.to_numpy(dtype=float)).to_dict()
    toks = smp.groupby("example_id").apply(
        lambda g: g.sort_values("sample_idx").n_tokens.to_numpy(),
        include_groups=False).to_dict()
    return nums, ref, toks


def hybrid_eval(score, theta, y, nums, ref, toks, gtok, ids, gate_cost, rng, B=50):
    """Гибрид проба+ASC при фиксированном пороге: acc и цена (токен-экв).
    Непроголосовавшие платят жадную генерацию, проголосовавшие — ASC-токены
    (один из путей считается жадным, как в основном учёте)."""
    gate_in = score < theta
    accs, costs = [], []
    for _ in range(B):
        a, c = [], []
        for j, i in enumerate(ids):
            if not gate_in[j]:
                a.append(y[j]); c.append(gtok[j])
            else:
                order = rng.permutation(len(nums[i]))
                lead, used = asc_run(nums[i], order, 1, len(nums[i]))
                a.append(lead == ref[i])
                c.append(toks[i][order[:used]].sum())
        accs.append(np.mean(a)); costs.append(np.mean(c))
    return float(np.mean(accs)), float(np.mean(costs) + gate_cost), gate_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    rng = np.random.default_rng(0)
    rows = []

    # ---------- 1. Чистая валидация (qwen7b) ----------
    steps_tr, y_tr_s = load_run(data_dir, "gsm8k", "_qwen7b")
    X_tr, y_tr, _, _ = build_features(steps_tr, y_tr_s, "gsm8k")
    steps_va, y_va_s = load_any(data_dir, "val_gsm8k", "_qwen7b")
    X_va, y_va, _, _ = build_features(steps_va, y_va_s, "gsm8k")
    X_va = np.nan_to_num(X_va, nan=np.nanmedian(X_tr))  # на всякий случай
    ids_va = np.sort(steps_va.example_id.unique())

    probe = make_probe(X_tr, y_tr)
    p_va = probe.predict_proba(X_va)[:, 1]
    au_tr = auroc(cross_val_predict(
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                      StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
        X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=0),
        method="predict_proba")[:, 1], y_tr)
    au_va = auroc(p_va, y_va)
    print(f"ВАЛИДАЦИЯ: AUROC пробы train(OOF)={au_tr:.3f} -> val={au_va:.3f} | "
          f"жадный acc: train={y_tr.mean():.1%}, val={y_va.mean():.1%}")

    # фиксируем порог на СТАРЫХ данных
    nums_tr, ref_tr, toks_tr = load_samples(data_dir, "gsm8k_samples16_qwen7b.csv")
    ids_tr = np.sort(steps_tr.example_id.unique())
    ex_tr = pd.read_csv(data_dir / "main_gsm8k_qwen7b_examples.csv")
    gtok_tr = ex_tr.set_index("example_id").n_tokens[ids_tr].to_numpy()
    gate_cost = N_LAST * lens_price(data_dir, "qwen7b")
    sc16_tr = np.array([vote(nums_tr[i]) == ref_tr[i] for i in ids_tr])
    p_tr = probe.predict_proba(X_tr)[:, 1]
    u16_tr_acc = sc16_tr.mean()
    best = None
    for theta in np.quantile(p_tr, np.linspace(0, 1, 41)):
        acc, cost, _ = hybrid_eval(p_tr, theta, y_tr, nums_tr, ref_tr, toks_tr,
                                   gtok_tr, ids_tr, gate_cost, rng, B=20)
        if acc >= u16_tr_acc - 0.005 and (best is None or cost < best[1]):
            best = (theta, cost, acc)
    theta_star, cost_tr, acc_tr = best
    print(f"порог зафиксирован на train: theta={theta_star:.3f}, "
          f"гибрид acc={acc_tr:.3f} цена={cost_tr:.0f} ток (uniform k=16 acc={u16_tr_acc:.3f})")

    # ОДИН тест на новых данных
    nums_va, ref_va, toks_va = load_samples(data_dir, "val_gsm8k_samples16_qwen7b.csv")
    ex_va = pd.read_csv(data_dir / "val_gsm8k_qwen7b_examples.csv")
    gtok_va = ex_va.set_index("example_id").n_tokens[ids_va].to_numpy()
    acc_va, cost_va, gate_in = hybrid_eval(p_va, theta_star, y_va, nums_va, ref_va,
                                           toks_va, gtok_va, ids_va, gate_cost, rng)
    sc16_va = np.array([vote(nums_va[i]) == ref_va[i] for i in ids_va])
    u16_va_acc = sc16_va.mean()
    u16_va_cost = float(np.mean([toks_va[i].sum() for i in ids_va]))
    print(f"VAL: uniform k=16 acc={u16_va_acc:.3f} цена={u16_va_cost:.0f} | "
          f"гибрид acc={acc_va:.3f} цена={cost_va:.0f} (voted {gate_in.mean():.0%}) "
          f"-> экономия {u16_va_cost/cost_va:.2f}x")

    # парный бутстрэп: разница accuracy гибрид vs uniform k=16 на val
    n = len(ids_va)
    hybrid_per_example = np.where(gate_in, sc16_va, y_va.astype(bool))
    diffs = []
    for _ in range(10000):
        idx = rng.integers(0, n, n)
        diffs.append(hybrid_per_example[idx].mean() - sc16_va[idx].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"VAL парный ДИ разницы acc (гибрид - uniform): "
          f"{np.mean(diffs):+.3f} [{lo:+.3f}, {hi:+.3f}]")

    rows.append({"section": "validation", "model": "qwen7b",
                 "auroc_train_oof": au_tr, "auroc_val": au_va,
                 "greedy_acc_train": y_tr.mean(), "greedy_acc_val": y_va.mean(),
                 "theta": theta_star,
                 "hybrid_acc_train": acc_tr, "hybrid_cost_train": cost_tr,
                 "hybrid_acc_val": acc_va, "hybrid_cost_val": cost_va,
                 "uniform16_acc_val": u16_va_acc, "uniform16_cost_val": u16_va_cost,
                 "savings_val": u16_va_cost / cost_va,
                 "paired_diff_mean": np.mean(diffs),
                 "paired_diff_lo": lo, "paired_diff_hi": hi})

    # ---------- 2. Direct vs CoT ----------
    for model, tag in [("qwen3b", ""), ("qwen7b", "_qwen7b"), ("mistral7b", "_mistral7b")]:
        steps_c, y_c_s = load_run(data_dir, "gsm8k", tag)
        X_c, y_c, _, _ = build_features(steps_c, y_c_s, "gsm8k")
        steps_d, y_d_s = load_any(data_dir, "direct_gsm8k", f"_{model}")
        X_d, y_d, _, _ = build_features(steps_d, y_d_s, "gsm8k")

        def oof_auroc(X, y):
            p = cross_val_predict(
                make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(),
                              LogisticRegression(C=1.0, max_iter=5000)),
                X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                method="predict_proba")[:, 1]
            return auroc(p, y)

        au_c, au_d = oof_auroc(X_c, y_c), oof_auroc(X_d, y_d)
        best_c = max(auroc(X_c[:, j], y_c) for j in range(X_c.shape[1]))
        best_d = max(auroc(X_d[:, j], y_d) for j in range(X_d.shape[1]))
        print(f"{model:9s} acc direct={y_d.mean():.1%} vs CoT={y_c.mean():.1%} | "
              f"проба OOF: direct={au_d:.3f} vs CoT={au_c:.3f} | "
              f"лучшая одиночная: {best_d:.3f} vs {best_c:.3f}")
        rows.append({"section": "direct_vs_cot", "model": model,
                     "acc_direct": y_d.mean(), "acc_cot": y_c.mean(),
                     "probe_auroc_direct": au_d, "probe_auroc_cot": au_c,
                     "best_single_direct": best_d, "best_single_cot": best_c})

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "validation_results.csv", index=False)
    print("сохранено:", out_dir / "validation_results.csv")


if __name__ == "__main__":
    main()
