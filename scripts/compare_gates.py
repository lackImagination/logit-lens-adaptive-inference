"""
Сравнение гейтов адаптивного сэмплирования на одних и тех же k=8 путей GSM8K.

Стратегии:
- uniform SC — всем k путей (базовая линия);
- ASC — последовательный сэмплинг, стоп при доминировании одного ответа
  (в духе Adaptive Self-Consistency, Aggarwal et al., 2023): кривая по
  требуемому запасу голосов m;
- probe — гейт по пробе на метриках жадного прохода: уверенные -> жадный
  (цена 1), неуверенные -> голосование k=8;
- probe+ASC — то же, но неуверенные добираются с ASC-остановкой (m=1).
- oracle — идеальный гейт (верхняя граница).

Вход:  gsm8k_samples_<tag>.csv + main_gsm8k<tag>_{steps,examples}.csv
Выход: gates_compare_<tag>.csv, fig_gates_compare_<tag>.png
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulate_adaptive_sampling import TAGS, probe_scores
from src.evaluation import extract_final_number


def vote(nums):
    """Majority vote по числам; None — отдельная 'опция' (проигрывает эталону)."""
    c = Counter(nums)
    top, _ = c.most_common(1)[0]
    return top, c


def asc_run(nums, ref, order, m, K):
    """ASC: добираем в порядке order, стоп при запасе m и большинстве."""
    seen = []
    for j in range(K):
        seen.append(nums[order[j]])
        if j + 1 >= 2:
            top2 = Counter(seen).most_common(2)
            lead, cnt = top2[0]
            second = top2[1][1] if len(top2) > 1 else 0
            if cnt - second >= m and cnt > (j + 1) / 2:
                return (lead == ref), j + 1
    top, _ = vote(seen)
    return (top == ref), K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--tag", default="qwen7b")
    ap.add_argument("--samples-prefix", default="gsm8k_samples_",
                    help="префикс файла сэмплов: <prefix><tag>.csv (k=16: gsm8k_samples16_)")
    ap.add_argument("--out-suffix", default="", help="суффикс имён выходных файлов (напр. _k16)")
    ap.add_argument("--B", type=int, default=100, help="случайных порядков сэмплов на точку")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    tag16 = TAGS[args.tag]

    sc = probe_scores(data_dir, tag16)
    smp = pd.read_csv(data_dir / f"{args.samples_prefix}{args.tag}.csv")
    smp["num"] = smp.prediction.map(
        lambda t: extract_final_number(t) if isinstance(t, str) else None)
    K = int(smp.sample_idx.max()) + 1
    ref = smp.groupby("example_id").reference.first().map(
        lambda t: extract_final_number(t.split("####")[-1]))
    nums = {i: g.num.to_numpy(dtype=object)
            for i, g in smp.groupby("example_id")}
    sc = sc.set_index("example_id").loc[sorted(nums)].reset_index()
    n = len(sc)
    greedy_acc = sc.greedy_correct.mean()
    print(f"{args.tag}: n={n}, жадный {greedy_acc:.1%}, K={K}")

    rng = np.random.default_rng(0)
    rows = []

    # uniform SC
    for k in range(2, K + 1):
        accs = []
        for _ in range(args.B):
            corr = []
            for i in sc.example_id:
                sub = rng.choice(nums[i], size=k, replace=False)
                top, _ = vote(sub)
                corr.append(top == ref[i])
            accs.append(np.mean(corr))
        rows.append({"gate": "uniform", "cost": k, "acc_mean": np.mean(accs),
                     "acc_std": np.std(accs)})

    # ASC: кривая по запасу голосов m
    for m in [1, 2, 3]:
        accs, costs = [], []
        for _ in range(args.B):
            c, a = [], []
            for i in sc.example_id:
                ok, used = asc_run(nums[i], ref[i], rng.permutation(K), m, K)
                a.append(ok); c.append(used)
            accs.append(np.mean(a)); costs.append(np.mean(c))
        rows.append({"gate": f"asc m={m}", "cost": np.mean(costs),
                     "acc_mean": np.mean(accs), "acc_std": np.std(accs)})
        print(f"ASC m={m}: acc={np.mean(accs):.1%}, цена={np.mean(costs):.2f}")

    # probe и probe+ASC: кривые по квантилям скора
    probe = sc.probe.to_numpy()
    for theta in np.quantile(probe, np.linspace(0, 1, 21)):
        gate_in = probe < theta
        acc_p, cost_p = [], []
        acc_h, cost_h = [], []
        for _ in range(args.B):
            a_p, c_p, a_h, c_h = [], [], [], []
            for idx, i in enumerate(sc.example_id):
                if not gate_in[idx]:
                    a_p.append(sc.greedy_correct[idx]); c_p.append(1)
                    a_h.append(sc.greedy_correct[idx]); c_h.append(1)
                else:
                    order = rng.permutation(K)
                    sub = nums[i][order]
                    top, _ = vote(sub)
                    a_p.append(top == ref[i]); c_p.append(K)
                    ok, used = asc_run(nums[i], ref[i], order, 1, K)
                    a_h.append(ok); c_h.append(used)
            acc_p.append(np.mean(a_p)); cost_p.append(np.mean(c_p))
            acc_h.append(np.mean(a_h)); cost_h.append(np.mean(c_h))
        frac = float(gate_in.mean())
        rows.append({"gate": "probe", "cost": np.mean(cost_p),
                     "acc_mean": np.mean(acc_p), "acc_std": np.std(acc_p),
                     "frac_voted": frac})
        rows.append({"gate": "probe+asc", "cost": np.mean(cost_h),
                     "acc_mean": np.mean(acc_h), "acc_std": np.std(acc_h),
                     "frac_voted": frac})

    # oracle
    for theta in np.quantile(sc.greedy_correct.astype(float), np.linspace(0, 1, 21)):
        gate_in = sc.greedy_correct.to_numpy() < theta
        acc = np.mean([g if not inn else vote(nums[i])[0] == ref[i]
                       for i, g, inn in zip(sc.example_id, sc.greedy_correct, gate_in)])
        cost = float((~gate_in).sum() + gate_in.sum() * K) / n
        rows.append({"gate": "oracle", "cost": cost, "acc_mean": acc,
                     "acc_std": np.nan})

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / f"gates_compare_{args.tag}{args.out_suffix}.csv", index=False)
    print("сохранено:", out_dir / f"gates_compare_{args.tag}{args.out_suffix}.csv")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    u = res[res.gate == "uniform"]
    ax.errorbar(u.cost, u.acc_mean, yerr=u.acc_std, fmt="s--", color="gray",
                capsize=3, label="равномерный SC")
    for name, c, lbl in [("asc m=1", "tab:orange", "ASC (согласованность)"),
                         ("probe", "tab:blue", "проба-гейт"),
                         ("probe+asc", "tab:cyan", "проба+ASC")]:
        d = res[res.gate == name].sort_values("cost")
        ax.plot(d.cost, d.acc_mean, ".-", color=c, label=lbl)
    d = res[res.gate == "oracle"].sort_values("cost")
    ax.plot(d.cost, d.acc_mean, ".-", color="tab:green", label="идеальный гейт")
    ax.plot([1], [greedy_acc], "k*", ms=14, label=f"жадный ({greedy_acc:.0%})")
    ax.set_xlabel(f"средняя цена на пример (генераций, K={K})")
    ax.set_ylabel("accuracy на GSM8K")
    ax.set_title(f"Сравнение гейтов ({args.tag})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"fig_gates_compare_{args.tag}{args.out_suffix}.png", dpi=150)
    print("сохранено:", out_dir / f"fig_gates_compare_{args.tag}{args.out_suffix}.png")


if __name__ == "__main__":
    main()
