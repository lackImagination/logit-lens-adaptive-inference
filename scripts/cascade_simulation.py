"""
Симуляция каскада маленькая→большая модель с роутером на пробе.

Qwen2.5-3B отвечает на все вопросы; роутер решает, какие переслать в
Qwen2.5-7B. Роутеры: проба по всем слоям, проба по «бесплатным» метрикам
финальных логитов, случайный, идеальный (oracle). Цена маленькой модели
фиксирована (3 усл. ед.), цена большой варьируется развёрткой по разрыву
цен (7/30/100 ≈ 7B / 70B / API-модель); для пробы добавлена цена линзы
(+1,60 слоя из 36 ≈ +4,4% к цене маленькой модели).

Вход:  main_gsm8k_{steps,examples}.csv (3B) + main_gsm8k_qwen7b_examples.csv
Выход: cascade_simulation.csv, fig_cascade.png в --out-dir
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ablate_gate_cost import FREE_METRICS, oof_scores
from probe_classifier import build_features, load_run
from simulate_adaptive_sampling import probe_scores

C_SMALL = 3.0                     # цена прохода маленькой модели (усл. ед.)
RATIOS = [7.0, 30.0, 100.0]       # цена большой: ~7B / ~70B / ~API
LENS_FRAC = 1.60 / 36             # цена линзы на всех слоях (3B, 36 слоёв)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--B", type=int, default=200, help="ресэмплов случайного роутера")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    ex_s = pd.read_csv(data_dir / "main_gsm8k_examples.csv").set_index("example_id")
    ex_l = pd.read_csv(data_dir / "main_gsm8k_qwen7b_examples.csv").set_index("example_id")
    correct_s = ex_s.correct.astype(bool)
    correct_l = ex_l.label.astype(bool)
    assert (correct_s.index == correct_l.index).all(), "разные наборы примеров"

    # скоры роутеров по 3B
    probe = probe_scores(data_dir, "").set_index("example_id").probe  # OOF, полная
    steps, labels = load_run(data_dir, "gsm8k", "")
    X, y, names, layers = build_features(steps, labels, "gsm8k")
    ids = np.sort(steps.example_id.unique())
    last = max(layers.index)
    Xf = pd.DataFrame(X, index=ids, columns=names)[
        [f"{m}@l{last}" for m in FREE_METRICS]].to_numpy()
    free = pd.Series(oof_scores(Xf, y), index=ids)                   # OOF, финальные логиты

    acc_s, acc_l = correct_s.mean(), correct_l.mean()
    print(f"3B: acc={acc_s:.1%}, цена={C_SMALL} | 7B: acc={acc_l:.1%}")

    routers = {"проба (все слои)": probe, "бесплатные метрики": free,
               "идеальный роутер": correct_s.astype(float)}
    rng = np.random.default_rng(0)
    rows = []
    for c_large in RATIOS:
        for name, score in routers.items():
            score = score.loc[correct_s.index]
            for theta in np.quantile(score, np.linspace(0, 1, 21)):
                escalate = score < theta
                acc = float(np.where(escalate, correct_l, correct_s).mean())
                overhead = C_SMALL * LENS_FRAC if name == "проба (все слои)" else 0.0
                cost = C_SMALL + overhead + escalate.mean() * c_large
                rows.append({"router": name, "c_large": c_large, "cost": cost,
                             "acc": acc, "frac_escalated": escalate.mean()})
        for frac in np.linspace(0, 1, 11):
            accs = []
            for _ in range(args.B):
                esc = rng.random(len(correct_s)) < frac
                accs.append(np.where(esc, correct_l, correct_s).mean())
            rows.append({"router": "случайный", "c_large": c_large,
                         "cost": C_SMALL + frac * c_large,
                         "acc": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                         "frac_escalated": frac})

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "cascade_simulation.csv", index=False)

    # сводка: цена достижения 95% выигрыша большой модели
    target = acc_s + 0.95 * (acc_l - acc_s)
    print(f"\nцелевая точность (95% выигрыша 7B): {target:.1%}")
    for c_large in RATIOS:
        for name in ["проба (все слои)", "бесплатные метрики"]:
            d = res[(res.router == name) & (res.c_large == c_large)]
            ok = d[d.acc >= target]
            if len(ok):
                r = ok.loc[ok.cost.idxmin()]
                print(f"  разрыв {c_large/C_SMALL:.1f}x, {name}: "
                      f"цена {r.cost:.1f} (эскалация {r.frac_escalated:.0%}) "
                      f"vs всегда-7B {c_large:.0f} — экономия {(1 - r.cost / c_large):.0%}")
            else:
                print(f"  разрыв {c_large/C_SMALL:.1f}x, {name}: цель недостижима")

    styles = {"проба (все слои)": ("tab:blue", "o-"),
              "бесплатные метрики": ("tab:green", "s-"),
              "идеальный роутер": ("tab:purple", "d--"),
              "случайный": ("gray", "x:")}
    fig, axes = plt.subplots(1, len(RATIOS), figsize=(6 * len(RATIOS), 5.5),
                             sharey=True)
    for ax, c_large in zip(axes, RATIOS):
        for name, (c, fmt) in styles.items():
            d = res[(res.router == name) & (res.c_large == c_large)].sort_values("cost")
            yerr = d.acc_std if "acc_std" in d else None
            ax.errorbar(d.cost, d.acc, yerr=yerr, fmt=fmt, color=c, ms=4, lw=1.2,
                        capsize=3, label=name)
        ax.plot([C_SMALL], [acc_s], "k*", ms=14,
                label=f"всегда 3B ({acc_s:.0%})")
        ax.plot([c_large + C_SMALL * LENS_FRAC], [acc_l], "k^", ms=11,
                label=f"всегда 7B ({acc_l:.0%})")
        ax.plot([C_SMALL, c_large + C_SMALL * LENS_FRAC], [acc_s, acc_l], "k--",
                lw=0.8, alpha=0.4)
        ax.set_xlabel("средняя цена на запрос (усл. ед.)")
        ax.set_title(f"разрыв цен {c_large / C_SMALL:.1f}x")
    axes[0].set_ylabel("accuracy на GSM8K")
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Каскад 3B→7B с роутером по внутренней неопределённости")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cascade.png", dpi=150)
    print("сохранено:", out_dir / "cascade_simulation.csv")


if __name__ == "__main__":
    main()
