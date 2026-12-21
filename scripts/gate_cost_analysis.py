"""
Честная стоимость адаптивного гейта: от «экономии генераций» к экономии
вычислений (токен-эквиваленты).

Учитывается:
- генерация в ТОКЕНАХ (не в числе генераций): жадный путь и k сэмплов имеют
  разную длину — берутся фактические n_tokens из CSV;
- стоимость линзы для гейта: 20 позиций x L слоёв проверок; цена проверки —
  из замеров timing_*_v2.txt (qwen3b 1.60, qwen7b 1.96, mistral7b 0.55 слоя);
  1 decode-шаг = 1 токен-эквивалент;
- классификатор (логрегрессия) — пренебрежимо мал, отмечен в тексте.

Дополнительно: минимальный достаточный гейт — OOF AUROC пробы при сокращении
числа позиций (1/5/10/20) и подвыборке слоёв (каждый 1/2/4-й), и цена такого
гейта. Связывает главу о цене линзы с адаптивным сэмплированием.

Вход:  gsm8k_samples16_<tag>.csv, main_gsm8k<tag>_{steps,examples}.csv,
       timing_<tag>_v2.txt
Выход: gate_cost_tokens.csv, fig_gate_cost_tokens.png,
       gate_minimal.csv, fig_gate_minimal.png в --out-dir
"""

import argparse
import re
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

from probe_classifier import METRICS, N_LAST, auroc, build_features, load_run
from src.evaluation import extract_final_number

TAGS = {"qwen3b": "", "qwen7b": "_qwen7b", "mistral7b": "_mistral7b"}
K = 16


def lens_price(data_dir, model):
    """Цена одной проверки линзой в слоях, из timing_<model>_v2.txt."""
    txt = (data_dir / f"timing_{model}_v2.txt").read_text()
    return float(re.search(r"цена проверки в слоях:\s*([\d.]+)", txt).group(1))


def vote(nums):
    votes = [n for n in nums if n is not None and not np.isnan(n)]
    if not votes:
        return None
    return Counter(votes).most_common(1)[0][0]


def oof_proba(X, y, seed=0):
    pipe = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]


def asc_run(nums, order, m, K):
    """ASC: добираем в порядке order, стоп при запасе m и большинстве.
    Возвращает (победившее число, сколько сэмплов использовано)."""
    seen = []
    for j in range(K):
        seen.append(nums[order[j]])
        if j + 1 >= 2:
            top2 = Counter(seen).most_common(2)
            lead, cnt = top2[0]
            second = top2[1][1] if len(top2) > 1 else 0
            if cnt - second >= m and cnt > (j + 1) / 2:
                return lead, j + 1
    return Counter(seen).most_common(1)[0][0], K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parents[2] / "code" / "results"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    cost_rows, min_rows = [], []
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)

    for ax, (model, tag) in zip(axes, TAGS.items()):
        steps, labels = load_run(data_dir, "gsm8k", tag)
        X, y, _, _ = build_features(steps, labels, "gsm8k")
        ids = np.sort(steps.example_id.unique())
        n_layers = steps.layer.nunique()
        c_lens = lens_price(data_dir, model)
        gate_cost = N_LAST * c_lens  # токен-эквивалентов на пример

        ex = pd.read_csv(data_dir / f"main_gsm8k{tag}_examples.csv")
        greedy_tok = ex.set_index("example_id").n_tokens

        smp = pd.read_csv(data_dir / f"gsm8k_samples16_{model}.csv")
        smp["num"] = smp.prediction.map(
            lambda t: extract_final_number(t) if isinstance(t, str) else None)
        ref = smp.groupby("example_id").reference.first().map(
            lambda t: extract_final_number(t.split("####")[-1]))
        nums = smp.groupby("example_id").num.apply(
            lambda s: s.to_numpy(dtype=float)).to_dict()
        samp_tok = smp.groupby("example_id").n_tokens.apply(np.mean).to_dict()

        p = oof_proba(X, y)
        sc16 = np.array([vote(nums[i]) == ref[i] for i in ids])
        tok16 = np.array([samp_tok[i] * K for i in ids])
        gtok = greedy_tok[ids].to_numpy()
        # токены каждого сэмпла в исходном порядке (для ASC-стоимости)
        toks = smp.groupby("example_id").apply(
            lambda g: g.sort_values("sample_idx").n_tokens.to_numpy(),
            include_groups=False).to_dict()

        # --- чистый ASC: кривая по запасу голосов m ---
        rng = np.random.default_rng(0)
        for m_asc in [1, 2, 3]:
            accs, costs = [], []
            for _ in range(50):
                a, c = [], []
                for i in ids:
                    order = rng.permutation(K)
                    lead, used = asc_run(nums[i], order, m_asc, K)
                    a.append(lead == ref[i])
                    c.append(toks[i][order[:used]].sum())
                accs.append(np.mean(a)); costs.append(np.mean(c))
            cost_rows.append({"model": model, "policy": "asc", "m": m_asc,
                              "acc": np.mean(accs), "cost_tokens": np.mean(costs)})
            print(f"  ASC m={m_asc}: acc={np.mean(accs):.1%}, цена={np.mean(costs):.0f} ток")

        # --- гибрид проба+ASC: неуверенные добираются с ASC-остановкой ---
        for theta in np.quantile(p, np.linspace(0, 1, 21)):
            gate_in = p < theta
            accs, costs = [], []
            for _ in range(20):
                a, c = [], []
                for j, i in enumerate(ids):
                    if not gate_in[j]:
                        a.append(y[j]); c.append(gtok[j])
                    else:
                        order = rng.permutation(K)
                        lead, used = asc_run(nums[i], order, 1, K)
                        a.append(lead == ref[i])
                        c.append(toks[i][order[:used]].sum())
                accs.append(np.mean(a)); costs.append(np.mean(c))
            cost_rows.append({"model": model, "policy": "probe+asc",
                              "theta": theta, "acc": np.mean(accs),
                              "cost_tokens": np.mean(costs) + gate_cost,
                              "frac_voted": gate_in.mean()})

        # --- кривые в токенах ---
        for k in [2, 4, 8, 16]:
            rng = np.random.default_rng(0)
            accs = [np.mean([vote(rng.choice(nums[i], size=k, replace=False)) == ref[i]
                             for i in ids]) for _ in range(50)] if k < K else [sc16.mean()]
            mean_tok = np.mean([np.mean(rng.choice(nums[i], size=k, replace=False)) * 0
                                + samp_tok[i] * k for i in ids])
            cost_rows.append({"model": model, "policy": "uniform", "k": k,
                              "acc": np.mean(accs), "cost_tokens": mean_tok})
        for theta in np.quantile(p, np.linspace(0, 1, 21)):
            gate_in = p < theta
            acc = np.mean(np.where(gate_in, sc16, y.astype(bool)))
            cost = float(np.mean(np.where(gate_in, tok16, gtok)) + gate_cost)
            cost_rows.append({"model": model, "policy": "probe_gate", "theta": theta,
                              "acc": acc, "cost_tokens": cost,
                              "frac_voted": gate_in.mean()})
        print(f"{model:9s} линза {c_lens:.2f} слоя -> гейт {gate_cost:.0f} ток-экв "
              f"(жадный ~{gtok.mean():.0f} ток, сэмпл ~{np.mean(list(samp_tok.values())):.0f})")

        pol = pd.DataFrame([r for r in cost_rows if r["model"] == model])
        uni = pol[pol.policy == "uniform"]
        ax.plot(uni.cost_tokens, uni.acc, "s--", color="gray", ms=5,
                label="uniform SC")
        g = pol[pol.policy == "probe_gate"].sort_values("cost_tokens")
        ax.plot(g.cost_tokens, g.acc, ".-", color="tab:blue", ms=4,
                label="проба-гейт")
        a = pol[pol.policy == "asc"].sort_values("cost_tokens")
        ax.plot(a.cost_tokens, a.acc, "D--", color="tab:orange", ms=5,
                label="ASC")
        h = pol[pol.policy == "probe+asc"].sort_values("cost_tokens")
        ax.plot(h.cost_tokens, h.acc, ".-", color="tab:cyan", ms=4,
                label="проба+ASC (с ценой линзы)")
        ax.plot([gtok.mean()], [y.mean()], "k*", ms=12, label="жадный")
        ax.axvline(gtok.mean() + gate_cost, color="tab:blue", ls=":", lw=1)
        ax.set_title(model)
        ax.set_xlabel("средняя цена на пример (токен-эквиваленты)")
        if model == "qwen3b":
            ax.set_ylabel("accuracy GSM8K")
            ax.legend(fontsize=8)

        # --- минимальный гейт: позиции x слои ---
        for n_pos in [1, 5, 10, 20]:
            use = steps.groupby("example_id").tail(n_pos)
            for stride in [1, 2, 4]:
                u = use[use.layer % stride == 0]
                agg = u.groupby(["example_id", "layer"])[METRICS].mean().reset_index()
                Xs = agg.pivot(index="example_id", columns="layer", values=METRICS)
                Xs.columns = [f"{m}@l{l}" for m, l in Xs.columns]
                Xs = Xs.reindex(ids)
                ps = oof_proba(Xs.to_numpy(), y)
                au = auroc(ps, y)
                n_lay = len(agg.layer.unique())
                price = n_pos * n_lay * c_lens / n_layers  # токен-экв
                min_rows.append({"model": model, "n_positions": n_pos,
                                 "layer_stride": stride, "n_layers_used": n_lay,
                                 "auroc": au, "gate_cost_tokens": price})
        m = pd.DataFrame([r for r in min_rows if r["model"] == model])
        print(m.pivot_table(index="n_positions", columns="layer_stride",
                            values="auroc").round(3).to_string())

    fig.suptitle("Адаптивное сэмплирование: цена в токенах с учётом стоимости линзы")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_gate_cost_tokens.png", dpi=150)

    pd.DataFrame(cost_rows).to_csv(out_dir / "gate_cost_tokens.csv", index=False)
    pd.DataFrame(min_rows).to_csv(out_dir / "gate_minimal.csv", index=False)

    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax2, (model, _) in zip(axes2, TAGS.items()):
        m = pd.DataFrame([r for r in min_rows if r["model"] == model])
        for stride, c in [(1, "tab:blue"), (2, "tab:orange"), (4, "tab:green")]:
            d = m[m.layer_stride == stride].sort_values("n_positions")
            ax2.plot(d.gate_cost_tokens, d.auroc, "o-", color=c,
                     label=f"каждый {stride}-й слой")
        ax2.set_title(model)
        ax2.set_xlabel("цена гейта (токен-экв)")
        ax2.set_xscale("log")
        if model == "qwen3b":
            ax2.set_ylabel("AUROC пробы (OOF)")
            ax2.legend(fontsize=8)
    fig2.suptitle("Минимальный гейт: AUROC vs цена измерения")
    fig2.tight_layout()
    fig2.savefig(out_dir / "fig_gate_minimal.png", dpi=150)
    print("сохранено: gate_cost_tokens.csv/png, gate_minimal.csv/png")


if __name__ == "__main__":
    main()
