"""
Офлайн-симуляция раннего выхода (логика оценки как у CALM).

Политика: токен «выходит» на первом контрольном слое, где сигнал превышает
порог; если ни один не сработал — на последнем слое. Метрики результата:
- fidelity токенов: доля токенов, совпадающих с выходом полной модели
  (agreement_with_final на слое выхода);
- fidelity примеров: все токены примера сохранены;
- стоимость: exit_layer + n_проверок x цена проверки (runs/run_timing.py).

Два набора контрольных слоёв: каждый слой (потолок адаптивности) и
5 контрольных (rel 0.4/0.55/0.7/0.85/1.0 — идея контрольных слоёв из TIDE).

ВАЖНО: per-layer argmax-токены не сохранялись -> симуляция оценивает
СОХРАННОСТЬ выхода (fidelity), а не точность напрямую. Изменённый токен
не обязательно неверен, поэтому fidelity — консервативная оценка снизу
для сохранения качества. Это оценка потенциала, не измеренное ускорение.

Выход: results/sim_early_exit.csv, results/fig_sim_{task}.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "code" / "results"  # сырые замеры
RES = ROOT / "results"                   # сюда пишем выход

# цена проверки в слоях (замер runs/run_timing.py)
CHECK_PRICE = {"qwen3b": 1.60, "qwen7b": 1.96, "mistral7b": 0.55}
MODEL_NAMES = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "mistral7b": "Mistral-7B"}

# сигнал: (колонка, направление) — "ge": выход при >= tau; "le": при <= tau
SIGNALS = {
    "max_prob": ("max_prob", "ge"),
    "softmax_margin": ("softmax_margin", "ge"),
    "entropy": ("entropy", "le"),
    "saturation": ("saturation_consecutive", "ge"),
}


def control_layers(n_positions, mode):
    """Индексы контрольных слоёв. Слой 0 (эмбеддинг) не используем."""
    if mode == "all":
        return np.arange(1, n_positions)
    rel = [0.4, 0.55, 0.7, 0.85, 1.0]
    n_layers = n_positions - 1
    return sorted(set(max(1, round(r * n_layers)) for r in rel))


def simulate(task, tag):
    """Возвращает DataFrame результатов перебора порогов."""
    if tag == "qwen3b" and task == "triviaqa":
        return None  # у 3B для TriviaQA сохранён только первый токен
    if tag == "qwen3b":
        st = pd.read_csv(DATA / f"main_{task}_steps.csv")
    else:
        st = pd.read_csv(DATA / f"main_{task}_{tag}_steps.csv")
    n_pos = st.layer.nunique()
    price = CHECK_PRICE[tag]

    rows = []
    for ex_id, g in st.groupby("example_id"):
        # матрицы [steps x layers]
        piv = {m: g.pivot(index="step", columns="layer", values=m)
               for m in ["entropy", "max_prob", "softmax_margin",
                         "agreement_with_final", "saturation_consecutive"]}
        agree = piv["agreement_with_final"].to_numpy()
        n_layers = agree.shape[1] - 1  # позиции 0..L, слой 0 — эмбеддинг

        for sig_name, (col, direction) in SIGNALS.items():
            vals = piv[col].to_numpy()
            v = vals[:, 1:]  # без слоя эмбеддингов
            v = v[~np.isnan(v)]
            if len(v) == 0:
                continue
            taus = np.linspace(np.quantile(v, 0.02), np.quantile(v, 0.98), 40)
            for ctrl_mode in ["all", "control5"]:
                ctrls = control_layers(n_pos, ctrl_mode)
                for tau in taus:
                    if direction == "ge":
                        fire = vals[:, ctrls] >= tau
                    else:
                        fire = vals[:, ctrls] <= tau
                    # индекс первого сработавшего контрольного слоя; -1 если нет
                    hit = fire.argmax(axis=1)
                    no_hit = ~fire.any(axis=1)
                    exit_pos = np.where(no_hit, n_pos - 1, np.array(ctrls)[hit])
                    n_checks = np.where(no_hit, len(ctrls), hit + 1)
                    cost = exit_pos + n_checks * price  # в слоях
                    fid_tok = agree[np.arange(len(exit_pos)), exit_pos]
                    rows.append({
                        "task": task, "model": tag, "signal": sig_name,
                        "control": ctrl_mode, "tau": tau,
                        "cost_rel": cost.mean() / n_layers,
                        "fid_token": fid_tok.mean(),
                        "fid_example": float(fid_tok.all()),
                    })
    return pd.DataFrame(rows)


def plot_task(task, df):
    models = [t for t in ["qwen3b", "qwen7b", "mistral7b"]
              if t in df.model.unique()]
    fig, axes = plt.subplots(len(models), 4, figsize=(19, 4.2 * len(models)),
                             sharex=True, sharey=True)
    if len(models) == 1:
        axes = axes[None, :]
    for r, tag in enumerate(models):
        for c, sig in enumerate(SIGNALS):
            ax = axes[r][c]
            for ctrl, style, lab in [("all", "-", "проверка на каждом слое"),
                                     ("control5", "--", "5 контрольных слоёв")]:
                d = df[(df.model == tag) & (df.signal == sig) & (df.control == ctrl)]
                d = d.sort_values("cost_rel")
                ax.plot(d.cost_rel, d.fid_token, style, label=lab)
            ax.axvline(1.0, color="gray", lw=0.7, ls=":")
            if r == 0:
                ax.set_title(sig, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{MODEL_NAMES[tag]}\nfidelity токенов", fontsize=10)
            if r == len(models) - 1:
                ax.set_xlabel("стоимость / полный проход", fontsize=9)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"Симуляция раннего выхода: {task} (fidelity = совпадение с полной моделью)")
    fig.tight_layout()
    out = RES / f"fig_sim_{task}.png"
    fig.savefig(out, dpi=150)
    print("сохранено:", out)


results = []
for task in ["gsm8k", "triviaqa"]:
    for tag in ["qwen3b", "qwen7b", "mistral7b"]:
        df = simulate(task, tag)
        if df is not None:
            results.append(df)
sim = pd.concat(results, ignore_index=True)
# усредняем по примерам при каждом (task, model, signal, control, tau)
sim = (sim.groupby(["task", "model", "signal", "control", "tau"], as_index=False)
          [["cost_rel", "fid_token", "fid_example"]].mean())
sim.to_csv(RES / "sim_early_exit.csv", index=False)
print("сохранено:", RES / "sim_early_exit.csv")

for task in ["gsm8k", "triviaqa"]:
    plot_task(task, sim[sim.task == task])

# сводка: при fidelity токенов >= 0.99 какая минимальная стоимость
print("\nМинимальная стоимость при fidelity >= 0.99 (в доле полного прохода):")
for (task, tag, sig, ctrl), g in sim.groupby(["task", "model", "signal", "control"]):
    ok = g[g.fid_token >= 0.99]
    if len(ok):
        best = ok.loc[ok.cost_rel.idxmin()]
        print(f"  {task:8s} {MODEL_NAMES[tag]:12s} {sig:15s} {ctrl:9s} "
              f"cost {best.cost_rel:.2f} (fid_ex {best.fid_example:.2f})")
    else:
        print(f"  {task:8s} {MODEL_NAMES[tag]:12s} {sig:15s} {ctrl:9s} — недостижимо")
