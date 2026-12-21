"""
CNN/DailyMail: предсказывает ли неопределённость галлюцинации (faithfulness).

Вердикты двух LLM-судей (runs/run_faithfulness.py, перекрёстная схема:
Qwen-судья для Mistral-рефератов, Mistral-судья для Qwen-рефератов —
каждое семейство судит чужое, уклона «в пользу своих» нет). Согласие
судей — Cohen's kappa; основной результат — AUROC послойных метрик
неопределённости против вердикта перекрёстного судьи. Отдельно: ловят ли
rougeL/bertscore галлюцинации (ожидаем, что плохо).

Вход: results/faithfulness_<judge>_<tag>.csv (в --faith-dir),
      main_cnndm_<tag>_{steps,quality}.csv (в --data-dir)
Выход: results/faithfulness_summary.csv (доли, каппа, AUROC качества),
       results/faithfulness_auroc.csv (по слоям), fig_faithfulness.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent

METRICS = ["entropy", "max_prob", "softmax_margin",
           "agreement_with_final", "saturation_consecutive"]
MODEL_NAMES = {"qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B",
               "mistral7b": "Mistral-7B"}
# перекрёстный судья: чужое семейство
CROSS_JUDGE = {"qwen3b": "mistral7b", "qwen7b": "mistral7b",
               "mistral7b": "qwen7b"}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC через ранги (Mann-Whitney), без sklearn."""
    pos, neg = labels.sum(), (1 - labels).sum()
    if pos == 0 or neg == 0:
        return np.nan
    rs = rankdata(scores)[labels == 1].sum()
    return (rs - pos * (pos + 1) / 2) / (pos * neg)


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = (a == b).mean()
    pe = (a.mean() * b.mean()) + ((1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def load_verdicts(faith_dir: Path, judges: list[str], tag: str) -> pd.DataFrame:
    """Таблица example_id + unfaithful/n_errors по каждому судье."""
    out = None
    for j in judges:
        f = pd.read_csv(faith_dir / f"faithfulness_{j}_{tag}.csv")
        f = f[["example_id", "unfaithful", "n_errors"]].rename(
            columns={"unfaithful": f"unf_{j}", "n_errors": f"err_{j}"})
        out = f if out is None else out.merge(f, on="example_id", how="outer")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+",
                    default=["qwen3b", "qwen7b", "mistral7b"])
    ap.add_argument("--judges", nargs="+", default=["qwen7b", "mistral7b"])
    ap.add_argument("--data-dir", default=str(ROOT.parent / "code" / "results"))
    ap.add_argument("--faith-dir", default=str(ROOT / "results"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    data_dir, faith_dir, out_dir = (Path(args.data_dir), Path(args.faith_dir),
                                    Path(args.out_dir))

    rows, summary = [], []
    for tag in args.tags:
        v = load_verdicts(faith_dir, args.judges, tag)
        cj = CROSS_JUDGE.get(tag, args.judges[0])
        v["unfaithful"] = v[f"unf_{cj}"]  # перекрёстный вердикт — основной
        v = v.dropna(subset=[f"unf_{j}" for j in args.judges])

        q = pd.read_csv(data_dir / f"main_cnndm_{tag}_quality.csv")
        v = v.merge(q, on="example_id", how="left")

        # согласие судей (по примерам, где распарсились оба)
        kappa = np.nan
        if len(args.judges) > 1:
            both = v.dropna(subset=[f"unf_{j}" for j in args.judges])
            if len(both):
                a, b = (both[f"unf_{args.judges[0]}"].to_numpy(),
                        both[f"unf_{args.judges[1]}"].to_numpy())
                kappa = cohen_kappa(a, b)

        rate = v.unfaithful.mean()
        q_auc = {t: auroc(-v[t].to_numpy(), v.unfaithful.to_numpy())
                 for t in ["rougeL", "bertscore"]}
        row = {"model": tag, "cross_judge": cj, "n": len(v),
               "unfaithful_rate": rate, "kappa_judges": kappa,
               "auroc_rougeL": q_auc["rougeL"],
               "auroc_bertscore": q_auc["bertscore"]}
        for j in args.judges:
            r = v[f"unf_{j}"].mean()
            row[f"rate_by_{j}"] = r
        summary.append(row)
        print(f"{tag}: unfaithful {rate:.1%} (судья {cj}), "
              f"kappa {kappa:.2f}, AUROC rougeL {q_auc['rougeL']:.2f}, "
              f"bertscore {q_auc['bertscore']:.2f}")

        # сигнал по слоям vs вердикт каждого судьи отдельно
        # (метки не воспроизводятся между судьями — kappa в summary;
        # результат обязан показать зависимость от выбора судьи)
        st = pd.read_csv(data_dir / f"main_cnndm_{tag}_steps.csv")
        agg = st.groupby(["example_id", "layer", "rel_depth"],
                         as_index=False)[METRICS].mean()
        agg = agg.merge(v[["example_id"] + [f"unf_{j}" for j in args.judges]],
                        on="example_id")
        for j in args.judges:
            for layer, g in agg.groupby("layer"):
                y = g[f"unf_{j}"].to_numpy()
                r = {"model": tag, "judge": j, "layer": layer,
                     "rel_depth": g.rel_depth.iloc[0]}
                for m in METRICS:
                    r[f"auroc__{m}"] = auroc(g[m].to_numpy(), y)
                rows.append(r)

    au = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    au.to_csv(out_dir / "faithfulness_auroc.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "faithfulness_summary.csv",
                                 index=False)
    print("сохранено:", out_dir / "faithfulness_summary.csv,",
          out_dir / "faithfulness_auroc.csv")

    n_t = len(args.tags)
    show = ["entropy", "softmax_margin"]
    fig, axes = plt.subplots(n_t, len(show), figsize=(13, 4.2 * n_t),
                             sharex=True, squeeze=False)
    for r, tag in enumerate(args.tags):
        for c, m in enumerate(show):
            ax = axes[r][c]
            for j in args.judges:
                d = au[(au.model == tag) & (au.judge == j)]
                n_pos = ""
                ax.plot(d.rel_depth, d[f"auroc__{m}"], marker=".", ms=3,
                        label=f"судья {j}{n_pos}")
            ax.axhline(0.5, color="gray", lw=0.7)
            if r == 0:
                ax.set_title(f"AUROC({m} → галлюцинации)", fontsize=10)
            if c == 0:
                ax.set_ylabel(MODEL_NAMES.get(tag, tag), fontsize=10)
            if r == n_t - 1:
                ax.set_xlabel("относительная глубина", fontsize=9)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("CNN/DailyMail: сигнал неопределённости vs фактичность "
                 "(два судьи — метки не воспроизводятся)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_faithfulness.png", dpi=150)
    print("сохранено:", out_dir / "fig_faithfulness.png")

    print("\nМаксимальные |AUROC-0.5| по метрикам (по каждому судье):")
    for tag in args.tags:
        for j in args.judges:
            d = au[(au.model == tag) & (au.judge == j)]
            best_m, best_v, best_rd = None, 0.5, 0
            for m in METRICS:
                col = d[f"auroc__{m}"].dropna()
                if col.empty:
                    continue
                i = (col - 0.5).abs().idxmax()
                if abs(col[i] - 0.5) > abs(best_v - 0.5):
                    best_m, best_v, best_rd = m, col[i], d.rel_depth[i]
            if best_m is None:
                print(f"  {tag:10s} судья {j:9s} нет данных "
                      f"(слишком мало позитивов)")
            else:
                print(f"  {tag:10s} судья {j:9s} {best_m:22s} {best_v:.2f} "
                      f"на rel_depth={best_rd:.2f}")


if __name__ == "__main__":
    main()
