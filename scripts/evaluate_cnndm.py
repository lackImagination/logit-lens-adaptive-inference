"""
Оценка качества рефератов CNN/DailyMail: ROUGE + BERTScore.

Для каждого примера считаются ROUGE-1/ROUGE-2/ROUGE-L (F1) и BERTScore (F1)
между рефератом модели и эталоном (полнота/релевантность). Оценка
единнообразно по всей выборке.

Вход: results/main_cnndm_<tag>_examples.csv (после прогона; --data-dir).
Выход: results/main_cnndm_<tag>_quality.csv
       (example_id, rouge1, rouge2, rougeL, bertscore)
"""

import argparse
from pathlib import Path

import pandas as pd
from bert_score import score as bert_score
from rouge_score.rouge_scorer import RougeScorer

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="тег прогона (qwen7b, mistral7b)")
    ap.add_argument("--data-dir", default=str(ROOT.parent / "code" / "results"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    res, out_dir = Path(args.data_dir), Path(args.out_dir)

    ex = pd.read_csv(res / f"main_cnndm_{args.tag}_examples.csv")
    preds = [str(p) for p in ex.prediction]
    refs = [str(r) for r in ex.reference]

    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = []
    for i, (p, r) in enumerate(zip(preds, refs)):
        s = scorer.score(r, p)
        rows.append({"example_id": int(ex.example_id[i]),
                     "rouge1": s["rouge1"].fmeasure,
                     "rouge2": s["rouge2"].fmeasure,
                     "rougeL": s["rougeL"].fmeasure})
    q = pd.DataFrame(rows)

    P, R, F = bert_score(preds, refs, lang="en", verbose=False,
                         model_type="roberta-large", device="cpu",
                         batch_size=8)
    q["bertscore"] = F.numpy()

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"main_cnndm_{args.tag}_quality.csv"
    q.to_csv(out, index=False)
    print("сохранено:", out)
    print(q[["rouge1", "rouge2", "rougeL", "bertscore"]].describe().loc[
        ["mean", "50%"]].round(3).to_string())


if __name__ == "__main__":
    main()
