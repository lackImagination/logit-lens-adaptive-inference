"""
CNN/DailyMail: оценка фактичности рефератов судьёй-LLM (GPU).

Судья (по умолчанию Qwen2.5-7B-Instruct) сверяет каждый реферат с исходной
статьёй и выносит вердикт: есть ли в реферате утверждения, не подтверждённые
статьёй (галлюцинации). ROUGE/BERTScore этого не ловят — они меряют
перекрытие текста, а не фактичность.

Статьи восстанавливаются из датасета той же выборкой, что в run_extraction
(seed=42, test-сплит). Рефераты — из results/main_cnndm_<tag>_examples.csv.

Выход (в --out-dir): faithfulness_<judge>_<tag>.csv — example_id, n_errors,
unfaithful (0/1), ответ судьи. Инкрементально, с resume.

Пример (перекрёстная схема: каждое семейство судит чужое):
  python runs/run_faithfulness.py --judge Qwen/Qwen2.5-7B-Instruct ...
  python runs/run_faithfulness.py --judge mistralai/Mistral-7B-Instruct-v0.3 ...
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import torch

from run_extraction import load_model, load_task

ROOT = Path(__file__).resolve().parent.parent

PROMPT = """You are a strict fact-checker. Compare the SUMMARY against the ARTICLE.
Find factual claims in the SUMMARY that are NOT supported by the ARTICLE:
wrong names, numbers, dates, places, quotes, causal claims, invented details.
Do not penalize omissions, compression or style.

ARTICLE:
{article}

SUMMARY:
{summary}

Answer in exactly this format:
ERRORS: <number of unsupported factual claims>
VERDICT: FAITHFUL (0 errors) or UNFAITHFUL (1 or more errors)"""

PROMPT_EXPLAIN = """You are a strict fact-checker. Compare the SUMMARY against the ARTICLE.
Find factual claims in the SUMMARY that are NOT supported by the ARTICLE:
wrong names, numbers, dates, places, quotes, causal claims, invented details.
Do not penalize omissions, compression or style.

ARTICLE:
{article}

SUMMARY:
{summary}

For EACH error write one line:
ERROR: "<exact quote from the summary>" — <why the article does not support it>
Then finish with exactly these two lines:
ERRORS: <number of errors listed above>
VERDICT: FAITHFUL (0 errors) or UNFAITHFUL (1 or more errors)"""


def parse_verdict(text: str):
    m_err = re.search(r"ERRORS:\s*(\d+)", text)
    m_ver = re.search(r"VERDICT:\s*(UNFAITHFUL|FAITHFUL)", text, re.I)
    n_errors = int(m_err.group(1)) if m_err else None
    if m_ver:
        unfaithful = int(m_ver.group(1).upper() == "UNFAITHFUL")
    elif n_errors is not None:
        unfaithful = int(n_errors > 0)
    else:
        unfaithful = None
    return n_errors, unfaithful


def judge_one(model, tokenizer, article: str, summary: str,
              max_article_chars: int, max_new: int,
              template: str = PROMPT) -> str:
    prompt = template.format(article=article[:max_article_chars],
                             summary=summary)
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True)
    inp = tokenizer(chat, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inp.input_ids.shape[1]:],
                            skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+",
                    default=["qwen3b", "qwen7b", "mistral7b"],
                    help="модели-авторы рефератов")
    ap.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--judge-tag", default=None,
                    help="тег судьи в имени файла; по умолчанию выводится "
                         "из имени модели")
    ap.add_argument("--quant", default="fp16", choices=["fp16", "4bit"])
    ap.add_argument("--pred-dir", default=str(ROOT / "results"),
                    help="каталог с main_cnndm_<tag>_examples.csv")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-article-chars", type=int, default=6000)
    ap.add_argument("--max-new", type=int, default=None,
                    help="лимит токенов ответа; по умолчанию 64 для strict, "
                         "220 для explain")
    ap.add_argument("--prompt", choices=["strict", "explain"],
                    default="strict",
                    help="explain требует цитату и причину на каждую ошибку")
    args = ap.parse_args()
    template = PROMPT_EXPLAIN if args.prompt == "explain" else PROMPT
    max_new = args.max_new or (220 if args.prompt == "explain" else 64)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data, _ = load_task("cnndm", 0, 100)  # та же выборка, что у авторов
    articles = {i: data[i]["article"] for i in range(len(data))}

    model, tokenizer = load_model(args.judge, args.quant)
    low = args.judge.lower()
    if args.judge_tag:
        judge_tag = args.judge_tag
    elif "qwen2.5-7b" in low:
        judge_tag = "qwen7b"
    elif "mistral-7b" in low:
        judge_tag = "mistral7b"
    else:
        judge_tag = re.sub(r"[^a-z0-9]+", "", low.split("/")[-1])
    print(f"судья: {args.judge} (тег: {judge_tag})")

    for tag in args.tags:
        preds = pd.read_csv(Path(args.pred_dir) / f"main_cnndm_{tag}_examples.csv")
        if args.limit:
            preds = preds.head(args.limit)
        out_path = out_dir / f"faithfulness_{judge_tag}_{tag}.csv"
        done = pd.DataFrame()
        if out_path.exists():  # resume
            done = pd.read_csv(out_path)
            preds = preds[~preds.example_id.isin(done.example_id)]
            print(f"{tag}: resume, осталось {len(preds)}")
        rows = []
        for n, r in enumerate(preds.itertuples(), 1):
            raw = judge_one(model, tokenizer, articles[r.example_id],
                            r.prediction, args.max_article_chars, max_new,
                            template)
            n_errors, unfaithful = parse_verdict(raw)
            rows.append({"example_id": r.example_id, "n_errors": n_errors,
                         "unfaithful": unfaithful, "judge_response": raw})
            if n % 10 == 0 or n == len(preds):
                print(f"{tag}: {n}/{len(preds)}")
        res = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(out_path, index=False)
        rate = res.unfaithful.mean()
        print(f"{tag}: unfaithful {rate:.1%} (n={len(res)}, "
              f"не распарсено: {res.unfaithful.isna().sum()}) -> {out_path}")


if __name__ == "__main__":
    main()
