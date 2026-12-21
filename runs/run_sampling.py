"""
Сэмплирование k CoT-путей на GSM8K (self-consistency, GPU).

Для каждого примера генерируется k цепочек с температурой — данные для
адаптивного сэмплирования (гейт по неопределённости выделяет k путей
неуверенным примерам) и для анализа ASC/utility.

Выход (в --out-dir): <prefix><tag>.csv — example_id, question, reference,
sample_idx, prediction, n_tokens (инкрементально, с resume).

Пример (основные 100): --tag qwen7b --model Qwen/Qwen2.5-7B-Instruct
Пример (валидация):  --tag qwen7b --prefix val_gsm8k_samples16_
                     --offset 100 --limit 100 ...
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch

from runs.run_extraction import COT_PREFIX, SEED, load_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def gen_samples(model, tokenizer, prompt: str, k: int, temperature: float,
                top_p: float, max_new: int):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, do_sample=True, temperature=temperature, top_p=top_p,
            max_new_tokens=max_new, num_return_sequences=k,
            pad_token_id=tokenizer.eos_token_id)
    n_in = inputs["input_ids"].shape[1]
    texts, lens = [], []
    for seq in out:
        new = seq[n_in:]
        texts.append(tokenizer.decode(new, skip_special_tokens=True))
        lens.append(int((new != tokenizer.pad_token_id).sum()))
    return texts, lens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--prefix", default="gsm8k_samples16_")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--quant", choices=["fp16", "4bit"], default="fp16")
    ap.add_argument("--out-dir", default=str(RESULTS))
    args = ap.parse_args()

    from datasets import load_dataset

    out_csv = Path(args.out_dir) / f"{args.prefix}{args.tag}.csv"
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED)
    ds = ds.select(range(args.offset, args.offset + args.limit))

    done = set()
    if out_csv.exists() and out_csv.stat().st_size > 100:
        done = set(pd.read_csv(out_csv).example_id.unique())
    if len(done) >= len(ds):
        print(f"{args.tag}: уже готово ({len(done)} примеров), пропуск")
        return

    model, tokenizer = load_model(args.model, args.quant)
    print("загружена:", args.model, "| уже есть примеров:", len(done))

    t_start = time.perf_counter()
    for i in range(len(ds)):
        if i in done:
            continue
        t0 = time.perf_counter()
        item = ds[i]
        texts, lens = gen_samples(model, tokenizer,
                                  COT_PREFIX + "\n\n" + item["question"],
                                  args.k, args.temperature, args.top_p,
                                  args.max_new)
        rows = [{"example_id": i, "question": item["question"],
                 "reference": item["answer"], "sample_idx": j,
                 "prediction": t, "n_tokens": n}
                for j, (t, n) in enumerate(zip(texts, lens))]
        pd.DataFrame(rows).to_csv(
            out_csv, mode="a", index=False, header=not out_csv.exists())
        if (i + 1) % 10 == 0 or i == 0:
            n_proc = max(i + 1 - len(done), 1)
            eta = (time.perf_counter() - t_start) / n_proc * (len(ds) - i - 1) / 60
            print(f"[samples {i + 1}/{len(ds)}] {time.perf_counter() - t0:.1f}с | ~{eta:.0f} мин")
    print(f"{args.prefix}{args.tag} ГОТОВО ->", out_csv)


if __name__ == "__main__":
    main()
