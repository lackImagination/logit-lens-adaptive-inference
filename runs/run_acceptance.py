"""
Условный acceptance: тексты малой модели глазами большой (GPU).

Малая модель жадно решает те же 100 примеров GSM8K (seed=42), затем
большая в режиме teacher forcing оценивает эти тексты: условный
acceptance = доля позиций, где argmax большой совпадает с фактическим
токеном малой. Статистика, которую давало бы спекулятивное декодирование
малая->большая; нужна для проверки связи acceptance с пробой
неопределённости малой модели.

Требование: у пары моделей общий токенизатор (Qwen2.5-3B/7B — общий).
Выход (в --out-dir): conditional_acceptance<suffix>.csv — example_id,
n_tokens, acceptance, acc_pos0..4 (acceptance по бинам позиции).
Инкрементально, с resume.
"""

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch

from runs.run_extraction import COT_PREFIX, SEED, load_model

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--large", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--suffix", default="", help="суффикс имени выходного файла")
    ap.add_argument("--out-dir", default=str(RESULTS))
    args = ap.parse_args()

    from datasets import load_dataset

    out_csv = Path(args.out_dir) / f"conditional_acceptance{args.suffix}.csv"
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=SEED)
    ds = ds.select(range(100))

    done = set()
    if out_csv.exists() and out_csv.stat().st_size > 100:
        done = set(pd.read_csv(out_csv).example_id.unique())
        print("уже есть примеров:", len(done))
    todo = [i for i in range(len(ds)) if i not in done]
    if not todo:
        print("все примеры уже обработаны")
        return

    # фаза 1: жадная генерация малой моделью
    tok_s, model = None, None
    model, tok_s = load_model(args.small)
    print("загружена (малая):", args.small)
    gens = {}
    with torch.no_grad():
        for i in todo:
            item = ds[i]
            prompt = COT_PREFIX + "\n\n" + item["question"]
            inputs = tok_s.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True, add_generation_prompt=True,
                return_tensors="pt", return_dict=True).to(model.device)
            out = model.generate(**inputs, do_sample=False,
                                 max_new_tokens=args.max_new,
                                 pad_token_id=tok_s.eos_token_id)
            gens[i] = {"prompt_ids": inputs["input_ids"][0].tolist(),
                       "gen_ids": out[0, inputs["input_ids"].shape[1]:].tolist()}
            if i % 20 == 0:
                print(f"[генерация] пример {i}/100")
    del model, tok_s
    gc.collect()
    torch.cuda.empty_cache()

    # фаза 2: скоринг большой моделью (teacher forcing)
    model, tok_l = load_model(args.large)
    print("загружена (большая):", args.large)
    with torch.no_grad():
        for i in todo:
            ids = gens[i]["prompt_ids"] + gens[i]["gen_ids"]
            t = torch.tensor([ids]).to(model.device)
            logits = model(t).logits[0]                 # [seq, vocab]
            n_p = len(gens[i]["prompt_ids"])
            pred = logits[n_p - 1:-1].argmax(-1)        # предсказание следующего
            actual = torch.tensor(gens[i]["gen_ids"]).to(model.device)
            n = min(len(pred), len(actual))
            hits = (pred[:n] == actual[:n]).float()
            bins = torch.tensor_split(hits, 5)          # по позиции в генерации
            row = {"example_id": i, "n_tokens": n,
                   "acceptance": hits.mean().item()}
            for b, part in enumerate(bins):
                row[f"acc_pos{b}"] = part.mean().item() if len(part) else None
            pd.DataFrame([row]).to_csv(
                out_csv, mode="a", index=False, header=not out_csv.exists())
            if i % 20 == 0:
                print(f"[скоринг] пример {i}/100")
    print("готово ->", out_csv)


if __name__ == "__main__":
    main()
