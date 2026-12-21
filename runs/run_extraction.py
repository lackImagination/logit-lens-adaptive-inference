"""
Сбор послойных метрик неопределённости для задачи (GPU).

Выход (в --out-dir):
- <prefix>_<tag>_steps.csv    — example_id, [turn,] step, layer, rel_depth,
                                token_id, 5 метрик (инкрементально, с resume);
- <prefix>_<tag>_examples.csv — тексты, метки качества (где есть эталон),
                                длины генераций.

Перед прогоном выполняется sanity-проверка логит-линзы; при её провале
скрипт останавливается. 7B в fp16 требует 2x16GB (device_map="auto").

Примеры:
  основной прогон:   --task gsm8k --tag qwen7b --model Qwen/Qwen2.5-7B-Instruct
  4-bit:             --task gsm8k --tag qwen7b_4bit --quant 4bit ...
  чистая валидация:  --task gsm8k --prefix val_gsm8k --offset 100 --limit 100 ...
  direct-контроль:   --task gsm8k --prefix direct_gsm8k --prompt-style direct
                     --max-new 32 ...
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evaluation import exact_match_contains, exact_match_strict, gsm8k_accuracy
from src.extraction import extract_layer_metrics, hidden_state_to_logits

SEED = 42
COT_PREFIX = ("Solve the following math problem step by step. "
              "End your answer with the final number.")
DIRECT_PREFIX = ("Solve the following math problem. "
                 "Answer with the final number only, no explanations.")
SUM_PREFIX = "Summarize the following article in 2-3 sentences.\n\n"
METRIC_COLS = ["entropy", "max_prob", "softmax_margin",
               "agreement_with_final", "saturation_consecutive"]
RESULTS = Path(__file__).resolve().parent.parent / "results"

# (датасет, конфиг, сплит, лимит по умолчанию, max_new по умолчанию)
TASKS = {
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext", "validation", 200, 32),
    "gsm8k": ("openai/gsm8k", "main", "test", 100, 256),
    "cnndm": ("abisee/cnn_dailymail", "3.0.0", "test", 100, 128),
}


def n_hidden_layers(model) -> int:
    n = getattr(model.config, "num_hidden_layers", None)
    if n is None:  # мультимодальные обёртки (Gemma): конфиг вложен
        n = model.config.text_config.num_hidden_layers
    return n


def load_model(model_name: str, quant: str = "fp16"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    kwargs = {}
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16)
    else:
        kwargs["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", **kwargs)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    return model, tokenizer


def sanity_lens(model, tokenizer) -> None:
    """Линза на последнем слое обязана воспроизвести реальные логиты.
    Критерий для fp16: argmax совпал, расхождение мало, двойная норма
    на порядки хуже."""
    p = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        tokenize=False, add_generation_prompt=True)
    inp = tokenizer(p, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inp, output_hidden_states=True)
    last_h = out.hidden_states[-1][:, -1, :].to(model.lm_head.weight.device)
    lens = hidden_state_to_logits(last_h, model, apply_final_norm=False)
    lens2 = hidden_state_to_logits(last_h, model, apply_final_norm=True)
    real = out.logits[:, -1, :].to(lens.device)
    d_ok = (lens - real).abs().max().item()
    d_bad = (lens2 - real).abs().max().item()
    same = lens.argmax(-1).item() == real.argmax(-1).item()
    print(f"sanity: d={d_ok:.2e} (fp16-норма), двойная {d_bad:.2e}, argmax: {same}")
    assert same and d_ok < 0.1 and d_bad > 10 * max(d_ok, 1e-8), "SANITY НЕ ПРОЙДЕН"
    print("SANITY OK")


def load_task(task: str, offset: int, limit: int | None):
    from datasets import load_dataset
    if task == "mtbench":
        return load_dataset("HuggingFaceH4/mt_bench_prompts", split="train"), 256
    name, config, split, default_limit, max_new = TASKS[task]
    ds = load_dataset(name, config, split=split).shuffle(seed=SEED)
    limit = limit or default_limit
    return ds.select(range(offset, offset + limit)), max_new


def label(task: str, pred: str, item) -> tuple:
    if task == "triviaqa":
        return (exact_match_contains(pred, item["answer"]["aliases"]),
                exact_match_strict(pred, item["answer"]["value"]))
    if task == "gsm8k":
        return gsm8k_accuracy(pred, item["answer"]), False
    return None, None  # mtbench, cnndm: метка качества считается отдельно


def make_prompt(task: str, item, prompt_style: str | None) -> str:
    if task == "triviaqa":
        return item["question"]
    if task == "gsm8k":
        prefix = DIRECT_PREFIX if prompt_style == "direct" else COT_PREFIX
        return prefix + "\n\n" + item["question"]
    if task == "cnndm":
        return SUM_PREFIX + item["article"]
    raise ValueError(task)  # mtbench обрабатывается отдельно


def run(task: str, model, tokenizer, tag: str,
        prefix: str | None = None, offset: int = 0, limit: int | None = None,
        prompt_style: str | None = None, max_new: int | None = None,
        out_dir: Path = RESULTS) -> None:
    data, default_max_new = load_task(task, offset, limit)
    max_new = max_new or default_max_new
    prefix = prefix or ("mtbench" if task == "mtbench" else f"main_{task}")
    steps_csv = out_dir / f"{prefix}_{tag}_steps.csv"
    ex_csv = out_dir / f"{prefix}_{tag}_examples.csv"

    step_cols = (["example_id", "turn"] if task == "mtbench" else ["example_id"]) + \
                ["step", "layer", "rel_depth", "token_id"] + METRIC_COLS
    ex_cols = {
        "triviaqa": ["example_id", "question", "reference", "prediction",
                     "label", "label_strict", "n_tokens"],
        "gsm8k": ["example_id", "question", "reference", "prediction",
                  "label", "label_strict", "n_tokens"],
        "cnndm": ["example_id", "reference", "prediction", "n_tokens"],
        "mtbench": ["example_id", "category", "question_1", "answer_1",
                    "question_2", "answer_2", "n_tokens_t1", "n_tokens_t2"],
    }[task]
    if not steps_csv.exists():
        pd.DataFrame(columns=step_cols).to_csv(steps_csv, index=False)
    if not ex_csv.exists():
        pd.DataFrame(columns=ex_cols).to_csv(ex_csv, index=False)

    done = set(pd.read_csv(ex_csv)["example_id"]) if ex_csv.stat().st_size > 100 else set()
    n0, t_start = len(done), time.perf_counter()
    for i in range(len(data)):
        if i in done:
            continue
        t0 = time.perf_counter()
        item = data[i]
        if task == "mtbench":
            q1, q2 = item["prompt"]
            r1 = extract_layer_metrics(model, tokenizer, q1,
                                       max_new_tokens=max_new, all_steps=True)
            history = [{"role": "user", "content": q1},
                       {"role": "assistant", "content": r1["text"]},
                       {"role": "user", "content": q2}]
            r2 = extract_layer_metrics(model, tokenizer, history,
                                       max_new_tokens=max_new, all_steps=True)
            for turn, r in [(1, r1), (2, r2)]:
                df = r["df"]
                df.insert(0, "turn", turn)
                df.insert(0, "example_id", i)
                df.to_csv(steps_csv, mode="a", header=False, index=False)
            ex_row = {"example_id": i, "category": item["category"],
                      "question_1": q1, "answer_1": r1["text"],
                      "question_2": q2, "answer_2": r2["text"],
                      "n_tokens_t1": int(r1["df"].step.max()) + 1,
                      "n_tokens_t2": int(r2["df"].step.max()) + 1}
        else:
            prompt = make_prompt(task, item, prompt_style)
            if task == "triviaqa":
                ref = item["answer"]["value"]
            elif task == "gsm8k":
                ref = item["answer"]
            else:  # cnndm
                ref = item["highlights"]
            res = extract_layer_metrics(model, tokenizer, prompt,
                                        max_new_tokens=max_new, all_steps=True)
            lab, lab_strict = label(task, res["text"], item)
            df = res["df"]
            df.insert(0, "example_id", i)
            df.to_csv(steps_csv, mode="a", header=False, index=False)
            if task == "cnndm":
                ex_row = {"example_id": i, "reference": ref,
                          "prediction": res["text"],
                          "n_tokens": int(df.step.max()) + 1}
            else:
                ex_row = {"example_id": i, "question": item["question"], "reference": ref,
                          "prediction": res["text"], "label": lab,
                          "label_strict": lab_strict, "n_tokens": int(df.step.max()) + 1}
        pd.DataFrame([ex_row]).to_csv(ex_csv, mode="a", header=False, index=False)
        if (i + 1) % 10 == 0 or i == 0:
            n_proc = max(i + 1 - n0, 1)
            eta = (time.perf_counter() - t_start) / n_proc * (len(data) - i - 1) / 60
            print(f"[{prefix} {i + 1}/{len(data)}] {time.perf_counter() - t0:.1f}с | ~{eta:.0f} мин")
    if task in ("triviaqa", "gsm8k"):
        acc = pd.read_csv(ex_csv)["label"].mean()
        print(f"{prefix}_{tag} ГОТОВО, accuracy = {acc:.1%}")
    else:
        print("готово:", steps_csv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", nargs="+",
                    choices=["triviaqa", "gsm8k", "cnndm", "mtbench"], required=True,
                    help="одна или несколько задач (модель загружается один раз)")
    ap.add_argument("--model", required=True, help="HF-идентификатор модели")
    ap.add_argument("--tag", required=True, help="короткий тег для имён файлов")
    ap.add_argument("--quant", choices=["fp16", "4bit"], default="fp16")
    ap.add_argument("--prefix", default=None,
                    help="префикс имён выходных файлов (по умолчанию main_<task>)")
    ap.add_argument("--offset", type=int, default=0,
                    help="смещение в перемешанном (seed=42) сплите")
    ap.add_argument("--limit", type=int, default=None,
                    help="сколько примеров взять (по умолчанию — вся выборка задачи)")
    ap.add_argument("--prompt-style", choices=["cot", "direct"], default=None,
                    help="только для gsm8k: direct — ответ без рассуждения")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--out-dir", default=str(RESULTS))
    args = ap.parse_args()

    model, tokenizer = load_model(args.model, args.quant)
    sanity_lens(model, tokenizer)
    for task in args.task:
        run(task, model, tokenizer, args.tag, args.prefix,
            args.offset, args.limit, args.prompt_style, args.max_new,
            Path(args.out_dir))
