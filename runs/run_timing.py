"""
Замер цены проверки (логит-линза) в режиме декодирования.

Синхронизация всех устройств; перенос hidden state на устройство lm_head
включён в цену проверки (реалистично при мульти-GPU).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from runs.run_extraction import load_model, n_hidden_layers
from src.extraction import hidden_state_to_logits

RESULTS = Path(__file__).resolve().parent.parent / "results"


def sync_all() -> None:
    # torch.cuda.synchronize() без аргументов ждёт только текущее устройство;
    # при device_map="auto" на 2xGPU этого недостаточно
    for d in range(torch.cuda.device_count()):
        torch.cuda.synchronize(d)


def timeit(fn, n=30, warmup=10):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        sync_all()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync_all()
    return (time.perf_counter() - t0) / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=str(RESULTS))
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    inp = tokenizer("word " * 64, return_tensors="pt").to(model.device)
    with torch.no_grad():
        o = model(**inp, use_cache=True, output_hidden_states=True)
    past = o.past_key_values
    last = o.logits[:, -1:, :].argmax(-1).to(model.device)
    hid = o.hidden_states[len(o.hidden_states) // 2][:, -1, :]
    lens_dev = model.lm_head.weight.device
    n_layers = n_hidden_layers(model)

    t_step = timeit(lambda: model(input_ids=last, past_key_values=past,
                                  use_cache=True))

    def one_check():
        h = hid.to(lens_dev)  # перенос — часть честной цены проверки
        logits = hidden_state_to_logits(h, model, apply_final_norm=True)
        return torch.softmax(logits.float(), dim=-1)

    t_check = timeit(one_check)
    t_layer = t_step / n_layers
    report = (f"модель: {args.model}\n"
              f"слоёв: {n_layers}\n"
              f"decode-шаг: {t_step * 1000:.1f} мс\n"
              f"оценка слоя: {t_layer * 1000:.2f} мс\n"
              f"проверка (перенос+норма+lm_head+softmax): {t_check * 1000:.2f} мс\n"
              f"цена проверки в слоях: {t_check / t_layer:.2f}\n")
    print(report)
    out = Path(args.out_dir) / f"timing_{args.tag}_v2.txt"
    out.write_text(report)
    print("сохранено:", out)


if __name__ == "__main__":
    main()
