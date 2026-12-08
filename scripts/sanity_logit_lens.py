"""
Sanity-проверка ядра извлечения.

Тест 1 (главный): логит-линза на последнем слое обязана воспроизвести
настоящие логиты модели из обычного forward-прохода. Заодно проверяет,
что последний hidden state в HF уже нормирован: при повторном применении
нормы логиты должны разойтись.

Тест 2: extract_layer_metrics на двух простых вопросах — структура таблицы,
отсутствие NaN вне saturation слоя 0, адекватность значений.

Модель: Qwen/Qwen2.5-0.5B-Instruct (крошечная, работает на CPU).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.extraction import extract_layer_metrics, hidden_state_to_logits

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TOL = 1e-3  # допуск на сравнение логитов (float32 на CPU)


def test_lens_reproduces_logits(model, tokenizer) -> None:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)

    real_logits = out.logits[:, -1, :]  # [1, vocab] — настоящие логиты
    last_hidden = out.hidden_states[-1][:, -1, :]

    # Вариант А: последний hidden state уже нормирован -> норму НЕ применяем
    lens_no_norm = hidden_state_to_logits(last_hidden, model, apply_final_norm=False)
    # Вариант Б: применяем норму повторно (должно разойтись)
    lens_double_norm = hidden_state_to_logits(last_hidden, model, apply_final_norm=True)

    diff_no_norm = (lens_no_norm - real_logits).abs().max().item()
    diff_double = (lens_double_norm - real_logits).abs().max().item()

    print(f"[тест 1] max|линза без нормы - реальные логиты| = {diff_no_norm:.2e}")
    print(f"[тест 1] max|линза с двойной нормой - реальные| = {diff_double:.2e}")

    assert diff_no_norm < TOL, (
        "Линза на последнем слое НЕ воспроизводит реальные логиты — "
        "возможно, в этой версии transformers последний hidden state не "
        "нормирован; проверить apply_final_norm."
    )
    assert diff_double > TOL, (
        "Двойная норма не меняет логиты — подозрительно, проверить реализацию."
    )
    print("[тест 1] OK: последний hidden state уже нормирован, линза корректна\n")


def test_extraction_pipeline(model, tokenizer) -> None:
    prompts = [
        "What is the capital of France?",
        "Who wrote the novel 'War and Peace'?",
    ]
    for p in prompts:
        res = extract_layer_metrics(
            model, tokenizer, p, max_new_tokens=10, all_steps=False
        )
        df = res["df"]
        print(f"[тест 2] вопрос: {p}")
        print(f"[тест 2] ответ модели: {res['text']!r}")
        print(
            f"[тест 2] строк в таблице: {len(df)} (1 шаг x "
            f"{df['layer'].nunique()} позиций: эмбеддинг + слои)"
        )
        # NaN допустимы только в saturation_consecutive на слое 0
        nan_mask = df.drop(columns=["saturation_consecutive"]).isna().any(axis=1)
        assert not nan_mask.any(), "NaN вне saturation_consecutive слоя 0"
        assert df.loc[df.layer == 0, "saturation_consecutive"].isna().all()
        assert df.loc[df.layer > 0, "saturation_consecutive"].notna().all()
        # agreement на последнем слое обязан быть 1.0 (линза == финал)
        last_layer = df["layer"].max()
        assert (df.loc[df.layer == last_layer, "agreement_with_final"] == 1.0).all()
        print(df[df.layer.isin([0, 1, last_layer])].round(3).to_string(index=False))
        print("[тест 2] OK\n")


if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"Загружаю {MODEL_NAME} (CPU, float32)...\n")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    model.eval()

    test_lens_reproduces_logits(model, tokenizer)
    test_extraction_pipeline(model, tokenizer)
    print("Все sanity-проверки пройдены.")
