"""
Извлечение метрик неопределённости из промежуточных слоёв LLM.

Логит-линза: проекция hidden state промежуточного слоя через финальную
норму и LM head даёт распределение по словарю, как если бы генерация
остановилась на этом слое.

Метрики: entropy, max_prob, softmax_margin, agreement_with_final — через
логит-линзу; saturation_consecutive — косинусное сходство hidden states
соседних слоёв (CALM), без линзы.

В HF у моделей семейств Qwen2/Llama/Mistral последний элемент hidden_states
уже прошёл финальную RMSNorm, остальные — нет. Поэтому норма применяется
ко всем слоям, кроме последнего (флаг apply_final_norm). Проверяется
sanity-тестом (scripts/sanity_logit_lens.py).
"""

from typing import Dict, List, Optional

import pandas as pd
import torch
import torch.nn.functional as F


def hidden_state_to_logits(
    hidden_state: torch.Tensor,
    model,
    apply_final_norm: bool = True,
) -> torch.Tensor:
    """
    Проецирует hidden state одного слоя в logits через LM head модели.

    Args:
        hidden_state: [..., hidden_dim] — hidden state одного слоя
        model: объект transformers-модели (нужны model.model.norm и model.lm_head)
        apply_final_norm: применять ли финальный RMSNorm перед lm_head.
            True для всех промежуточных слоёв; False для последнего элемента
            hidden_states (он в HF уже нормирован, двойное применение исказит
            распределение).

    Returns:
        logits: [..., vocab_size]
    """
    if apply_final_norm:
        hidden_state = model.model.norm(hidden_state)
    return model.lm_head(hidden_state)


def compute_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Энтропия распределения: H = -sum_t p(t) * ln p(t).
    log(0) обрабатывается через clamp_min(eps)."""
    logp = torch.log(probs.clamp_min(eps))
    return -(probs * logp).sum(dim=-1)


def compute_max_prob(probs: torch.Tensor) -> torch.Tensor:
    """Максимальная вероятность токена в распределении (max probability)."""
    return probs.max(dim=-1).values


def compute_softmax_margin(probs: torch.Tensor) -> torch.Tensor:
    """Softmax margin по CALM: top1 - top2 вероятностей. Считается бесплатно
    поверх той же softmax-проекции, что max_prob."""
    top2 = probs.topk(2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def compute_saturation_consecutive(
    hidden_current: torch.Tensor,
    hidden_previous: torch.Tensor,
) -> torch.Tensor:
    """Hidden-state saturation по CALM: косинусное сходство hidden state
    текущего и предыдущего слоёв. Без логит-линзы — почти бесплатная метрика."""
    return F.cosine_similarity(
        hidden_current.float(), hidden_previous.float(), dim=-1
    )


def compute_agreement_with_final(
    logits_layer: torch.Tensor, logits_final: torch.Tensor
) -> torch.Tensor:
    """Совпадение argmax-предсказания слоя с предсказанием финального слоя
    (0.0 или 1.0). Early-exit практика в духе DeeBERT."""
    return (
        logits_layer.argmax(dim=-1) == logits_final.argmax(dim=-1)
    ).float()


def extract_layer_metrics(
    model,
    tokenizer,
    prompt,
    max_new_tokens: int = 50,
    all_steps: bool = False,
    use_chat_template: bool = True,
) -> Dict:
    """
    Основной пайплайн: генерирует ответ на prompt (greedy), для каждого
    сгенерированного токена и каждого слоя вычисляет метрики неопределённости.

    Args:
        prompt: строка ИЛИ список сообщений
            [{"role": ..., "content": ...}, ...] — для многоходового диалога.
        max_new_tokens: длина генерации.
        all_steps: False — метрики только для первого сгенерированного
            токена; True — для всех шагов.
        use_chat_template: обернуть prompt в chat template instruct-модели.

    Returns:
        {"df": pandas.DataFrame со строками (step, layer) и колонками
         step, layer, rel_depth, token_id и 5 метрик (saturation_consecutive
         = NaN для слоя 0 — нет предыдущего слоя),
         "text": сгенерированный текст без промпта,
         "prompt": итоговый текст промпта после chat template}
    """
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = (
            prompt if isinstance(prompt, list)
            else [{"role": "user", "content": prompt}]
        )
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        assert isinstance(prompt, str), "без chat template prompt должен быть строкой"
        text = prompt

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

    # out.hidden_states: кортеж длины n_steps; каждый элемент — кортеж из
    # (n_layers + 1) тензоров. Шаг 0: [batch, prompt_len, hidden] — берём
    # последнюю позицию; шаги 1+: [batch, 1, hidden].
    records: List[Dict] = []
    n_layers_plus_embed = len(out.hidden_states[0])
    n_layers = n_layers_plus_embed - 1  # слой 0 — эмбеддинги

    # При device_map="auto" (7B на 2xGPU) hidden state слоя лежит на
    # устройстве своего слоя, а norm/lm_head — на устройстве последнего.
    # Переносим всё на устройство lm_head перед вычислениями.
    lens_device = model.lm_head.weight.device

    steps = range(len(out.hidden_states)) if all_steps else range(1)
    for step_idx in steps:
        step_hs = out.hidden_states[step_idx]
        token_id = int(out.sequences[0, prompt_len + step_idx])

        # Последний элемент hidden_states уже нормирован — норму не применяем.
        final_h = step_hs[-1][:, -1, :].to(lens_device)
        final_logits = hidden_state_to_logits(final_h, model, apply_final_norm=False)

        for layer_idx, hs in enumerate(step_hs):
            h = hs[:, -1, :].to(lens_device)
            is_last = layer_idx == n_layers_plus_embed - 1
            logits = hidden_state_to_logits(h, model, apply_final_norm=not is_last)
            probs = F.softmax(logits.float(), dim=-1)

            if layer_idx >= 1:
                sat = compute_saturation_consecutive(
                    h, step_hs[layer_idx - 1][:, -1, :].to(lens_device)
                ).item()
            else:
                sat = float("nan")

            records.append(
                {
                    "step": step_idx,
                    "layer": layer_idx,
                    # относительная глубина — для сравнения моделей
                    # с разным числом слоёв
                    "rel_depth": layer_idx / n_layers,
                    "token_id": token_id,
                    "entropy": compute_entropy(probs).item(),
                    "max_prob": compute_max_prob(probs).item(),
                    "softmax_margin": compute_softmax_margin(probs).item(),
                    "agreement_with_final": compute_agreement_with_final(
                        logits, final_logits
                    ).item(),
                    "saturation_consecutive": sat,
                }
            )

    generated_ids = out.sequences[0, prompt_len:]
    return {
        "df": pd.DataFrame.from_records(records),
        "text": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "prompt": text,
    }
