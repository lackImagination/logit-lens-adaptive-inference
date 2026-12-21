"""
Извлечение метрик неопределённости из промежуточных слоёв LLM.

Приём "logit lens": проекция hidden state промежуточного слоя через
LM head модели (+ финальный norm) даёт распределение по словарю, как если
бы генерация остановилась на этом слое. См. раздел 1.2 и 1.5 НИР.

Набор метрик — по решениям из дневника (запись 2026-09-17 "метрики
неопределённости"):
- entropy, max_prob, softmax_margin     — через логит-линзу (группа А);
- agreement_with_final                  — через логит-линзу (группа Б);
- saturation_consecutive                — БЕЗ логит-линзы, косинус между
                                          hidden states соседних слоёв (CALM).

EigenScore — отдельный механизм (K сэмплов), здесь не реализован.
Patience — постобработка поверх agreement/saturation, здесь не реализована.

ВАЖНО про финальную норму (дневник, тех. заметки 2026-10-12): в HF у моделей
семейств Qwen2/Llama/Mistral последний элемент hidden_states УЖЕ прошёл
финальную RMSNorm, остальные — нет. Поэтому норма применяется ко всем слоям,
КРОМЕ последнего (флаг apply_final_norm). Это проверяется sanity-тестом
(scripts/sanity_logit_lens.py): линза на последнем слое обязана в точности
воспроизвести настоящие логиты модели.
"""

from typing import Dict, List, Optional

import pandas as pd
import torch
import torch.nn.functional as F


def _final_norm(model):
    """
    Находит финальный RMSNorm модели. У плотных текстовых моделей
    (Qwen2/Llama/Mistral/Phi/Falcon) это model.model.norm; у мультимодальных
    обёрток (Gemma 3/4 — ForConditionalGeneration) языковая часть лежит
    глубже: model.model.language_model.norm.
    """
    for path in ("model.norm", "model.language_model.norm"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError(
        "финальная RMSNorm не найдена — добавь путь для этой архитектуры"
    )


def _logit_softcapping(model):
    """
    Возвращает порог softcap финальных логитов, если модель его применяет
    (Gemma 2/3/4: logits -> cap * tanh(logits / cap)), иначе None.
    У мультимодальных обёрток параметр лежит в config.text_config.
    """
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        cap = getattr(cfg, "final_logit_softcapping", None) if cfg is not None else None
        if cap:
            return float(cap)
    return None


def hidden_state_to_logits(
    hidden_state: torch.Tensor,
    model,
    apply_final_norm: bool = True,
) -> torch.Tensor:
    """
    Проецирует hidden state одного слоя в logits через LM head модели.

    Args:
        hidden_state: [..., hidden_dim] — hidden state одного слоя
        model: объект transformers-модели (нужны финальный norm и model.lm_head)
        apply_final_norm: применять ли финальный RMSNorm перед lm_head.
            True для всех промежуточных слоёв; False для последнего элемента
            hidden_states (он в HF уже нормирован, двойное применение исказит
            распределение).

    Returns:
        logits: [..., vocab_size]; если у модели есть softcap финальных
            логитов (Gemma), он применяется — линза эмулирует настоящий
            выход модели.
    """
    if apply_final_norm:
        hidden_state = _final_norm(model)(hidden_state)
    logits = model.lm_head(hidden_state)
    cap = _logit_softcapping(model)
    if cap is not None:
        logits = cap * torch.tanh(logits.float() / cap)
    return logits


def compute_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Энтропия распределения (формула 1 из НИР): H = -sum_t p(t) * ln p(t).

    Натуральный логарифм; основание на корреляционный анализ не влияет.
    log(0) обрабатывается через clamp_min(eps).
    """
    logp = torch.log(probs.clamp_min(eps))
    return -(probs * logp).sum(dim=-1)


def compute_max_prob(probs: torch.Tensor) -> torch.Tensor:
    """Максимальная вероятность токена в распределении (max probability)."""
    return probs.max(dim=-1).values


def compute_softmax_margin(probs: torch.Tensor) -> torch.Tensor:
    """Softmax margin по CALM: top1 - top2 вероятностей. Бесплатно поверх той
    же softmax-проекции, что max_prob (дневник, запись о метриках)."""
    top2 = probs.topk(2, dim=-1).values
    return top2[..., 0] - top2[..., 1]


def compute_saturation_consecutive(
    hidden_current: torch.Tensor,
    hidden_previous: torch.Tensor,
) -> torch.Tensor:
    """
    Hidden-state saturation по CALM: косинусное сходство hidden state
    ТЕКУЩЕГО и ПРЕДЫДУЩЕГО слоёв. Без логит-линзы вообще — почти бесплатная
    метрика, главный кандидат на практический сигнал (дневник, записи
    о стоимости сигнала).
    """
    return F.cosine_similarity(
        hidden_current.float(), hidden_previous.float(), dim=-1
    )


def compute_agreement_with_final(
    logits_layer: torch.Tensor, logits_final: torch.Tensor
) -> torch.Tensor:
    """
    Совпадение argmax-предсказания слоя с предсказанием финального слоя
    (0.0 или 1.0). Early-exit практика в духе DeeBERT. Не путать с
    saturation_consecutive — это разные определения (дневник, 2026-09-17).
    """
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
        prompt: строка (без служебной разметки) ИЛИ список сообщений
            [{"role": ..., "content": ...}, ...] — для многоходового диалога
            (направление 2, MT-Bench).
        max_new_tokens: длина генерации.
        all_steps: False — метрики только для ПЕРВОГО сгенерированного токена
            (самый дешёвый вариант, достаточен для TriviaQA и пилота на
            избыточность); True — для всех шагов (нужно для GSM8K/CNN-DM).
        use_chat_template: обернуть prompt в chat template instruct-модели.

    Returns:
        {"df": pandas.DataFrame со строками (step, layer) и колонками метрик,
         "text": сгенерированный текст без промпта,
         "prompt": итоговый текст промпта после chat template}

    Формат df (длинный, см. дневник 2026-10-12): колонки
    step, layer, rel_depth, token_id, entropy, max_prob, softmax_margin,
    agreement_with_final, saturation_consecutive (NaN для слоя 0 — нет
    предыдущего слоя).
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
            do_sample=False,  # greedy — основные прогоны (дневник, тех. заметки)
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

    # out.hidden_states: кортеж длины n_steps; каждый элемент — кортеж из
    # (n_layers + 1) тензоров. Шаг 0: [batch, prompt_len, hidden] — берём
    # последнюю позицию; шаги 1+: [batch, 1, hidden] (дневник, тех. заметки).
    records: List[Dict] = []
    n_layers_plus_embed = len(out.hidden_states[0])
    n_layers = n_layers_plus_embed - 1  # слой 0 — эмбеддинги

    # При device_map="auto" (7B на 2xGPU) hidden state слоя лежит на
    # устройстве СВОЕГО слоя, а norm/lm_head — на устройстве последнего.
    # Переносим всё на устройство lm_head перед вычислениями.
    lens_device = model.lm_head.weight.device

    steps = range(len(out.hidden_states)) if all_steps else range(1)
    for step_idx in steps:
        step_hs = out.hidden_states[step_idx]
        token_id = int(out.sequences[0, prompt_len + step_idx])

        # Предсказание финального слоя — для agreement_with_final.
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
                    # относительная глубина для сравнения моделей с разным
                    # числом слоёв (дневник, запись о выборе моделей)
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
