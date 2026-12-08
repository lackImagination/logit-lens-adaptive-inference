"""
Оценка качества финального ответа модели.

Для TriviaQA — два варианта метки: строгое совпадение после нормализации
(exact_match_strict) и вхождение эталона в ответ (exact_match_contains,
стандартная практика для instruct-моделей, отвечающих предложением).
Оба сохраняются, выбор — на этапе анализа.

Для GSM8K — извлечение финального числа из ответа и сравнение с эталоном
(оценивается только финальный ответ, не промежуточные шаги рассуждения).
"""

import re
import string
from typing import List, Optional, Union

_ARTICLES = {"a", "an", "the"}


def normalize_answer(s: str) -> str:
    """Нормализация строк для сравнения ответов (стандартная для QA):
    нижний регистр, без пунктуации, без артиклей, схлопнутые пробелы."""
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = " ".join(w for w in s.split() if w not in _ARTICLES)
    return s


def exact_match_strict(prediction: str, reference: str) -> bool:
    """Строгое точное совпадение после нормализации.
    Для ответов-предложений почти всегда False."""
    return normalize_answer(prediction) == normalize_answer(reference)


def exact_match_contains(prediction: str, aliases: List[str]) -> bool:
    """Вхождение хотя бы одного нормализованного алиаса эталона в
    нормализованный ответ модели."""
    pred = normalize_answer(prediction)
    return any(normalize_answer(a) in pred for a in aliases if a.strip())


_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_final_number(text: str) -> Optional[float]:
    """Последнее число в тексте (для GSM8K: финальный ответ идёт в конце).
    Запятые-разделители тысяч удаляются ('1,000' -> 1000)."""
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    return float(matches[-1].replace(",", ""))


def gsm8k_accuracy(prediction: str, reference_answer: Union[str, float]) -> bool:
    """
    Извлечь финальное число из ответа модели и сравнить с эталоном.

    reference_answer: число или строка эталона GSM8K формата '... #### N'.
    """
    pred = extract_final_number(prediction)
    if pred is None:
        return False
    if isinstance(reference_answer, str):
        # эталон GSM8K: решение + '#### N' в конце
        ref_text = reference_answer.split("####")[-1]
        ref = extract_final_number(ref_text)
        if ref is None:
            raise ValueError(f"не удалось извлечь число из эталона: {reference_answer!r}")
    else:
        ref = float(reference_answer)
    return abs(pred - ref) < 1e-6
