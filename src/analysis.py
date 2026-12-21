"""
Корреляционный анализ метрик неопределённости и качества ответа.
Ожидает на входе pandas.DataFrame с колонками вроде
["example_id", "layer", "entropy", "max_prob", "saturation", "quality"].
"""

from typing import Literal

import pandas as pd


def correlation_by_layer(
    df: pd.DataFrame,
    metric_col: str,
    quality_col: str = "quality",
    method: Literal["pearson", "spearman"] = "spearman",
) -> pd.DataFrame:
    """
    Для каждого слоя считает корреляцию между метрикой неопределённости
    (на этом слое) и качеством финального ответа по всем примерам.

    Возвращает DataFrame с колонками ["layer", "correlation"].
    """
    out = (
        df.groupby("layer")
        .apply(lambda g: g[metric_col].corr(g[quality_col], method=method),
               include_groups=False)
        .reset_index(name="correlation")
    )
    return out


def context_effect(turns: pd.DataFrame, metric_col: str = "entropy") -> pd.DataFrame:
    """
    Направление 2 из плана: связь неопределённости текущего шага диалога
    с неопределённостью предыдущего шага.

    Вход: DataFrame с колонками example_id, turn, layer и метриками —
    по строке на (example_id, turn, layer); метрика уже агрегирована по
    шагам внутри хода (например, среднее).

    Для каждого слоя считает корреляцию Спирмена между метрикой хода 2 и
    метрикой хода 1 по всем диалогам. Возвращает ["layer", "correlation",
    "n"].
    """
    t1 = turns[turns.turn == 1].set_index(["example_id", "layer"])[metric_col]
    t2 = turns[turns.turn == 2].set_index(["example_id", "layer"])[metric_col]
    joined = pd.concat([t1.rename("m1"), t2.rename("m2")], axis=1).dropna()
    rows = []
    for layer, g in joined.groupby("layer"):
        rows.append({
            "layer": layer,
            "correlation": g["m1"].corr(g["m2"], method="spearman"),
            "n": len(g),
        })
    return pd.DataFrame(rows)
