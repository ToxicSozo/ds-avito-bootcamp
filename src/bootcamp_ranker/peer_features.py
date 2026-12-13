"""Сравнения pctr объекта в поисках одного дня без использования меток.

Это пакетный признак: должны быть доступны все показы кандидатов за день
предсказания. Он не является онлайн-признаком, вычисляемым до конца дня.
"""

import numpy as np
import pandas as pd


PEER_COLUMNS = ["item_day_peer_count"] + [
    f"item_day_{signal}_{stat}"
    for signal in ("logit", "centered")
    for stat in ("mean_delta", "max_delta", "std", "percentile")
]


def peer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Сохраняет порядок строк; использует идентификаторы, день и pctr, но не target.

    Средние разности и перцентили сравнивают с другими показами. Максимальные
    разности используют максимум группы за день, включая текущую строку. Для
    одиночных показов число соседей равно нулю, а остальные статистики отсутствуют.
    """
    if frame[["search_id", "item_id"]].duplicated().any():
        raise ValueError("Peer features require unique candidate pairs")
    if frame.groupby("search_id").day.nunique(dropna=False).gt(1).any():
        raise ValueError("A search must belong to exactly one day")
    score = pd.to_numeric(frame.pctr, errors="raise").astype(float)
    if not np.isfinite(score).all() or not score.between(0, 1).all():
        raise ValueError("pctr must be finite and in [0, 1]")
    clipped = score.clip(1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped))
    work = frame[["item_id", "day"]].copy()
    work["logit"] = logit
    work["centered"] = logit - logit.groupby(frame.search_id, sort=False).transform("mean")
    grouped = work.groupby(["item_id", "day"], sort=False, dropna=False)
    count = grouped.logit.transform("size")
    peers = (count - 1).where(count.gt(1))
    result = pd.DataFrame({"item_day_peer_count": count - 1}, index=frame.index)
    for signal in ("logit", "centered"):
        values = work[signal]
        group = grouped[signal]
        prefix = f"item_day_{signal}_"
        result[prefix + "mean_delta"] = values - (group.transform("sum") - values) / peers
        result[prefix + "max_delta"] = (values - group.transform("max")).where(count.gt(1))
        result[prefix + "std"] = group.transform("std")
        # Доля других показов ниже этой оценки; равные учитываются с весом 0,5.
        result[prefix + "percentile"] = (group.rank(method="average") - 1) / peers
    return result[PEER_COLUMNS].astype("float32")
