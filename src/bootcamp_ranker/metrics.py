"""Точная локальная копия документированной метрики ранжирования соревнования.

Метрика намеренно использует линейные веса (0, 1, 3). При равенстве прогнозов
порядок определяется строковым идентификатором объекта, как в официальном упаковщике.
В итоговое среднее входят только поиски с положительным действием.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd


def ndcg_per_search(
    frame: pd.DataFrame,
    score_col: str = "score",
    target_col: str = "target",
    k: int = 10,
) -> pd.DataFrame:
    """Вернуть search_id, dcg, idcg и ndcg в порядке первого появления поисков.

    Значение ndcg равно NaN для поисков без действий. Сохранение этих строк в
    диагностической таблице показывает правило их исключения в соревновании.
    Реализация выполняет одну глобальную сортировку и групповые редукции NumPy,
    не вызывая функцию Python для каждого поиска.

    Оптимизированный расчёт идеального DCG опирается на документированный набор
    целевых значений {0, 1, 3}; другие метки отклоняются, а не трактуются иначе.
    """
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("column names must be unique")
    required = {"search_id", "item_id", score_col, target_col}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing metric columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("metric input must contain at least one row")

    identifiers = frame[["search_id", "item_id"]]
    if identifiers.isna().any().any():
        raise ValueError("search_id and item_id must not be missing")
    identifiers = identifiers.astype("string")
    if identifiers.eq("").any().any():
        raise ValueError("search_id and item_id must not be empty")
    if identifiers.duplicated().any():
        raise ValueError("each search_id,item_id pair must occur exactly once")

    scores = pd.to_numeric(frame[score_col], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    targets = pd.to_numeric(frame[target_col], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if not np.isfinite(scores).all():
        raise ValueError("every score must be a finite number")
    if not np.isin(targets, (0.0, 1.0, 3.0)).all():
        raise ValueError("targets must be competition action weights 0, 1, or 3")

    group_codes, search_ids = pd.factorize(identifiers["search_id"], sort=False)
    n_groups = len(search_ids)
    n_rows = len(frame)
    cutoff = min(int(k), n_rows)
    discounts = 1.0 / np.log2(np.arange(cutoff, dtype=np.float64) + 2.0)

    # Последний ключ lexsort — основной: группа, убывание score, лексикографический item_id.
    order = np.lexsort(
        (identifiers["item_id"].to_numpy(dtype=str), -scores, group_codes)
    )
    ranked_groups = group_codes[order]
    row_numbers = np.arange(n_rows)
    is_group_start = np.empty(n_rows, dtype=bool)
    is_group_start[0] = True
    is_group_start[1:] = ranked_groups[1:] != ranked_groups[:-1]
    starts = np.maximum.accumulate(np.where(is_group_start, row_numbers, 0))
    positions = row_numbers - starts
    in_top = positions < cutoff
    dcg = np.bincount(
        ranked_groups[in_top],
        weights=targets[order[in_top]] * discounts[positions[in_top]],
        minlength=n_groups,
    )

    contact_counts = np.bincount(
        group_codes[targets == 3.0], minlength=n_groups
    )
    positive_counts = np.bincount(
        group_codes[targets > 0.0], minlength=n_groups
    )
    discount_prefix = np.concatenate(([0.0], np.cumsum(discounts)))
    # Идеальный порядок: все контакты, затем клики, затем нули. Контакт даёт
    # одну единицу за клик и ещё две, отсюда это точное тождество.
    idcg = (
        2.0 * discount_prefix[np.minimum(contact_counts, cutoff)]
        + discount_prefix[np.minimum(positive_counts, cutoff)]
    )
    values = np.full(n_groups, np.nan, dtype=np.float64)
    np.divide(dcg, idcg, out=values, where=idcg > 0.0)
    return pd.DataFrame(
        {"search_id": search_ids, "dcg": dcg, "idcg": idcg, "ndcg": values}
    )


def ndcg_at_k(
    frame: pd.DataFrame,
    score_col: str = "score",
    target_col: str = "target",
    k: int = 10,
) -> float:
    """Среднее NDCG по допустимым поискам с одинаковым весом каждого поиска.

    Если ни в одном поиске нет положительного действия, среднее соревнования
    не определено: вызывается ValueError вместо молчаливого возврата оценки.
    """
    per_search = ndcg_per_search(frame, score_col, target_col, k)
    eligible = per_search["idcg"] > 0.0
    if not eligible.any():
        raise ValueError("NDCG is undefined: no search contains a positive target")
    return float(per_search.loc[eligible, "ndcg"].mean())
