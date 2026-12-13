"""Типизированное блочное чтение и консервативный протокол валидации по дням."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path.cwd() / "data"
TEXT_COLUMNS = ["search_id", "item_id", "category", "location_id", "query", "title"]
NUMERIC_COLUMNS = [
    "day", "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d", "target",
]


def read_data(path: Path | str, sample_fraction: float = 1.0, seed: int = 42,
              chunksize: int = 200_000) -> pd.DataFrame:
    """Выбрать поиски целиком по детерминированному хешу ID, а не по строкам.

    Сжатый входной файл всё равно читается полностью. Это ограничивает объём
    удерживаемых данных при проверочных запусках и обеспечивает одинаковые
    поиски во всех исследованиях вклада признаков.
    """
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    path = Path(path)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    required = set(TEXT_COLUMNS + ["day", "pctr", "price", "item_age_days"])
    if not required.issubset(header):
        raise ValueError(f"Missing input columns: {sorted(required.difference(header))}")
    types = {c: "string" for c in TEXT_COLUMNS}
    types.update({c: "float32" for c in NUMERIC_COLUMNS if c in header})
    # pctr также является итоговой оценкой базового решения; сохраняем исходную точность.
    # Конструктор признаков модели преобразует отдельную копию в float32.
    types["pctr"] = "float64"
    missing = {c: ["", "NA", "NaN", "nan", "NULL", "null"]
               for c in NUMERIC_COLUMNS if c in header}
    parts = []
    for chunk in pd.read_csv(path, dtype=types, keep_default_na=False,
                             na_values=missing, chunksize=chunksize):
        if sample_fraction < 1:
            # Фиксированная строковая соль меняет выборку без зависимости от hash() процесса.
            keys = chunk["search_id"] + f"|{seed}"
            hashed = pd.util.hash_pandas_object(keys, index=False).to_numpy()
            keep = hashed.astype(np.float64) / float(2**64) < sample_fraction
            chunk = chunk.loc[keep]
        if len(chunk):
            parts.append(chunk)
    if not parts:
        raise ValueError("No searches selected; increase sample_fraction")
    frame = pd.concat(parts, ignore_index=True)
    ids = frame[["search_id", "item_id"]]
    if ids.isna().any().any() or ids.eq("").any().any():
        raise ValueError("Candidate identifiers must be nonempty")
    if ids.duplicated().any():
        raise ValueError("Duplicate search_id,item_id pair")
    return frame


@dataclass
class TemporalPartitions:
    train: pd.DataFrame
    validation: pd.DataFrame
    holdout: pd.DataFrame
    description: dict


def temporal_partitions(frame: pd.DataFrame, valid_days: int = 1,
                        holdout_days: int = 1, gap_days: int = 1) -> TemporalPartitions:
    """Зарезервировать поздние дни и отбросить полный день из-за окна цели в 24 часа.

    Валидация доступна для выбора модели и числа итераций. Метки контрольной
    выборки нужно оценивать только после выбора; команда validate намеренно
    их не использует. Это не восстанавливает зафиксированные истории тестовых данных.
    """
    if any(isinstance(v, bool) or not isinstance(v, Integral)
           for v in (valid_days, holdout_days, gap_days)):
        raise ValueError("Day counts must be integers")
    if valid_days < 1 or holdout_days < 0 or gap_days < 0:
        raise ValueError("valid_days >= 1, holdout_days >= 0, gap_days >= 0 required")
    day = pd.to_numeric(frame["day"], errors="coerce")
    if not np.isfinite(day).all() or not np.equal(day, np.floor(day)).all():
        raise ValueError("day must contain finite integer days")
    if frame.groupby("search_id", sort=False)["day"].nunique().gt(1).any():
        raise ValueError("A search spans several days; cannot split it safely")
    days = np.sort(day.unique()).astype(int)
    if len(days) <= holdout_days:
        raise ValueError("Not enough days for a holdout")
    holdout_start = int(days[-holdout_days]) if holdout_days else None
    candidates = days[days < holdout_start - gap_days] if holdout_days else days
    if len(candidates) < valid_days:
        raise ValueError("Not enough days for validation and its purge gap")
    validation_days = candidates[-valid_days:]
    train_mask = day < int(validation_days[0]) - gap_days
    valid_mask = day.isin(validation_days)
    holdout_mask = day >= holdout_start if holdout_days else pd.Series(False, index=frame.index)
    train = frame.loc[train_mask].reset_index(drop=True)
    validation = frame.loc[valid_mask].reset_index(drop=True)
    holdout = frame.loc[holdout_mask].reset_index(drop=True)
    if train.empty or validation.empty:
        raise ValueError("Temporal split leaves an empty training/validation set")
    sets = [set(part.search_id) for part in (train, validation, holdout)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise AssertionError("Search leakage between temporal partitions")
    description = {}
    for name, part in (("train", train), ("validation", validation), ("holdout", holdout)):
        description[name] = {"rows": len(part), "searches": part.search_id.nunique(),
                             "days": sorted(part.day.astype(int).unique().tolist())}
    description["gap_days"] = gap_days
    used = train_mask | valid_mask | holdout_mask
    description["purged_days"] = sorted(day.loc[~used].astype(int).unique().tolist())
    description["purged_rows"] = int((~used).sum())
    description["holdout_evaluated"] = False
    return TemporalPartitions(train, validation, holdout, description)
