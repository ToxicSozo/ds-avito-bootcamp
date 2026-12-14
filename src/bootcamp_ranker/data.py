"""Типизированное блочное чтение данных и фильтрация по дням."""

from __future__ import annotations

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
              chunksize: int = 200_000, days=None) -> pd.DataFrame:
    """Прочитать кандидатов, сохранив целые поиски и запрошенные дни.

    Сжатый входной файл всё равно читается полностью. Выборка по хешу ID
    ограничивает объём данных при проверочных запусках, а фильтр ``days``
    используется временными экспериментами.
    """
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    selected_days = None if days is None else frozenset(days)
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
        if selected_days is not None:
            chunk = chunk.loc[chunk.day.isin(selected_days)]
        if sample_fraction < 1:
            # Фиксированная строковая соль меняет выборку без зависимости от hash() процесса.
            keys = chunk["search_id"] + f"|{seed}"
            hashed = pd.util.hash_pandas_object(keys, index=False).to_numpy()
            keep = hashed.astype(np.float64) / float(2**64) < sample_fraction
            chunk = chunk.loc[keep]
        if len(chunk):
            parts.append(chunk)
    if not parts:
        if selected_days is not None:
            raise ValueError("Requested days are empty")
        raise ValueError("No searches selected; increase sample_fraction")
    frame = pd.concat(parts, ignore_index=True)
    ids = frame[["search_id", "item_id"]]
    if ids.isna().any().any() or ids.eq("").any().any():
        raise ValueError("Candidate identifiers must be nonempty")
    if ids.duplicated().any():
        raise ValueError("Duplicate search_id,item_id pair")
    pctr = frame.pctr.to_numpy(dtype=np.float64, na_value=np.nan)
    valid_pctr = np.isfinite(pctr) & (pctr >= 0) & (pctr <= 1)
    if not valid_pctr.all():
        raise ValueError(f"pctr must be finite and in [0, 1]; invalid rows={int((~valid_pctr).sum())}")
    if (selected_days is not None
            and frame.groupby("search_id", sort=False).day.nunique().gt(1).any()):
        raise ValueError("A retained search spans multiple days")
    return frame
