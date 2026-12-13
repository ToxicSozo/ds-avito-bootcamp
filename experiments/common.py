"""Общие функции ввода-вывода экспериментов по полным запросам и точного расчёта метрик."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from bootcamp_ranker.data import NUMERIC_COLUMNS, TEXT_COLUMNS
from bootcamp_ranker.metrics import ndcg_per_search
from bootcamp_ranker.resources import below_normal

def load_days(path: Path, days: list[int], chunksize: int = 100_000) -> pd.DataFrame:
    """Использует типы данных и правила NA основного загрузчика; сохраняет только запрошенные дни."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    types = {name: "string" for name in TEXT_COLUMNS}
    types.update({name: "float32" for name in NUMERIC_COLUMNS if name in header})
    types["pctr"] = "float64"
    missing = {name: ["", "NA", "NaN", "nan", "NULL", "null"]
               for name in NUMERIC_COLUMNS if name in header}
    parts = []
    for chunk in pd.read_csv(path, dtype=types, keep_default_na=False,
                             na_values=missing, chunksize=chunksize):
        selected = chunk.loc[chunk.day.isin(days)].copy()
        if not selected.empty:
            parts.append(selected)
    if not parts:
        raise ValueError("Requested days are empty")
    result = pd.concat(parts, ignore_index=True)
    if result[["search_id", "item_id"]].duplicated().any():
        raise ValueError("Duplicate candidate pairs")
    if result.groupby("search_id", sort=False).day.nunique().gt(1).any():
        raise ValueError("A retained search spans multiple days")
    return result


def evaluate(frame, predictions):
    scored = frame.assign(score=predictions)
    table = ndcg_per_search(scored)
    if table.ndcg.isna().any():
        raise ValueError("Eligible-search evaluation unexpectedly has a missing NDCG")
    return table, float(table.ndcg.mean())


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)

