"""Общие функции временных окон и оценки экспериментов."""
from __future__ import annotations

import json
from pathlib import Path

from bootcamp_ranker.metrics import ndcg_per_search
from bootcamp_ranker.provenance import file_identity


def experiment_sources(*runners):
    """Хеши общего кода и конкретных сценариев эксперимента."""
    root = Path(__file__).resolve().parent
    return {name: file_identity(root / name)["sha256"] for name in ("common.py", *runners)}


def split_window(frame, train_days, valid_day):
    """Выделить обучение и проверку с полным днём между ними."""
    if not train_days:
        raise ValueError("Training days are empty")
    if max(train_days) >= valid_day - 1:
        raise ValueError("A full day must separate training and validation")
    train = frame.loc[frame.day.isin(train_days)].copy()
    valid = frame.loc[frame.day.eq(valid_day)].copy()
    if train.empty or valid.empty:
        raise ValueError("Empty temporal window")
    if set(train.search_id) & set(valid.search_id):
        raise ValueError("Training and validation searches overlap")
    return train, valid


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
