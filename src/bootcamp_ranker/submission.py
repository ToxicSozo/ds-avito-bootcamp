"""Сопоставление кандидатов с шаблоном и официальная упаковка ответа."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_DATA_DIR
from . import _official_packer

KEYS = ["search_id", "item_id"]


def align_to_template(test: pd.DataFrame, scores, template: pd.DataFrame) -> pd.DataFrame:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) != len(test) or not np.isfinite(scores).all():
        raise ValueError("One finite score per test row is required")
    predictions = test[KEYS].copy()
    predictions["score"] = scores
    # Официальная реализация проверяет уникальность пар и точное совпадение наборов.
    return _official_packer.align_predictions(template[KEYS], predictions)


def write_predictions(test: pd.DataFrame, scores, output: Path,
                       data_dir: Path = DEFAULT_DATA_DIR) -> None:
    template = pd.read_csv(data_dir / "sample_submission.csv", dtype={c: "string" for c in KEYS},
                           keep_default_na=False)
    aligned = align_to_template(test, scores, template)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Запрещаем случайную перезапись существующего результата.
    with output.open("x", newline="", encoding="utf-8") as handle:
        aligned.to_csv(handle, index=False)


def pack_file(submission: Path, output: Path, data_dir: Path = DEFAULT_DATA_DIR) -> str:
    keys = pd.read_csv(data_dir / "test.csv.gz", usecols=KEYS,
                       dtype={c: "string" for c in KEYS}, keep_default_na=False)
    predictions = pd.read_csv(submission, dtype={c: "string" for c in KEYS},
                              keep_default_na=False, float_precision="round_trip")
    packer = _official_packer
    compact = packer.pack_submission(packer.align_predictions(keys, predictions))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="ascii") as handle:
        handle.write(compact)
    return compact
