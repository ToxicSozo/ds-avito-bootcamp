"""Создание и сериализация ранжирующей модели CatBoost для CPU."""

from __future__ import annotations

import json
from numbers import Integral
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker


LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"


def new_model(iterations: int = 575, depth: int = 6, learning_rate: float = 0.05,
              seed: int = 42, threads: int = 2) -> CatBoostRanker:
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1
           for value in (iterations, depth, threads)):
        raise ValueError("iterations, depth and threads must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    return CatBoostRanker(
        loss_function=LOSS,
        eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=5.0,
        random_seed=seed,
        thread_count=threads,
        task_type="CPU",
        allow_writing_files=False,
        verbose=False,
        nan_mode="Min",
    )


def save_model(model: CatBoostRanker, directory: Path, metadata: dict | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_model(str(directory / "model.cbm"))
    if metadata is not None:
        (directory / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def load_model(directory: Path):
    metadata = json.loads((Path(directory) / "metadata.json").read_text(encoding="utf-8"))
    model = CatBoostRanker()
    model.load_model(str(Path(directory) / "model.cbm"))
    return model, metadata
