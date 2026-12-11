"""Candidate alignment and use of the downloaded official packer."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_DATA_DIR

KEYS = ["search_id", "item_id"]


def official_packer(data_dir: Path = DEFAULT_DATA_DIR):
    path = data_dir / "pack_submission.py"
    spec = importlib.util.spec_from_file_location("official_bootcamp_packer", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load official packer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def align_to_template(test: pd.DataFrame, scores, template: pd.DataFrame,
                       data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) != len(test) or not np.isfinite(scores).all():
        raise ValueError("One finite score per test row is required")
    predictions = test[KEYS].copy()
    predictions["score"] = scores
    # The official implementation checks both pair uniqueness and exact sets.
    return official_packer(data_dir).align_predictions(template[KEYS], predictions)


def write_predictions(test: pd.DataFrame, scores, output: Path,
                       data_dir: Path = DEFAULT_DATA_DIR) -> None:
    template = pd.read_csv(data_dir / "sample_submission.csv", dtype={c: "string" for c in KEYS},
                           keep_default_na=False)
    aligned = align_to_template(test, scores, template, data_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse accidental overwrite of an existing result.
    with output.open("x", newline="", encoding="utf-8") as handle:
        aligned.to_csv(handle, index=False)


def pack_file(submission: Path, output: Path, data_dir: Path = DEFAULT_DATA_DIR) -> str:
    keys = pd.read_csv(data_dir / "test.csv.gz", usecols=KEYS,
                       dtype={c: "string" for c in KEYS}, keep_default_na=False)
    predictions = pd.read_csv(submission, dtype={c: "string" for c in KEYS},
                              keep_default_na=False, float_precision="round_trip")
    packer = official_packer(data_dir)
    compact = packer.pack_submission(packer.align_predictions(keys, predictions))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="ascii") as handle:
        handle.write(compact)
    return compact
