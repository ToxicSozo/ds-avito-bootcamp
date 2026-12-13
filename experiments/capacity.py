"""Воспроизводимый аудит ёмкости опубликованной модели ранжирования с 87 признаками.

Выбор выполняется на дне 2, затем зафиксированный вариант оценивается на дне 3. Оба окна
разработки уже использовались; ни одно не является независимым финальным тестом.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from catboost import Pool

from bootcamp_ranker.pipeline import build_base_features, feature_sources
from bootcamp_ranker.text_features import LexicalSignals
from bootcamp_ranker.provenance import environment, file_identity as input_identity, source_identity
from bootcamp_ranker.data import DEFAULT_DATA_DIR
from bootcamp_ranker.evidence import paired_comparison
from bootcamp_ranker.features import CATEGORICAL_FEATURES
from bootcamp_ranker.model import new_model, save_model
from experiments.common import below_normal, evaluate, load_days, write_json

CHECKPOINTS = (100, 200, 300, 400, 500, 575, 650, 800, 1000, 1200)


def best_checkpoint(curve):
    """При равном качестве контрольных точек выбирает модель меньшего размера."""
    return max(curve, key=lambda row: (row["ndcg_at_10"], -row["trees"]))["trees"]


def evaluation_checkpoints(selected=None):
    return CHECKPOINTS if selected is None else sorted({575, selected})


def prepare(data_path, train_days, valid_day, directory):
    if max(train_days) >= valid_day - 1:
        raise ValueError("A full day must separate training and validation")
    frame = load_days(data_path, [*train_days, valid_day])
    train = frame.loc[frame.day.isin(train_days)].copy()
    valid = frame.loc[frame.day.eq(valid_day)].copy()
    if set(train.search_id) & set(valid.search_id):
        raise ValueError("Training and validation searches overlap")
    if not frame.target.isin([0, 1, 3]).all():
        raise ValueError("Unexpected ranking targets")
    del frame
    lexical = LexicalSignals().fit(train)
    lexical.save(directory / "lexical_state.json")
    train = train.loc[train.groupby("search_id").target.transform("nunique").gt(1)]
    train = train.sort_values(["search_id", "item_id"]).reset_index(drop=True)
    valid = valid.loc[valid.groupby("search_id").target.transform("max").gt(0)].reset_index(drop=True)
    if train.empty or valid.empty:
        raise ValueError("Empty ranking window")
    print(f"Features: train {len(train)}, validation {len(valid)}", flush=True)
    xtrain = build_base_features(train, lexical)
    xvalid = build_base_features(valid, lexical)
    pool = Pool(xtrain, label=train.target.to_numpy(),
                group_id=pd.factorize(train.search_id, sort=False)[0],
                cat_features=CATEGORICAL_FEATURES)
    metric_frame = valid[["search_id", "item_id", "target"]].copy()
    description = {"train_days": train_days, "validation_day": valid_day,
                   "gap_days": 1, "training_rows": len(train),
                   "eligible_validation_searches": int(valid.search_id.nunique()),
                   "features": xtrain.columns.tolist(), "idf_documents": lexical.documents,
                   "idf_before_target_filter": True, "sample_fraction": 1.0}
    del train, valid, xtrain, lexical
    gc.collect()
    return pool, xvalid, metric_frame, description


def run_window(data_path, train_days, valid_day, directory, threads, selected=None):
    directory.mkdir()
    started = time.monotonic()
    pool, features, frame, description = prepare(data_path, train_days, valid_day, directory)
    model = new_model(max(CHECKPOINTS), 6, 0.05, 42, threads)
    model.fit(pool, verbose=100, log_cout=lambda text: print(text, end="", flush=True))
    save_model(model, directory / "model", {**description, "parameters": model.get_params()})
    del pool
    gc.collect()
    frame.to_csv(directory / "candidates.csv", index=False)
    tables, curve = {}, []
    # Для дня 3 рассчитываются только эталон и уже выбранный кандидат.
    checkpoints = evaluation_checkpoints(selected)
    for trees in checkpoints:
        pred = model.predict(features, ntree_end=trees, thread_count=threads)
        table, score = evaluate(frame, pred)
        tables[trees] = table
        np.save(directory / f"predictions_{trees}.npy", pred)
        table.to_csv(directory / f"queries_{trees}.csv", index=False)
        curve.append({"trees": trees, "ndcg_at_10": score})
        print(f"day{valid_day}: {trees} trees = {score:.10f}", flush=True)
    if selected is None:
        selected = best_checkpoint(curve)
    comparisons = {str(trees): paired_comparison(table, tables[575]) for trees, table in tables.items()}
    result = {**description, "curve": curve, "selected_trees": selected,
              "vs_575": comparisons, "elapsed_seconds": time.monotonic() - started,
              "parameters": model.get_params()}
    write_json(directory / "results.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    below_normal()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "input": input_identity(args.data_dir / "train.csv.gz"),
              "source_sha256": source_identity(), "feature_sources": feature_sources(),
              "experiment_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": environment(), "checkpoints": list(CHECKPOINTS),
              "protocol": {"selection": "train day0 -> day2; maximize exact linear NDCG@10",
                           "confirmation": "train days0,1 -> day3; fixed candidate vs575",
                           "promotion": "positive day2 delta and day3 paired 95% CI lower bound >0",
                           "caveat": "Reused development windows; no selection-bias correction",
                           "day4_used": False, "test_used": False}}
    write_json(args.output / "results.json", report)
    report["selection"] = run_window(args.data_dir / "train.csv.gz", [0], 2,
                                      args.output / "selection", args.threads)
    selected = report["selection"]["selected_trees"]
    write_json(args.output / "results.json", report)
    gc.collect()
    report["confirmation"] = run_window(args.data_dir / "train.csv.gz", [0, 1], 3,
                                         args.output / "confirmation", args.threads, selected)
    comparison = report["confirmation"]["vs_575"][str(selected)]
    report["promote_candidate"] = (selected != 575 and
        report["selection"]["vs_575"][str(selected)]["mean_delta"] > 0 and
        comparison["bootstrap_95_percent_interval"][0] > 0)
    report["status"] = "complete"
    write_json(args.output / "results.json", report)
    print(f"Selected {selected}; promote={report['promote_candidate']}", flush=True)


if __name__ == "__main__":
    main()
