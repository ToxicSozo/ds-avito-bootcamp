"""Абляция сравнений товаров в пределах дня относительно базовой модели с 87 признаками."""

import argparse
import gc
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from catboost import Pool

from bootcamp_ranker.pipeline import (
    BASE_FEATURE_COUNT, build_base_features, feature_sources,
)
from bootcamp_ranker.peer_features import peer_features
from bootcamp_ranker.text_features import LexicalSignals
from bootcamp_ranker.data import DEFAULT_DATA_DIR
from bootcamp_ranker.evidence import paired_comparison
from bootcamp_ranker.features import CATEGORICAL_FEATURES
from bootcamp_ranker.model import new_model, save_model
from bootcamp_ranker.provenance import environment, file_identity as input_identity, source_identity
from experiments.common import below_normal, evaluate, load_days, write_json


def experiment_identity(data_dir):
    return {
        "input": input_identity(Path(data_dir) / "train.csv.gz"),
        "source_sha256": source_identity(),
        "feature_sources": feature_sources(),
        "experimental_sources": {
            "peer_search.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "peer_features.py": feature_sources()["peer_features.py"],
        },
        "environment": environment(),
    }


def run_window(data_path, days, valid_day, directory, threads):
    directory.mkdir()
    started = time.monotonic()
    raw = load_days(data_path, [*days, valid_day])
    train = raw.loc[raw.day.isin(days)].copy()
    valid = raw.loc[raw.day.eq(valid_day)].copy()
    if max(days) >= valid_day - 1 or set(train.search_id) & set(valid.search_id):
        raise ValueError("Invalid temporal split")
    if not raw.target.isin([0, 1, 3]).all():
        raise ValueError("Unexpected ranking targets")
    lexical = LexicalSignals().fit(train)
    lexical.save(directory / "lexical_state.json")
    # Вычисляем ДО фильтрации по целевой переменной. Поиски без действий на валидации
    # тоже входят в неразмеченный набор кандидатов, как и на тесте.
    peers = peer_features(raw)
    description = {
        "train_days": days,
        "validation_day": valid_day,
        "peer_columns": peers.columns.tolist(),
        "peer_fit_before_target_filter": True,
        "batch_scope": "all candidate rows in the same day; no target",
    }
    del raw
    train = train.loc[train.groupby("search_id").target.transform("nunique").gt(1)]
    train = train.sort_values(["search_id", "item_id"])
    valid = valid.loc[valid.groupby("search_id").target.transform("max").gt(0)]
    if train.empty or valid.empty:
        raise ValueError("Empty ranking window after target-based filtering")
    xtrain = pd.concat([
        build_base_features(train.reset_index(drop=True), lexical),
        peers.loc[train.index].reset_index(drop=True),
    ], axis=1)
    xvalid = pd.concat([
        build_base_features(valid.reset_index(drop=True), lexical),
        peers.loc[valid.index].reset_index(drop=True),
    ], axis=1)
    frame = valid[["search_id", "item_id", "target"]].reset_index(drop=True)
    pool_arguments = {
        "label": train.target.to_numpy(),
        "group_id": pd.factorize(train.search_id, sort=False)[0],
        "cat_features": CATEGORICAL_FEATURES,
    }
    pool = Pool(xtrain, **pool_arguments)
    base_columns = xtrain.columns[:BASE_FEATURE_COUNT].tolist()
    baseline_pool = Pool(xtrain[base_columns], **pool_arguments)
    del train, valid, peers, xtrain, lexical
    gc.collect()

    # Всегда переобучаем обе модели: внешний эталон может привнести в сравнение
    # несовместимые параметры, артефакты обучения или лексическое состояние.
    baseline = new_model(575, 6, 0.05, 42, threads)
    baseline.fit(baseline_pool, verbose=100)
    save_model(baseline, directory / "baseline", {
        "feature_columns": base_columns, "parameters": baseline.get_params(),
    })
    base_prediction = baseline.predict(xvalid[base_columns], thread_count=threads)
    base_table, base_score = evaluate(frame, base_prediction)
    del baseline, baseline_pool

    model = new_model(575, 6, 0.05, 42, threads)
    model.fit(pool, verbose=100, log_cout=lambda text: print(text, end="", flush=True))
    prediction = model.predict(xvalid, thread_count=threads)
    table, score = evaluate(frame, prediction)
    result = {
        **description,
        "base_ndcg_at_10": base_score,
        "candidate_ndcg_at_10": score,
        "vs_base": paired_comparison(table, base_table),
        "parameters": model.get_params(),
        "feature_columns": xvalid.columns.tolist(),
        "elapsed_seconds": time.monotonic() - started,
    }
    save_model(model, directory / "model", result)
    frame.to_csv(directory / "candidates.csv", index=False)
    table.to_csv(directory / "queries.csv", index=False)
    base_table.to_csv(directory / "base_queries.csv", index=False)
    np.save(directory / "predictions.npy", prediction)
    np.save(directory / "base_predictions.npy", base_prediction)
    write_json(directory / "results.json", result)
    print(f"day{valid_day}: 87={base_score:.10f}, 96={score:.10f}", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--late-check", action="store_true",
                        help="Only evaluate the fixed 87-vs-96 comparison on day4; no selection")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    below_normal()
    args.output.mkdir(parents=True, exist_ok=False)
    identity = experiment_identity(args.data_dir)
    if args.late_check:
        report = {
            **identity,
            "status": "running",
            "protocol": {
                "evaluation": "train days0,1,2 -> day4; day3 gap; fixed 575 trees",
                "purpose": "late check of the already selected 96-feature variant; no tuning",
                "selection_or_promotion_allowed": False,
            },
        }
        write_json(args.output / "results.json", report)
        report["day4"] = run_window(
            args.data_dir / "train.csv.gz", [0, 1, 2], 4, args.output / "day4", args.threads,
        )
        report["status"] = "complete"
        write_json(args.output / "results.json", report)
        return

    report = {
        **identity,
        "status": "running",
        "protocol": {
            "selection": "train0 -> day2; 575 trees, depth6, seed42 fixed",
            "confirmation": "train0,1 -> day3; same candidate, no tuning",
            "promotion": "positive day2 delta and day3 paired 95% CI lower bound >0",
            "caveat": "Reused development windows; no selection-bias correction",
            "day4_used": False,
            "test_used": False,
        },
        "inspiration": "https://github.com/9ecolla/avito-ds-bootcamp-ranking/blob/c9b0b259d3d2823bc4040c292fcaecfade9af43c/peers.py",
    }
    write_json(args.output / "results.json", report)
    report["selection"] = run_window(
        args.data_dir / "train.csv.gz", [0], 2, args.output / "selection", args.threads,
    )
    write_json(args.output / "results.json", report)
    if report["selection"]["vs_base"]["mean_delta"] > 0:
        gc.collect()
        report["confirmation"] = run_window(
            args.data_dir / "train.csv.gz", [0, 1], 3, args.output / "confirmation", args.threads,
        )
        report["promote_candidate"] = (
            report["confirmation"]["vs_base"]["bootstrap_95_percent_interval"][0] > 0
        )
    else:
        report["confirmation"] = {"status": "skipped: no selection gain"}
        report["promote_candidate"] = False
    report["status"] = "complete"
    write_json(args.output / "results.json", report)


if __name__ == "__main__":
    main()
