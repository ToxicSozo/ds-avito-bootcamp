"""Train, predict and verify the final 96-feature ranking model."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time


PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = Path.cwd()
DEFAULT_DATA = ROOT / "materials/DS Bootcamp Classic ML + LLM 27w1"
DEFAULT_CONFIG = PACKAGE_DIR / "model.json"
DEFAULT_SELECTION = DEFAULT_CONFIG  # Backward-compatible Python keyword.
CONFIG_FORMAT = "ranker-config-3"
RELEASE_FORMAT = "ranker-release-1"
VARIANT = "char_idf_peers"
BASE_FEATURE_COUNT = 87
FEATURE_COUNT = 96


def identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def feature_sources():
    names = ("lexical_release.py", "text_features.py", "context_features.py", "peer_features.py")
    return {name: identity(PACKAGE_DIR / name)["sha256"] for name in names}


def fixed_model(threads):
    from bootcamp_ranker.model import new_model

    if threads not in (1, 2):
        raise ValueError("Use one or two training threads")
    parameters = read_json(DEFAULT_CONFIG)["parameters"]
    model = new_model(
        parameters["iterations"], parameters["depth"], parameters["learning_rate"],
        parameters["random_seed"], threads,
    )
    model.set_params(l2_leaf_reg=parameters["l2_leaf_reg"])
    return model


def schema_identity(columns):
    payload = json.dumps(columns, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def expected_training_days(configuration):
    days = configuration.get("expected_train_days")
    if (not isinstance(days, list) or not days
            or any(isinstance(day, bool) or not isinstance(day, int) for day in days)
            or days != sorted(set(days))):
        raise ValueError("expected_train_days must be a nonempty sorted list of unique integers")
    return days.copy()


def checked_selection(selection_path, training_path, threads):
    """Validate the packaged configuration against code and exact input bytes."""
    from bootcamp_ranker.provenance import file_identity, source_identity

    report = read_json(selection_path)
    days = expected_training_days(report)
    expected = fixed_model(threads).get_params()
    names = ("iterations", "depth", "learning_rate", "l2_leaf_reg", "random_seed")
    expected_sources = {name: sha for name, sha in feature_sources().items()
                        if name != "lexical_release.py"}
    schema = report.get("feature_schema_sha256")
    valid_schema = (isinstance(schema, str) and len(schema) == 64
                    and all(character in "0123456789abcdef" for character in schema))
    if (report.get("format") != CONFIG_FORMAT
            or report.get("variant") != VARIANT
            or report.get("feature_count") != FEATURE_COUNT
            or report.get("parameters") != {name: expected[name] for name in names}
            or report.get("source_sha256") != source_identity()
            or report.get("feature_sources") != expected_sources
            or report.get("input") != file_identity(training_path)
            or not valid_schema):
        raise ValueError("Configuration, data or feature sources differ from the selected model")
    return report, {
        "feature_columns": None,
        "feature_schema_sha256": schema,
        "feature_count": FEATURE_COUNT,
        "selected_trees": expected["iterations"],
        "parameters": expected,
        "train_days": days,
    }


def build_base_features(frame, lexical, columns=None):
    """Build the 87-feature baseline used by the capacity experiment."""
    import pandas as pd
    from bootcamp_ranker.features import build_features
    from bootcamp_pipeline.context_features import CONTEXT, extra_features

    base = build_features(frame, "text")
    features = pd.concat([base, extra_features(frame, base)[CONTEXT], lexical.transform(frame)], axis=1)
    if (len(features.columns) != BASE_FEATURE_COUNT or not features.columns.is_unique
            or columns is not None and features.columns.tolist() != columns):
        raise ValueError("87-feature schema differs from the baseline model")
    return features


def build_release_features(frame, lexical, columns=None, peers=None):
    """Build final features; precomputed peers must align with the full input batch."""
    import pandas as pd
    from bootcamp_pipeline.peer_features import peer_features

    if not frame.index.is_unique:
        raise ValueError("Release features require a unique row index")
    base = build_base_features(frame, lexical)
    peer = peer_features(frame) if peers is None else peers.loc[frame.index]
    features = pd.concat([base, peer], axis=1)
    if (len(features.columns) != FEATURE_COUNT or not features.columns.is_unique
            or columns is not None and features.columns.tolist() != columns):
        raise ValueError("96-feature schema differs from the selected model")
    return features


def fit_release(directory, data_dir=DEFAULT_DATA, selection=DEFAULT_SELECTION, threads=2):
    import pandas as pd
    from catboost import Pool
    from bootcamp_ranker.data import read_data
    from bootcamp_ranker.features import CATEGORICAL_FEATURES
    from bootcamp_ranker.model import save_model
    from bootcamp_ranker.provenance import environment, source_identity
    from bootcamp_pipeline.peer_features import peer_features
    from bootcamp_pipeline.text_features import LexicalSignals

    directory, data_dir = Path(directory), Path(data_dir)
    if directory.exists():
        raise FileExistsError(f"Model output already exists: {directory}")
    report, selected = checked_selection(selection, data_dir / "train.csv.gz", threads)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    expected_days = selected["train_days"]
    print(f"Reading all training rows, expected days {expected_days}; no sampling.", flush=True)
    frame = read_data(data_dir / "train.csv.gz")
    if frame.day.isna().any() or sorted(frame.day.unique().tolist()) != expected_days:
        raise ValueError(f"Training days differ from expected_train_days={expected_days}")
    if frame.groupby("search_id", sort=False).day.nunique().gt(1).any():
        raise ValueError("A training search spans multiple days")
    if not frame.target.isin([0, 1, 3]).all():
        raise ValueError("Training targets must be 0, 1 or 3")
    info = {
        "input_rows": len(frame),
        "input_searches": int(frame.search_id.nunique()),
        "train_days": expected_days,
        "sample_fraction": 1.0,
    }
    print("Fitting IDF and peer features before target-based filtering.", flush=True)
    lexical = LexicalSignals().fit(frame)
    lexical.save(directory / "lexical_state.json")
    peers = peer_features(frame)
    info.update({
        "idf_documents": lexical.documents,
        "idf_vocabulary": len(lexical.document_frequency),
        "idf_before_target_filter": True,
        "peer_features_before_target_filter": True,
        "peer_batch_scope": "all candidates within each item and day; no target",
    })
    useful = frame.groupby("search_id", sort=False).target.transform("nunique").gt(1)
    frame = frame.loc[useful].sort_values(["search_id", "item_id"])
    del useful
    if frame.empty:
        raise ValueError("No learnable ranking preferences")
    info.update({
        "rows_with_ranking_preferences": len(frame),
        "searches_with_ranking_preferences": int(frame.search_id.nunique()),
    })
    print(f"Building 96 training features: {info}", flush=True)
    features = build_release_features(frame, lexical, selected["feature_columns"], peers)
    columns = features.columns.tolist()
    if schema_identity(columns) != selected["feature_schema_sha256"]:
        raise ValueError("Feature schema fingerprint differs from the selected configuration")
    pool = Pool(
        features,
        label=frame.target.to_numpy(),
        group_id=pd.factorize(frame.search_id, sort=False)[0],
        cat_features=CATEGORICAL_FEATURES,
    )
    del features, frame, peers, lexical
    gc.collect()
    model = fixed_model(threads)
    trees = selected["selected_trees"]
    print(f"Training {trees} trees with {threads} threads.", flush=True)
    model.fit(pool, verbose=50, log_cout=lambda text: print(text, end="", flush=True))
    if model.tree_count_ != trees:
        raise ValueError("Unexpected trained tree count")
    metadata = {
        "format": RELEASE_FORMAT,
        "stage": "full_train",
        "variant": VARIANT,
        "feature_count": FEATURE_COUNT,
        "feature_columns": columns,
        "selected_trees": trees,
        "parameters": model.get_params(),
        "training": info,
        "source_sha256": source_identity(),
        "feature_sources": feature_sources(),
        "input": report["input"],
        "selection_source": str(Path(selection).resolve()),
        "selection_sha256": identity(selection)["sha256"],
        "environment": environment(),
        "elapsed_seconds": time.monotonic() - started,
        "quality_note": "Peer features passed the fixed day2/day3 promotion rule; "
                        "1000 trees did not. Full-train hidden-test quality is unmeasured.",
    }
    save_model(model, directory, metadata)
    metadata["artifacts"] = {name: identity(directory / name)
                             for name in ("model.cbm", "lexical_state.json")}
    # Metadata is written last: only a complete bundle can be loaded.
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved full-train 96-feature model: {directory}", flush=True)
    return metadata


def load_bundle(directory):
    from bootcamp_ranker.model import load_model
    from bootcamp_ranker.provenance import source_identity
    from bootcamp_pipeline.text_features import LexicalSignals

    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    configuration = read_json(DEFAULT_CONFIG)
    parameters = configuration.get("parameters", {})
    names = ("iterations", "depth", "learning_rate", "l2_leaf_reg", "random_seed")
    trees = parameters.get("iterations")
    columns = metadata.get("feature_columns")
    if (configuration.get("format") != CONFIG_FORMAT
            or configuration.get("variant") != VARIANT
            or configuration.get("feature_count") != FEATURE_COUNT
            or metadata.get("format") != RELEASE_FORMAT
            or metadata.get("stage") != "full_train"
            or metadata.get("variant") != VARIANT
            or metadata.get("feature_count") != FEATURE_COUNT
            or metadata.get("selected_trees") != trees
            or any(metadata.get("parameters", {}).get(name) != parameters.get(name) for name in names)
            or not isinstance(columns, list)
            or schema_identity(columns) != configuration.get("feature_schema_sha256")
            or metadata.get("source_sha256") != source_identity()
            or metadata.get("feature_sources") != feature_sources()):
        raise ValueError("Model configuration, schema or source fingerprint differs")
    for name in ("model.cbm", "lexical_state.json"):
        if identity(directory / name) != metadata["artifacts"][name]:
            raise ValueError(f"Bundle integrity check failed: {name}")
    model, _ = load_model(directory)
    if model.tree_count_ != trees or model.feature_names_ != metadata["feature_columns"]:
        raise ValueError("Serialized model differs from its schema")
    return model, LexicalSignals.load(directory / "lexical_state.json"), metadata


def predict_release(directory, output, data_dir=DEFAULT_DATA, threads=2, check=False):
    import numpy as np
    import pandas as pd
    from bootcamp_ranker.data import read_data
    from bootcamp_ranker.provenance import file_identity
    from bootcamp_ranker.submission import write_predictions

    output, data_dir = Path(output), Path(data_dir)
    if not check and output.exists():
        raise FileExistsError(f"Prediction output already exists: {output}")
    if threads not in (1, 2):
        raise ValueError("Use one or two prediction threads")
    model, lexical, metadata = load_bundle(directory)
    lexical_before = identity(Path(directory) / "lexical_state.json")
    print("Reading complete test searches; using saved training IDF and batch peer features.", flush=True)
    frame = read_data(data_dir / "test.csv.gz")
    if "target" in frame.columns:
        raise ValueError("Prediction input unexpectedly contains target")
    print(f"Building 96 test features for {len(frame)} candidates.", flush=True)
    features = build_release_features(frame, lexical, metadata["feature_columns"])
    scores = model.predict(features, thread_count=threads)
    del features, model, lexical
    gc.collect()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite model predictions")
    if identity(Path(directory) / "lexical_state.json") != lexical_before:
        raise ValueError("Prediction changed the saved IDF")
    result = {
        "candidate_rows": len(frame),
        "searches": int(frame.search_id.nunique()),
        "test": file_identity(data_dir / "test.csv.gz"),
        "feature_count": metadata["feature_count"],
        "lexical_state_unchanged": True,
        "score_range": [float(scores.min()), float(scores.max())],
    }
    if check:
        saved = pd.read_csv(
            output, dtype={"search_id": "string", "item_id": "string"},
            keep_default_na=False, float_precision="round_trip",
        )
        if saved[["search_id", "item_id"]].duplicated().any() or len(saved) != len(frame):
            raise ValueError("Saved predictions contain duplicate or missing candidates")
        aligned = frame[["search_id", "item_id"]].merge(
            saved, on=["search_id", "item_id"], how="left", sort=False, validate="one_to_one",
        )
        previous = aligned.score.to_numpy(dtype=float)
        if not np.array_equal(previous, scores):
            raise ValueError("Freshly reconstructed predictions differ from the saved CSV")
        result.update({
            "all_predictions_exactly_reproduced": True,
            "max_prediction_difference": 0.0,
            "method": "reload model/IDF and rebuild all test features in the current process; compare every CSV score",
        })
    else:
        write_predictions(frame, scores, output, data_dir)
        result["submission"] = identity(output)
    return result


def compare_predictions(candidate, baseline):
    import numpy as np
    import pandas as pd

    def read(path):
        frame = pd.read_csv(
            path, dtype={"search_id": "string", "item_id": "string"},
            keep_default_na=False, float_precision="round_trip",
        )
        if (len(frame.columns) != 3 or set(frame.columns) != {"search_id", "item_id", "score"}
                or frame[["search_id", "item_id"]].duplicated().any()
                or not np.isfinite(frame.score).all()):
            raise ValueError("Invalid candidate predictions for comparison")
        return frame.sort_values(["search_id", "item_id"]).reset_index(drop=True)

    candidate, baseline = read(candidate), read(baseline)
    keys = ["search_id", "item_id"]
    if not candidate[keys].equals(baseline[keys]):
        raise ValueError("Candidate and baseline pair sets differ")

    def top(frame):
        ranked = frame.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
        ranked = ranked.groupby("search_id", sort=False).head(10)[keys].copy()
        ranked["rank"] = ranked.groupby("search_id", sort=False).cumcount()
        return ranked

    new, old = top(candidate), top(baseline)
    sizes = new.groupby("search_id", sort=True).size()
    common = new.merge(old, on=keys, suffixes=("_new", "_old"), validate="one_to_one")
    overlap = common.groupby("search_id").size().reindex(sizes.index, fill_value=0)
    identical_positions = (common.loc[common.rank_new.eq(common.rank_old)]
                           .groupby("search_id").size().reindex(sizes.index, fill_value=0))
    first = (new.loc[new["rank"].eq(0)]
             .merge(old.loc[old["rank"].eq(0)], on="search_id", suffixes=("_new", "_old")))
    return {
        "candidate_rows": len(candidate),
        "searches": len(sizes),
        "top10_slots": len(new),
        "queries_with_same_ordered_top10": int(identical_positions.eq(sizes).sum()),
        "queries_with_changed_ordered_top10": int(identical_positions.ne(sizes).sum()),
        "queries_with_changed_top1": int(first.item_id_new.ne(first.item_id_old).sum()),
        "mean_top10_overlap_fraction": float((overlap / sizes).mean()),
        "note": "Unlabeled test comparison: ranking changes do not measure quality.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "predict", "check"):
        part = commands.add_parser(name)
        part.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        part.add_argument("--threads", type=int, choices=(1, 2), default=2)
        if name == "fit":
            part.add_argument("--config", "--selection", dest="selection", type=Path, default=DEFAULT_CONFIG)
        part.add_argument("--model", type=Path, required=True)
        if name in {"predict", "check"}:
            part.add_argument("--output", type=Path, required=True)
            part.add_argument("--report", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--report", type=Path, required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    pack.add_argument("--submission", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    verify.add_argument("--submission", type=Path, required=True)
    verify.add_argument("--packed", type=Path, required=True)
    verify.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    from bootcamp_runtime.resources import below_normal

    below_normal()
    try:
        if getattr(args, "report", None) is not None and args.report.exists():
            raise FileExistsError(f"Report output already exists: {args.report}")
        if args.command == "fit":
            result = fit_release(args.model, args.data_dir, args.selection, args.threads)
        elif args.command in {"predict", "check"}:
            result = predict_release(
                args.model, args.output, args.data_dir, args.threads, check=args.command == "check",
            )
            write_json(args.report, result)
        elif args.command == "compare":
            result = compare_predictions(args.candidate, args.baseline)
            write_json(args.report, result)
        elif args.command == "pack":
            from bootcamp_ranker.submission import pack_file

            pack_file(args.submission, args.output, args.data_dir)
            result = {"output": str(args.output.resolve()), **identity(args.output)}
        elif args.command == "verify":
            from bootcamp_pipeline.verification import verify_submission

            result = verify_submission(args.data_dir, args.submission, args.packed)
            write_json(args.report, result)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Release failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
