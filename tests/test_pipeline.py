"""Synthetic end-to-end checks; these never read real holdout labels.

The model is actually fitted and serialized.  Packing is checked by a
separate decoder and hand-specified lexical tie examples, not merely by
calling the official encoder twice.
"""

import base64
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zlib

import numpy as np
import pandas as pd

from bootcamp_ranker.evidence import paired_comparison
from bootcamp_ranker.features import CATEGORICAL_FEATURES, HISTORY_NUMERIC_FEATURES, build_features
from bootcamp_ranker.model import load_model, new_model, save_model
from bootcamp_ranker.submission import align_to_template, pack_file, write_predictions


FIXTURE_PACKER = Path(__file__).resolve().parents[1] / "materials/DS Bootcamp Classic ML + LLM 27w1/pack_submission.py"


def synthetic_frame(days=range(5), searches_per_day=12, candidates=4):
    rows = []
    for day in days:
        for search in range(searches_per_day):
            for item in range(candidates):
                row = {
                    "search_id": f"day{day}_query{search:02d}",
                    "item_id": f"item{item:02d}",
                    "day": day,
                    # The supplied baseline is intentionally worse than a
                    # simple relation between price and the action label.
                    "pctr": (item + 1) / 10,
                    "price": 100 * (item + 1) + search,
                    "item_age_days": item,
                    "category": f"cat{search % 2}",
                    "location_id": f"loc{item % 2}",
                    "query": "велосипед",
                    "title": f"велосипед модель {item}",
                    "target": 3 if item == 0 else (1 if item == 1 else 0),
                }
                row.update({name: float(item + 1) for name in HISTORY_NUMERIC_FEATURES})
                row["user_known"] = 1.0
                row["user_history_present"] = 1.0
                row["user_logcat_view_share_7d"] = 0.5
                row["price_vs_user_logcat_median_7d"] = -0.5 + item / 4
                rows.append(row)
    return pd.DataFrame(rows)


def prepare_data(directory: Path, changed_holdout=False):
    directory.mkdir()
    train = synthetic_frame()
    if changed_holdout:
        mask = train.day.eq(4)
        train.loc[mask, "target"] = np.resize([0, 0, 1, 3], int(mask.sum()))
    test = synthetic_frame(days=(8, 9), searches_per_day=2).drop(columns="target")
    template = test[["search_id", "item_id"]].sample(frac=1, random_state=91).copy()
    template["score"] = 0.0
    train.to_csv(directory / "train.csv.gz", index=False)
    test.to_csv(directory / "test.csv.gz", index=False)
    template.to_csv(directory / "sample_submission.csv", index=False)
    shutil.copyfile(FIXTURE_PACKER, directory / "pack_submission.py")
    return train, test, template


def independent_decode(compact: str, keys: pd.DataFrame):
    """Decode the documented index format without importing the encoder."""
    header, fingerprint, encoded = compact.strip().splitlines()
    if header != "BOOTCAMP-TOP10-1":
        raise AssertionError("Unexpected packed format")
    pairs = sorted((str(search), str(item)) for search, item in keys.itertuples(index=False, name=None))
    digest = hashlib.sha256()
    groups = {}
    for search, item in pairs:
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))
        groups.setdefault(search, []).append(item)
    if fingerprint != digest.hexdigest():
        raise AssertionError("Candidate fingerprint mismatch")
    maximum = max(map(len, groups.values()))
    dtype = "u1" if maximum <= 256 else ("<u2" if maximum <= 65536 else "<u4")
    positions = np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype=dtype)
    cursor = 0
    decoded = {}
    for search, items in groups.items():
        count = min(10, len(items))
        indices = positions[cursor:cursor + count]
        if len(indices) != count or len(set(indices.tolist())) != count:
            raise AssertionError("Missing or duplicate ranked indices")
        decoded[search] = [items[int(index)] for index in indices]
        cursor += count
    if cursor != len(positions):
        raise AssertionError("Extra packed indices")
    return decoded


class ModelIntegrationTests(unittest.TestCase):
    def fit_tiny_model(self, seed=17):
        from catboost import Pool

        frame = synthetic_frame(days=(0,), searches_per_day=3)
        features = build_features(frame, "base")
        pool = Pool(features, label=frame.target.to_numpy(),
                    group_id=pd.factorize(frame.search_id, sort=False)[0],
                    cat_features=CATEGORICAL_FEATURES)
        model = new_model(4, 2, 0.3, seed, 1)
        model.fit(pool, verbose=False)
        return model, features

    def test_serialization_preserves_predictions_and_same_seed_reproduces_model(self):
        model, features = self.fit_tiny_model()
        second, _ = self.fit_tiny_model()
        predictions = model.predict(features, thread_count=1)
        np.testing.assert_array_equal(predictions, second.predict(features, thread_count=1))
        metadata = {"feature_columns": features.columns.tolist(), "selected_trees": 4}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "model"
            save_model(model, directory, metadata)
            loaded, loaded_metadata = load_model(directory)
            self.assertEqual(loaded.tree_count_, 4)
            self.assertEqual(loaded_metadata, metadata)
            np.testing.assert_array_equal(predictions, loaded.predict(features, thread_count=1))

    def test_model_rejects_invalid_numeric_arguments(self):
        for argument in ("iterations", "depth", "threads"):
            for value in (0, -1, 1.5, True):
                with self.subTest(argument=argument, value=value), self.assertRaises(ValueError):
                    new_model(**{argument: value})
        for value in (0, -1, np.nan, np.inf, -np.inf):
            with self.subTest(learning_rate=value), self.assertRaises(ValueError):
                new_model(learning_rate=value)


class SubmissionIntegrationTests(unittest.TestCase):
    def test_alignment_retains_template_order_and_matches_scores_by_both_keys(self):
        test = pd.DataFrame({"search_id": ["s2", "s1", "s1"], "item_id": ["a", "a", "b"]})
        template = test.iloc[[2, 0, 1]].reset_index(drop=True)
        actual = align_to_template(test, [20, 10, 11], template, FIXTURE_PACKER.parent)
        pd.testing.assert_frame_equal(actual[["search_id", "item_id"]], template)
        self.assertEqual(actual.score.tolist(), [11, 20, 10])

    def test_alignment_rejects_invalid_candidate_sets_and_scores(self):
        test = pd.DataFrame({"search_id": ["q", "q"], "item_id": ["a", "b"]})
        invalid_tests = [
            test.iloc[:1],
            pd.concat([test, pd.DataFrame({"search_id": ["q"], "item_id": ["c"]})], ignore_index=True),
            pd.DataFrame({"search_id": ["q", "q"], "item_id": ["a", "a"]}),
            pd.DataFrame({"search_id": ["q", "q"], "item_id": ["a", "unexpected"]}),
            pd.DataFrame({"search_id": ["q", "q"], "item_id": ["a", None]}),
        ]
        for invalid in invalid_tests:
            with self.subTest(invalid=invalid.to_dict()), self.assertRaises(ValueError):
                align_to_template(invalid, np.zeros(len(invalid)), test, FIXTURE_PACKER.parent)
        duplicate_template = pd.concat([test.iloc[:1], test.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            align_to_template(test, [0, 1], duplicate_template, FIXTURE_PACKER.parent)
        for scores in ([0], [0, 1, 2], [0, np.nan], [0, np.inf], [[0], [1]]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                align_to_template(test, scores, test, FIXTURE_PACKER.parent)

    def test_official_pack_has_exact_top_ten_lexical_ties_and_fingerprint(self):
        test = pd.DataFrame(
            [{"search_id": "z", "item_id": str(item)} for item in range(12)]
            + [{"search_id": "a", "item_id": item} for item in ("b", "a", "c")]
        ).sample(frac=1, random_state=7).reset_index(drop=True)
        scores = [1.0 if search == "a" and item == "c" else 0.0
                  for search, item in test.itertuples(index=False, name=None)]
        template = test.iloc[::-1].copy()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            test.to_csv(directory / "test.csv.gz", index=False)
            template.assign(score=0).to_csv(directory / "sample_submission.csv", index=False)
            shutil.copyfile(FIXTURE_PACKER, directory / "pack_submission.py")
            submission = directory / "submission.csv"
            output = directory / "packed.txt"
            write_predictions(test, scores, submission, directory)
            compact = pack_file(submission, output, directory)
            self.assertEqual(compact, output.read_text(encoding="ascii"))
            self.assertEqual(independent_decode(compact, test), {
                "a": ["c", "a", "b"],
                "z": ["0", "1", "10", "11", "2", "3", "4", "5", "6", "7"],
            })
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                pack_file(submission, output, directory)
            self.assertEqual(before, output.read_bytes())
            with self.assertRaises(FileExistsError):
                write_predictions(test, scores, submission, directory)


class EvidenceTests(unittest.TestCase):
    def test_paired_bootstrap_matches_constant_query_improvement(self):
        baseline = pd.DataFrame({"search_id": ["b", "a", "empty"], "ndcg": [0.25, 0.5, np.nan]})
        candidate = pd.DataFrame({"search_id": ["a", "empty", "b"], "ndcg": [0.75, np.nan, 0.5]})
        result = paired_comparison(candidate, baseline, seed=7, draws=20)
        self.assertEqual(result["eligible_searches"], 2)
        self.assertEqual(result["mean_delta"], 0.25)
        self.assertEqual(result["bootstrap_95_percent_interval"], [0.25, 0.25])
        self.assertEqual(result["fraction_improved"], 1.0)
        self.assertIn("model-selection bias not corrected", result["selection_caveat"])

    def test_paired_comparison_rejects_mismatched_queries_masks_and_values(self):
        baseline = pd.DataFrame({"search_id": ["a", "b"], "ndcg": [0.5, np.nan]})
        invalid = [
            pd.DataFrame({"search_id": ["a"], "ndcg": [0.5]}),
            pd.DataFrame({"search_id": ["a", "b"], "ndcg": [0.5, 0.2]}),
            pd.DataFrame({"search_id": ["a", "b"], "ndcg": [np.inf, np.nan]}),
            pd.DataFrame({"search_id": ["a", "b"], "ndcg": [1.5, np.nan]}),
        ]
        for candidate in invalid:
            with self.subTest(candidate=candidate.to_dict()), self.assertRaises(ValueError):
                paired_comparison(candidate, baseline, draws=10)


if __name__ == "__main__":
    unittest.main()
