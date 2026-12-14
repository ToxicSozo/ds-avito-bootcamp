import unittest
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from bootcamp_ranker.peer_features import peer_features
from experiments import capacity, peer_search
from test_pipeline import prepare_data


class PeerFeaturesTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"search_id": ["s1", "s2", "s3", "s4"],
                             "item_id": ["a", "a", "a", "b"],
                             "day": [0, 0, 1, 0], "pctr": [.2, .8, .9, .4]})

    def test_exact_other_impression_and_singleton(self):
        result = peer_features(self.frame())
        self.assertEqual(result.item_day_peer_count.tolist(), [1, 1, 0, 0])
        self.assertAlmostEqual(result.item_day_logit_mean_delta.iloc[0], -2 * np.log(4), places=6)
        self.assertAlmostEqual(result.item_day_logit_max_delta.iloc[0], -2 * np.log(4), places=6)
        self.assertEqual(result.item_day_logit_max_delta.iloc[1], 0.0)
        self.assertAlmostEqual(result.item_day_logit_std.iloc[0], np.sqrt(2) * np.log(4), places=6)
        self.assertEqual(result.item_day_logit_percentile.iloc[:2].tolist(), [0., 1.])
        self.assertEqual(result.item_day_centered_mean_delta.iloc[:2].tolist(), [0., 0.])
        self.assertEqual(result.item_day_centered_std.iloc[:2].tolist(), [0., 0.])
        self.assertEqual(result.item_day_centered_percentile.iloc[:2].tolist(), [.5, .5])
        self.assertTrue(result.iloc[2:, 1:].isna().all().all())

    def test_labels_and_other_days_do_not_affect_scores(self):
        frame = self.frame()
        expected = peer_features(frame)
        frame["target"] = [3, 0, 1, 0]
        frame.loc[2, "pctr"] = .01
        pd.testing.assert_frame_equal(expected.iloc[:2], peer_features(frame).iloc[:2])
        reordered = frame.sample(frac=1, random_state=3)
        pd.testing.assert_frame_equal(peer_features(frame), peer_features(reordered).sort_index())

    def test_ties_count_half_and_input_is_unchanged(self):
        frame = self.frame()
        frame.loc[1, "pctr"] = .2
        before = frame.copy(deep=True)
        self.assertEqual(peer_features(frame).item_day_logit_percentile.iloc[0], .5)
        pd.testing.assert_frame_equal(frame, before)

    def test_reject_duplicate_pairs(self):
        with self.assertRaises(ValueError):
            peer_features(pd.concat([self.frame(), self.frame().iloc[:1]]))

    def test_experiment_runs_without_private_reference_models(self):
        from bootcamp_ranker.model import new_model

        def small_model(iterations, depth, rate, seed, threads):
            return new_model(20, depth, rate, seed, threads)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepare_data(root / "data")
            with patch("experiments.peer_search.new_model", side_effect=small_model), redirect_stdout(io.StringIO()):
                result = peer_search.run_window(root / "data/train.csv.gz", [0], 2,
                                                root / "experiment", threads=1)
            self.assertEqual(len(result["feature_columns"]), 96)
            self.assertTrue(np.isfinite(result["candidate_ndcg_at_10"]))
            self.assertTrue((root / "experiment/baseline/model.cbm").is_file())
            self.assertTrue((root / "experiment/model/model.cbm").is_file())
            self.assertEqual(result["vs_base"]["eligible_searches"], 12)

    def test_capacity_schema_and_checkpoint_helpers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepare_data(root / "data")
            (root / "features").mkdir()
            pool, valid, frame, description = capacity.prepare(
                root / "data/train.csv.gz", [0], 2, root / "features")
            self.assertEqual(description["training_rows"], 48)
            self.assertEqual(description["eligible_validation_searches"], 12)
            self.assertEqual(len(description["features"]), 87)
            self.assertEqual(valid.shape, (48, 87))
            self.assertEqual(len(frame), 48)
        curve = [{"trees": 100, "ndcg_at_10": .3}, {"trees": 200, "ndcg_at_10": .3}]
        self.assertEqual(capacity.best_checkpoint(curve), 100)
        self.assertEqual(capacity.evaluation_checkpoints(1000), [575, 1000])
        self.assertEqual(capacity.evaluation_checkpoints(575), [575])
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            capacity.evaluation_checkpoints(2000)

    def test_late_check_has_fixed_days_and_no_selection_or_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepare_data(root / "data")
            with patch("experiments.peer_search.below_normal"), \
                    patch("experiments.peer_search.run_window", return_value={"fixed": True}) as run:
                peer_search.main(["--data-dir", str(root / "data"), "--late-check",
                                  "--output", str(root / "late"), "--threads", "1"])
            self.assertEqual(run.call_args.args[1], [0, 1, 2])
            self.assertEqual(run.call_args.args[2], 4)
            self.assertEqual(run.call_args.args[4], 1)
            report = json.loads((root / "late/results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "complete")
            self.assertFalse(report["protocol"]["selection_or_promotion_allowed"])
            sources = report["experimental_sources"]
            for name in ("common.py", "peer_search.py"):
                expected = hashlib.sha256(Path(peer_search.__file__).with_name(name).read_bytes()).hexdigest()
                self.assertEqual(sources[name], expected)
            self.assertNotIn("promote_candidate", report)

    def test_failed_experiment_does_not_publish_output_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepare_data(root / "data")
            with patch("experiments.peer_search.below_normal"), \
                    patch("experiments.peer_search.run_window", side_effect=ValueError("failed run")):
                with self.assertRaisesRegex(ValueError, "failed run"):
                    peer_search.main(["--data-dir", str(root / "data"),
                                      "--output", str(root / "failed"), "--threads", "1"])
            self.assertFalse((root / "failed").exists())


if __name__ == "__main__":
    unittest.main()
