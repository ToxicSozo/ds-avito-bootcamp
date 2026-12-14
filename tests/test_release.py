"""Проверяет жизненный цикл сохранённых IDF и модели, изоляцию и защиту от перезаписи."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from bootcamp_ranker.provenance import file_identity as input_identity
from bootcamp_ranker import pipeline as release
from bootcamp_ranker.cli import main
from bootcamp_ranker.peer_features import peer_features
from bootcamp_ranker.text_features import LexicalSignals
from test_pipeline import prepare_data


class ReleaseTests(unittest.TestCase):
    def test_installed_package_and_configuration_work_outside_project(self):
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        code = ("from bootcamp_ranker.pipeline import DEFAULT_CONFIG, read_json; "
                "print(read_json(DEFAULT_CONFIG)['format'])")
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, "-c", code], cwd=temporary,
                                    env=environment, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ranker-config-3")

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.data, cls.model = cls.root / "data", cls.root / "model"
        train, test, _ = prepare_data(cls.data)
        constant = train.iloc[:2].copy()
        constant["search_id"] = "constant_training_search"
        constant["item_id"] = ["constant_a", "constant_b"]
        constant["target"] = 0
        constant["title"] = ["толькообучение", "другойзаголовок"]
        pd.concat([train, constant], ignore_index=True).to_csv(cls.data / "train.csv.gz", index=False)
        test["title"] = "толькотест"
        test.to_csv(cls.data / "test.csv.gz", index=False)
        evidence = release.read_json(release.DEFAULT_CONFIG)
        evidence["input"] = input_identity(cls.data / "train.csv.gz")
        cls.selection = cls.root / "selection.json"
        cls.selection.write_text(json.dumps(evidence, ensure_ascii=False), encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            cls.metadata = release.fit_release(cls.model, cls.data, cls.selection, threads=1)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_full_fit_idf_includes_constant_target_groups_but_excludes_test(self):
        lexical = LexicalSignals.load(self.model / "lexical_state.json")
        self.assertIn("толькообучение", lexical.document_frequency)
        self.assertNotIn("толькотест", lexical.document_frequency)
        self.assertEqual(self.metadata["training"]["input_rows"], 242)
        self.assertEqual(self.metadata["training"]["rows_with_ranking_preferences"], 240)
        self.assertTrue(self.metadata["training"]["idf_before_target_filter"])
        model, _, metadata = release.load_bundle(self.model)
        self.assertEqual(model.tree_count_, 575)
        self.assertEqual(len(metadata["feature_columns"]), 96)
        self.assertTrue(metadata["training"]["peer_features_before_target_filter"])

    def test_full_fit_computes_peers_before_filtering_constant_target_groups(self):
        observed_rows = []

        def tracked(frame):
            observed_rows.append(len(frame))
            return peer_features(frame)

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            with patch("bootcamp_ranker.peer_features.peer_features", side_effect=tracked):
                release.fit_release(Path(temporary) / "model", self.data, self.selection, threads=1)
        self.assertEqual(observed_rows, [242])

    def test_saved_bundle_predicts_template_order_and_fresh_features_reproduce_every_score(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            output = Path(temporary) / "scores.csv"
            release.predict_release(self.model, output, self.data, threads=1)
            actual = pd.read_csv(output)
            template = pd.read_csv(self.data / "sample_submission.csv")
            pd.testing.assert_frame_equal(actual[["search_id", "item_id"]], template[["search_id", "item_id"]])
            self.assertTrue(np.isfinite(actual.score).all())
            result = release.predict_release(self.model, output, self.data, threads=1, check=True)
            self.assertTrue(result["all_predictions_exactly_reproduced"])
            self.assertEqual(result["max_prediction_difference"], 0)
            actual.loc[0, "score"] += 1
            actual.to_csv(output, index=False)
            with self.assertRaisesRegex(ValueError, "predictions differ"):
                release.predict_release(self.model, output, self.data, threads=1, check=True)

    def test_corrupted_idf_and_model_fail_before_prediction(self):
        for name in ("lexical_state.json", "model.cbm"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                copy = Path(temporary) / "copy"
                shutil.copytree(self.model, copy)
                with (copy / name).open("ab") as handle:
                    handle.write(b" ")
                with self.assertRaisesRegex(ValueError, "integrity check failed"):
                    release.load_bundle(copy)

    def test_selection_rejects_changed_training_data_or_parameters(self):
        for change in ("input", "iterations", "winner"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                evidence = release.read_json(self.selection)
                if change == "input":
                    evidence["input"]["sha256"] = "changed"
                elif change == "iterations":
                    evidence["parameters"]["iterations"] = 574
                else:
                    evidence["variant"] = "idf"
                selection = Path(temporary) / "selection.json"
                selection.write_text(json.dumps(evidence), encoding="utf-8")
                with self.assertRaises(ValueError):
                    release.checked_selection(selection, self.data / "train.csv.gz", 1)

    def test_wrong_schema_fingerprint_prevents_model_training(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            config = release.read_json(self.selection)
            config["feature_schema_sha256"] = "0" * 64
            path = directory / "config.json"
            release.write_json(path, config)
            with self.assertRaisesRegex(ValueError, "schema fingerprint"):
                release.fit_release(directory / "model", self.data, path, threads=1)
            self.assertFalse((directory / "model").exists())

    def test_unknown_runner_or_feature_source_is_rejected(self):
        for name in ("pipeline.py", "text_features.py", "peer_features.py"):
            with self.subTest(source=name), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary) / "model"
                shutil.copytree(self.model, directory)
                metadata = release.read_json(directory / "metadata.json")
                metadata["feature_sources"][name] = "f" * 64
                (directory / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "source fingerprint"):
                    release.load_bundle(directory)

    def test_config_mutation_after_fit_prevents_bundle_loading(self):
        for parameter, value in (("depth", 7), ("learning_rate", 0.1), ("random_seed", 43)):
            with self.subTest(parameter=parameter), tempfile.TemporaryDirectory() as temporary:
                config = release.read_json(self.selection)
                config["parameters"][parameter] = value
                path = Path(temporary) / "config.json"
                release.write_json(path, config)
                with patch.object(release, "DEFAULT_CONFIG", path):
                    with self.assertRaisesRegex(ValueError, "configuration"):
                        release.load_bundle(self.model)

    def test_training_day_contract_rejects_invalid_values(self):
        invalid = [None, [], [True], [0.0], ["0"], [0, 0], [1, 0]]
        for days in invalid:
            with self.subTest(days=days), self.assertRaisesRegex(ValueError, "expected_train_days"):
                release.expected_training_days({"format": "ranker-config-3", "expected_train_days": days})

    def test_training_day_mismatch_stops_before_idf_and_model(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            config = release.read_json(self.selection)
            config["expected_train_days"] = [1, 2, 3, 4]
            path = directory / "config.json"
            release.write_json(path, config)
            with self.assertRaisesRegex(ValueError, "Training days differ"):
                release.fit_release(directory / "model", self.data, path, threads=1)
            self.assertFalse((directory / "model").exists())
            metadata = release.fit_release(directory / "model", self.data, self.selection, threads=1)
            self.assertEqual(metadata["format"], "ranker-release-1")
            self.assertTrue((directory / "model/model.cbm").is_file())

    def test_configuration_change_during_fit_prevents_publication(self):
        from catboost import CatBoostRanker

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            selection = directory / "selection.json"
            selection.write_bytes(self.selection.read_bytes())
            original_fit = CatBoostRanker.fit

            def mutating_fit(model, *args, **kwargs):
                result = original_fit(model, *args, **kwargs)
                selection.write_text("{}", encoding="utf-8")
                return result

            with patch.object(CatBoostRanker, "fit", new=mutating_fit):
                with self.assertRaisesRegex(ValueError, "changed during training"):
                    release.fit_release(directory / "model", self.data, selection, threads=1)
            self.assertFalse((directory / "model").exists())

    def test_test_data_change_during_predict_prevents_output(self):
        from catboost import CatBoostRanker

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            data = root / "data"
            shutil.copytree(self.data, data)
            original_predict = CatBoostRanker.predict

            def mutating_predict(model, *args, **kwargs):
                result = original_predict(model, *args, **kwargs)
                with (data / "test.csv.gz").open("ab") as handle:
                    handle.write(b" ")
                return result

            with patch.object(CatBoostRanker, "predict", new=mutating_predict):
                with self.assertRaisesRegex(ValueError, "changed during prediction"):
                    release.predict_release(self.model, root / "submission.csv", data, threads=1)
            self.assertFalse((root / "submission.csv").exists())

    def test_configured_training_days_are_used_instead_of_fixed_numbers(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            directory = Path(temporary)
            data = directory / "data"
            data.mkdir()
            frame = pd.read_csv(self.data / "train.csv.gz")
            frame["day"] += 10
            frame.to_csv(data / "train.csv.gz", index=False)
            config = release.read_json(self.selection)
            config["input"] = input_identity(data / "train.csv.gz")
            config["expected_train_days"] = [10, 11, 12, 13, 14]
            path = directory / "config.json"
            release.write_json(path, config)
            metadata = release.fit_release(directory / "model", data, path, threads=1)
            self.assertEqual(metadata["training"]["train_days"], config["expected_train_days"])

    def test_existing_model_predictions_and_cli_report_are_preserved(self):
        before = release.file_identity(self.model / "model.cbm")
        with self.assertRaises(FileExistsError):
            release.fit_release(self.model, self.data, self.selection, threads=1)
        self.assertEqual(before, release.file_identity(self.model / "model.cbm"))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "existing.txt"
            path.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                release.predict_release(self.model, path, self.data, threads=1)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                main(["predict", "--model", str(self.model), "--output", str(Path(temporary) / "unused.csv"),
                              "--report", str(path)])
            self.assertEqual(stopped.exception.code, 2)
            self.assertEqual(path.read_text(encoding="utf-8"), "keep")

    def test_failed_json_write_is_removed_and_existing_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "report.json"
            with self.assertRaises(ValueError):
                release.write_json(path, {"invalid": np.nan})
            self.assertFalse(path.exists())
            with self.assertRaises(KeyboardInterrupt):
                with release.staging_file(path) as staging:
                    staging.write_text("partial", encoding="utf-8")
                    raise KeyboardInterrupt
            self.assertFalse(path.exists())
            self.assertEqual(list(path.parent.glob(".report.json.tmp-*")), [])
            path.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                release.write_json(path, {"replacement": True})
            self.assertEqual(path.read_text(encoding="utf-8"), "keep")

    def test_compare_rejects_nonnumeric_and_empty_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root / "baseline.csv"
            baseline.write_text("search_id,item_id,score\nq,a,1\n", encoding="utf-8")
            for name, content in (
                ("bad.csv", "search_id,item_id,score\nq,a,not-a-number\n"),
                ("empty.csv", "search_id,item_id,score\n"),
            ):
                with self.subTest(name=name):
                    candidate = root / name
                    candidate.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        release.compare_predictions(candidate, baseline)

    def test_check_rejects_missing_score_column(self):
        with tempfile.TemporaryDirectory() as temporary:
            saved = Path(temporary) / "saved.csv"
            pd.read_csv(self.data / "test.csv.gz")[["search_id", "item_id"]].to_csv(saved, index=False)
            with self.assertRaisesRegex(ValueError, "exactly"):
                release.predict_release(self.model, saved, self.data, threads=1, check=True)

    def test_cli_rejects_output_report_collision_before_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "same.csv"
            with patch("bootcamp_ranker.cli.predict_release") as predict, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    main(["predict", "--model", str(self.model), "--output", str(output),
                          "--report", str(output), "--threads", "1"])
            self.assertEqual(stopped.exception.code, 2)
            predict.assert_not_called()
            self.assertFalse(output.exists())

    def test_below_normal_failure_is_only_a_warning(self):
        from bootcamp_ranker import resources

        with patch.object(resources.os, "name", "nt"), \
                patch.object(resources.ctypes, "windll", create=True) as windll, \
                patch.object(resources.ctypes, "WinError", create=True, return_value=OSError("denied")):
            windll.kernel32.SetPriorityClass.return_value = 0
            errors = io.StringIO()
            with redirect_stderr(errors):
                resources.below_normal()
        self.assertIn("Warning", errors.getvalue())

    def test_complete_cli_flow_runs_outside_project_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands = [
                ["fit", "--data-dir", self.data, "--config", self.selection,
                 "--model", root / "model", "--threads", "1"],
                ["predict", "--data-dir", self.data, "--model", root / "model",
                 "--output", root / "submission.csv", "--report", root / "prediction.json", "--threads", "1"],
                ["pack", "--data-dir", self.data, "--submission", root / "submission.csv",
                 "--output", root / "packed.txt"],
                ["verify", "--data-dir", self.data, "--submission", root / "submission.csv",
                 "--packed", root / "packed.txt", "--report", root / "verification.json"],
                ["check", "--data-dir", self.data, "--model", root / "model",
                 "--output", root / "submission.csv", "--report", root / "reproduction.json", "--threads", "1"],
            ]
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            for command in commands:
                with self.subTest(command=command[0]):
                    result = subprocess.run(
                        [sys.executable, "-m", "bootcamp_ranker", *map(str, command)],
                        cwd=root, env=environment, capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            verification = json.loads((root / "verification.json").read_text(encoding="utf-8"))
            self.assertTrue(all(verification["checks"].values()))
            reproduction = json.loads((root / "reproduction.json").read_text(encoding="utf-8"))
            self.assertTrue(reproduction["all_predictions_exactly_reproduced"])

    def test_top10_comparison_uses_string_ties_and_reports_changes_without_quality_claims(self):
        frame = pd.DataFrame([{"search_id": "q", "item_id": str(i), "score": 0.0} for i in range(12)]
                             + [{"search_id": "z", "item_id": i, "score": 0.0} for i in ("a", "b")])
        changed = frame.copy()
        changed.loc[changed.item_id.eq("9"), "score"] = 1.0
        with tempfile.TemporaryDirectory() as temporary:
            old, new = Path(temporary) / "old.csv", Path(temporary) / "new.csv"
            frame.to_csv(old, index=False)
            changed.iloc[::-1].to_csv(new, index=False)
            result = release.compare_predictions(new, old)
            self.assertEqual(result["queries_with_same_ordered_top10"], 1)
            self.assertEqual(result["queries_with_changed_ordered_top10"], 1)
            self.assertEqual(result["queries_with_changed_top1"], 1)
            self.assertEqual(result["top10_slots"], 12)
            self.assertAlmostEqual(result["mean_top10_overlap_fraction"], .95)
            self.assertIn("do not measure quality", result["note"])


if __name__ == "__main__":
    unittest.main()
