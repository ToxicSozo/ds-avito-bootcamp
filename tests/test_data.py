"""Independent checks of grouped sampling, chronology, and paired evidence."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bootcamp_ranker.data import read_data, temporal_partitions
from bootcamp_ranker.evidence import paired_comparison


def candidates(searches=30, items_per_search=3):
    rows = []
    for search in range(searches):
        for item in range(items_per_search):
            rows.append({
                "search_id": f"search-{search:03d}",
                "item_id": f"item-{search:03d}-{item}",
                "day": search % 5,
                "pctr": (item + 1) / 10,
                "price": 100 + search,
                "item_age_days": item,
                "category": "NA" if search == 0 else "7",
                "location_id": "NULL" if search == 0 else "11",
                "query": "NA" if search == 0 else "a query",
                "title": "NULL" if search == 0 else f"a title {item}",
                "target": [0, 1, 3][item % 3],
            })
    return pd.DataFrame(rows)


class ReadDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, frame, name="candidates.csv.gz"):
        path = self.folder / name
        frame.to_csv(path, index=False)
        return path

    @staticmethod
    def normalized(frame):
        return frame.sort_values(["search_id", "item_id"]).reset_index(drop=True)

    def test_hash_sampling_keeps_whole_searches_across_chunk_boundaries(self):
        original = candidates()
        path = self.write(original)
        selected = read_data(path, sample_fraction=0.5, seed=17, chunksize=2)
        self.assertGreater(selected.search_id.nunique(), 0)
        self.assertLess(selected.search_id.nunique(), original.search_id.nunique())
        self.assertTrue(selected.groupby("search_id").size().eq(3).all())
        expected = original.loc[original.search_id.isin(selected.search_id)]
        self.assertEqual(set(map(tuple, selected[["search_id", "item_id"]].to_numpy())),
                         set(map(tuple, expected[["search_id", "item_id"]].to_numpy())))

    def test_sampling_is_repeatable_chunk_size_and_source_order_independent(self):
        original = candidates()
        first = self.write(original, "ordered.csv.gz")
        second = self.write(original.sample(frac=1, random_state=91), "shuffled.csv.gz")
        expected = self.normalized(read_data(first, 0.5, seed=17, chunksize=1))
        for path, chunk_size in ((first, 7), (second, 2), (second, 1000)):
            with self.subTest(path=path.name, chunksize=chunk_size):
                actual = self.normalized(read_data(path, 0.5, seed=17, chunksize=chunk_size))
                pd.testing.assert_frame_equal(actual, expected)

    def test_different_seed_changes_selected_groups(self):
        path = self.write(candidates(searches=100))
        first = read_data(path, 0.5, seed=17, chunksize=11)
        second = read_data(path, 0.5, seed=18, chunksize=11)
        self.assertNotEqual(set(first.search_id), set(second.search_id))

    def test_full_read_preserves_missing_like_text_and_numeric_missingness(self):
        frame = candidates(searches=2)
        frame.loc[0, "pctr"] = np.nan
        actual = read_data(self.write(frame), chunksize=1)
        self.assertEqual(len(actual), len(frame))
        self.assertEqual(actual.loc[0, "category"], "NA")
        self.assertEqual(actual.loc[0, "location_id"], "NULL")
        self.assertEqual(actual.loc[0, "query"], "NA")
        self.assertEqual(actual.loc[0, "title"], "NULL")
        self.assertTrue(np.isnan(actual.loc[0, "pctr"]))

    def test_duplicate_pair_is_rejected_even_across_chunks(self):
        frame = candidates(searches=2)
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_data(self.write(frame), chunksize=2)

    def test_pctr_baseline_preserves_distinct_float64_scores(self):
        frame = candidates(searches=1)
        frame.loc[0, "pctr"] = 0.1
        frame.loc[1, "pctr"] = 0.1000000001
        actual = read_data(self.write(frame), chunksize=1)
        self.assertEqual(actual.pctr.dtype, np.dtype("float64"))
        self.assertGreater(actual.loc[1, "pctr"], actual.loc[0, "pctr"])

    def test_empty_identifiers_are_rejected(self):
        for column in ("search_id", "item_id"):
            with self.subTest(column=column):
                frame = candidates(searches=1)
                frame.loc[1, column] = ""
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    read_data(self.write(frame, column + ".csv.gz"), chunksize=1)

    def test_missing_required_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing input columns"):
            read_data(self.write(candidates().drop(columns="title")))

    def test_sampling_arguments_are_validated(self):
        path = self.write(candidates())
        for fraction in (0, -0.5, 1.01, np.nan):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                read_data(path, sample_fraction=fraction)
        with self.assertRaises(ValueError):
            read_data(path, chunksize=0)


class TemporalPartitionTests(unittest.TestCase):
    def test_five_day_default_split_purges_full_target_windows(self):
        frame = candidates(searches=10)
        split = temporal_partitions(frame)
        self.assertEqual(set(split.train.day), {0})
        self.assertEqual(set(split.validation.day), {2})
        self.assertEqual(set(split.holdout.day), {4})
        self.assertEqual(split.description["purged_days"], [1, 3])
        self.assertEqual(split.description["purged_rows"], len(frame.loc[frame.day.isin([1, 3])]))
        self.assertFalse(split.description["holdout_evaluated"])
        parts = (split.train, split.validation, split.holdout)
        for index, part in enumerate(parts):
            self.assertTrue(part.groupby("search_id").size().eq(3).all())
            for other in parts[index + 1:]:
                self.assertFalse(set(part.search_id) & set(other.search_id))

    def test_source_order_does_not_change_temporal_assignment(self):
        frame = candidates(searches=10)
        ordered = temporal_partitions(frame)
        shuffled = temporal_partitions(frame.sample(frac=1, random_state=12))
        self.assertEqual(ordered.description, shuffled.description)
        for name in ("train", "validation", "holdout"):
            self.assertEqual(set(getattr(ordered, name).search_id), set(getattr(shuffled, name).search_id))

    def test_holdout_can_be_disabled_without_losing_validation_gap(self):
        split = temporal_partitions(candidates(searches=10), holdout_days=0)
        self.assertEqual(set(split.train.day), {0, 1, 2})
        self.assertEqual(set(split.validation.day), {4})
        self.assertTrue(split.holdout.empty)
        self.assertEqual(split.description["purged_days"], [3])

    def test_one_search_on_multiple_days_is_rejected(self):
        frame = candidates(searches=10)
        frame.loc[0, "day"] = 1
        with self.assertRaisesRegex(ValueError, "search spans"):
            temporal_partitions(frame)

    def test_invalid_days_and_impossible_splits_are_rejected(self):
        for value in (np.nan, np.inf, 1.5):
            with self.subTest(day=value):
                frame = candidates(searches=10)
                frame["day"] = frame["day"].astype(float)
                frame.loc[0, "day"] = value
                with self.assertRaisesRegex(ValueError, "finite integer"):
                    temporal_partitions(frame)
        frame = candidates(searches=10)
        for options in ({"holdout_days": 5}, {"valid_days": 4}, {"gap_days": 5},
                        {"valid_days": 0}, {"holdout_days": -1}, {"gap_days": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                temporal_partitions(frame, **options)


class PairedComparisonTests(unittest.TestCase):
    @staticmethod
    def frame(scores, ids=None):
        return pd.DataFrame({"search_id": ids or [f"s{i}" for i in range(len(scores))], "ndcg": scores})

    def test_identical_models_have_zero_difference_and_zero_interval(self):
        scores = self.frame([0.3, np.nan, 0.8])
        result = paired_comparison(scores, scores.copy(), seed=4, draws=50)
        self.assertEqual(result["eligible_searches"], 2)
        self.assertEqual(result["mean_delta"], 0)
        self.assertEqual(result["bootstrap_95_percent_interval"], [0, 0])
        self.assertEqual(result["fraction_improved"], 0)

    def test_matching_uses_search_ids_and_bootstrap_seed_is_repeatable(self):
        candidate = self.frame([0.9, 0.1, 0.7, 0.5])
        baseline = self.frame([0.3, 0.3, 0.2, 0.6]).iloc[[2, 0, 3, 1]]
        first = paired_comparison(candidate, baseline, seed=19, draws=100)
        second = paired_comparison(candidate, baseline, seed=19, draws=100)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["mean_delta"], 0.2)
        self.assertEqual(first["fraction_improved"], 0.5)
        lower, upper = first["bootstrap_95_percent_interval"]
        self.assertLessEqual(lower, upper)
        self.assertGreaterEqual(lower, -0.2)
        self.assertLessEqual(upper, 0.6)

    def test_different_query_sets_and_action_masks_are_rejected(self):
        for candidate, baseline in (
            (self.frame([0.3], ["a"]), self.frame([0.4], ["b"])),
            (self.frame([np.nan, 0.3]), self.frame([0.4, np.nan])),
            (self.frame([np.nan]), self.frame([np.nan])),
            (self.frame([0.3, 0.4], ["a", "a"]), self.frame([0.2], ["a"])),
        ):
            with self.subTest(candidate=candidate.to_dict()), self.assertRaises(ValueError):
                paired_comparison(candidate, baseline, draws=20)

    def test_invalid_number_of_bootstrap_draws_is_rejected(self):
        scores = self.frame([0.3])
        with self.assertRaisesRegex(ValueError, "draws"):
            paired_comparison(scores, scores, draws=0)

    def test_infinite_query_metrics_are_rejected(self):
        with self.assertRaises(ValueError):
            paired_comparison(self.frame([np.inf]), self.frame([0.2]), draws=10)


if __name__ == "__main__":
    unittest.main()
