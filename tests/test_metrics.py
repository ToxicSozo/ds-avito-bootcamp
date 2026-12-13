"""Проверки официальной метрики ручными расчётами и независимым эталоном."""

import math
import unittest

import numpy as np
import pandas as pd

from bootcamp_ranker.metrics import ndcg_at_k, ndcg_per_search


def reference_ndcg(frame, k=10):
    """Небольшой понятный эталон; намеренно не векторизован, в отличие от рабочего кода."""
    values = []
    rows = frame.to_dict("records")
    for search in {str(row["search_id"]) for row in rows}:
        group = [row for row in rows if str(row["search_id"]) == search]
        ideal = sorted((float(row["target"]) for row in group), reverse=True)
        if not any(ideal):
            continue
        predicted = sorted(group, key=lambda row: (-float(row["score"]), str(row["item_id"])))
        dcg = sum(float(row["target"]) / math.log2(pos + 2) for pos, row in enumerate(predicted[:k]))
        idcg = sum(target / math.log2(pos + 2) for pos, target in enumerate(ideal[:k]))
        values.append(dcg / idcg)
    return sum(values) / len(values)


class NdcgTests(unittest.TestCase):
    def frame(self, targets, scores, items=None, searches=None):
        n = len(targets)
        return pd.DataFrame({
            "search_id": searches if searches is not None else ["q"] * n,
            "item_id": items if items is not None else [f"item_{i:03d}" for i in range(n)],
            "target": targets,
            "score": scores,
        })

    def test_perfect_and_reversed_order_use_linear_gains(self):
        perfect = self.frame([3, 1, 0], [3, 2, 1])
        self.assertAlmostEqual(ndcg_at_k(perfect), 1.0)
        reversed_order = self.frame([3, 1, 0], [1, 2, 3])
        expected = (1 / math.log2(3) + 3 / math.log2(4)) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(reversed_order), expected)
        exponential_gain_answer = (1 / math.log2(3) + 7 / math.log2(4)) / (7 + 1 / math.log2(3))
        self.assertNotAlmostEqual(ndcg_at_k(reversed_order), exponential_gain_answer)

    def test_tied_scores_use_lexical_item_id_not_row_order(self):
        frame = self.frame([3, 0, 1], [0, 0, 0], items=["2", "10", "a"])
        expected = (3 / math.log2(3) + 1 / math.log2(4)) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(frame), expected)
        self.assertAlmostEqual(ndcg_at_k(frame.iloc[::-1]), expected)

    def test_numeric_identifiers_are_also_compared_as_strings(self):
        frame = self.frame([3, 0], [0, 0], items=[2, 10])
        self.assertAlmostEqual(ndcg_at_k(frame), 1 / math.log2(3))

    def test_no_action_queries_are_excluded(self):
        frame = self.frame([0, 0, 3], [10, 0, 0], searches=["empty", "empty", "positive"])
        self.assertEqual(ndcg_at_k(frame), 1.0)
        per_search = ndcg_per_search(frame).set_index("search_id")
        self.assertTrue(math.isnan(per_search.loc["empty", "ndcg"]))
        self.assertEqual(per_search.loc["empty", "idcg"], 0.0)

    def test_each_search_has_equal_weight_regardless_of_its_size(self):
        frame = self.frame([3, 0, 0, 0, 0, 0, 1], [2, 1, 10, 9, 8, 7, 0], searches=["small"] * 2 + ["large"] * 5)
        expected = (1 + 1 / math.log2(6)) / 2
        self.assertAlmostEqual(ndcg_at_k(frame), expected)

    def test_top_ten_ignores_action_at_position_eleven(self):
        frame = self.frame([0] * 10 + [3], list(range(11, 0, -1)))
        self.assertEqual(ndcg_at_k(frame), 0.0)
        self.assertAlmostEqual(ndcg_at_k(frame, k=11), 1 / math.log2(12))

    def test_short_groups_and_k_one(self):
        frame = self.frame([1, 3], [2, 1])
        self.assertAlmostEqual(ndcg_at_k(frame, k=1), 1 / 3)
        self.assertAlmostEqual(ndcg_at_k(frame, k=100), reference_ndcg(frame, k=100))

    def test_custom_columns_and_nonconsecutive_index(self):
        frame = self.frame([3, 1], [2, 1]).rename(columns={"score": "prediction", "target": "label"})
        frame.index = [500, 300]
        self.assertAlmostEqual(ndcg_at_k(frame, "prediction", "label"), 1.0)

    def test_does_not_mutate_input(self):
        frame = self.frame([3, 0, 1], [1, 3, 2])
        before = frame.copy(deep=True)
        ndcg_per_search(frame)
        pd.testing.assert_frame_equal(frame, before)

    def test_matches_independent_reference_on_many_random_groups(self):
        rng = np.random.default_rng(2027)
        rows = []
        for search in range(75):
            size = int(rng.integers(1, 28))
            for item in range(size):
                rows.append({"search_id": f"s{search}", "item_id": str(item), "target": int(rng.choice([0, 1, 3])), "score": int(rng.integers(-2, 3))})
        frame = pd.DataFrame(rows).sample(frac=1, random_state=17)
        for k in (1, 3, 10, 50):
            with self.subTest(k=k):
                self.assertAlmostEqual(ndcg_at_k(frame, k=k), reference_ndcg(frame, k=k), places=13)

    def test_rejects_nonfinite_scores_and_invalid_targets(self):
        for score in (float("nan"), float("inf"), -float("inf"), "not a number"):
            with self.subTest(score=score), self.assertRaises(ValueError):
                ndcg_at_k(self.frame([1], [score]))
        for target in (-1, 2, float("nan"), float("inf")):
            with self.subTest(target=target), self.assertRaises(ValueError):
                ndcg_at_k(self.frame([target], [1]))

    def test_rejects_duplicate_or_missing_identifiers(self):
        frames = [
            self.frame([1, 3], [1, 2], items=["same", "same"]),
            self.frame([1], [1], items=[None]),
            self.frame([1], [1], items=[""]),
            self.frame([1], [1], searches=[None]),
        ]
        for frame in frames:
            with self.subTest(frame=frame.to_dict()), self.assertRaises(ValueError):
                ndcg_at_k(frame)

    def test_all_zero_and_empty_inputs_have_no_defined_mean(self):
        with self.assertRaisesRegex(ValueError, "no search contains"):
            ndcg_at_k(self.frame([0, 0], [1, 2]))
        with self.assertRaisesRegex(ValueError, "at least one row"):
            ndcg_at_k(self.frame([], []))

    def test_rejects_invalid_cutoffs_and_missing_columns(self):
        frame = self.frame([1], [1])
        for k in (0, -1, 1.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                ndcg_at_k(frame, k=k)
        with self.assertRaisesRegex(ValueError, "missing metric columns"):
            ndcg_at_k(frame.drop(columns="target"))


if __name__ == "__main__":
    unittest.main()
