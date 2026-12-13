"""Проверки признаков на утечки, выравнивание, численную корректность и текстовую релевантность."""

import unittest

import numpy as np
import pandas as pd

from bootcamp_ranker.features import (
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    HISTORY_NUMERIC_FEATURES,
    build_features,
)


def example_frame():
    frame = pd.DataFrame({
        "search_id": ["q1", "q1", "q2"],
        "item_id": ["a", "b", "c"],
        "target": [3, 0, 1],
        "day": [1, 1, 2],
        "pctr": [0.2, 0.6, 0.5],
        "price": [100, 300, 20],
        "item_age_days": [5, 0, 10],
        "category": [1, 1, 2],
        "location_id": ["north", "south", None],
        "query": ["Ёлка красная", "кот", ""],
        "title": ["Красная елка большая", "котел", None],
    })
    for name in HISTORY_NUMERIC_FEATURES:
        frame[name] = [1.0, np.nan, 0.0]
    frame["price_vs_user_logcat_median_7d"] = [-1.0, np.nan, 0.0]
    return frame


class FeatureTests(unittest.TestCase):
    def test_feature_sets_are_nested_with_identical_common_values(self):
        frame = example_frame()
        base = build_features(frame, "base")
        history = build_features(frame, "history")
        text = build_features(frame, "text")
        self.assertTrue(set(base) < set(history) < set(text))
        pd.testing.assert_frame_equal(base, history[list(base)])
        pd.testing.assert_frame_equal(history, text[list(history)])
        self.assertEqual(list(text.columns[:len(base.columns)]), list(base.columns))

    def test_targets_and_item_identifiers_cannot_affect_features(self):
        frame = example_frame()
        expected = build_features(frame)
        changed = frame.copy()
        changed["target"] = [0, 3, 0]
        changed["item_id"] = ["secret", "different", "ids"]
        changed["future_target_mean"] = [999, 999, 999]
        pd.testing.assert_frame_equal(expected, build_features(changed))
        pd.testing.assert_frame_equal(expected, build_features(changed.drop(columns=["target", "item_id"])))
        self.assertFalse({"target", "search_id", "item_id", "query", "title", "future_target_mean"} & set(expected))

    def test_preserves_duplicate_nonconsecutive_index_and_input(self):
        frame = example_frame()
        frame.index = [91, 4, 91]
        before = frame.copy(deep=True)
        result = build_features(frame)
        self.assertEqual(result.index.tolist(), [91, 4, 91])
        np.testing.assert_array_equal(result["price"], [100, 300, 20])
        np.testing.assert_array_equal(result["price_search_median"], [200, 200, 20])
        pd.testing.assert_frame_equal(frame, before)

    def test_candidate_relative_features_match_hand_calculation(self):
        result = build_features(example_frame(), "base")
        np.testing.assert_allclose(result["price_to_search_median"], [0.5, 1.5, 1])
        np.testing.assert_allclose(result["pctr_search_mean"], [0.4, 0.4, 0.5])
        np.testing.assert_allclose(result["pctr_search_rank_pct"], [0.5, 1, 1])
        np.testing.assert_allclose(result["search_candidate_count"], [2, 2, 1])

    def test_unrelated_search_cannot_affect_existing_search_features(self):
        frame = example_frame()
        original = build_features(frame.iloc[:2])
        with_other_search = build_features(frame).iloc[:2]
        pd.testing.assert_frame_equal(original, with_other_search)

    def test_row_permutation_only_permutes_feature_rows(self):
        frame = example_frame()
        expected = build_features(frame)
        permuted = build_features(frame.iloc[[2, 0, 1]])
        pd.testing.assert_frame_equal(expected, permuted.loc[expected.index])

    def test_normalizes_russian_unicode_and_measures_token_overlap(self):
        result = build_features(example_frame())
        first = result.iloc[0]
        self.assertEqual(first["query_title_query_coverage"], 1.0)
        self.assertAlmostEqual(first["query_title_title_coverage"], 2 / 3, places=6)
        self.assertAlmostEqual(first["query_title_jaccard"], 2 / 3, places=6)
        self.assertEqual(first["query_title_shared_words"], 2)
        self.assertEqual(result.iloc[1]["query_title_shared_words"], 0)
        self.assertEqual(result.iloc[1]["query_in_title_phrase"], 0)

    def test_phrase_match_obeys_token_boundaries_and_normalizes_punctuation(self):
        frame = example_frame()
        frame["query"] = ["  ЁЛКА красная! ", "кот", "красная елка"]
        frame["title"] = ["елка, красная", "котел", "очень красная ёлка большая"]
        result = build_features(frame)
        np.testing.assert_array_equal(result["query_title_exact_match"], [1, 0, 0])
        np.testing.assert_array_equal(result["query_in_title_phrase"], [1, 0, 1])

    def test_empty_text_never_has_a_perfect_match(self):
        frame = example_frame()
        frame["query"] = [None, "", "  "]
        frame["title"] = [None, "", "a"]
        result = build_features(frame)
        self.assertTrue(result["query_title_exact_match"].eq(0).all())
        self.assertTrue(result["query_in_title_phrase"].eq(0).all())
        self.assertTrue(result["query_missing"].eq(1).all())
        self.assertTrue(result["query_title_query_coverage"].isna().all())
        self.assertTrue(result["query_title_jaccard"].iloc[:2].isna().all())
        self.assertEqual(result["query_title_jaccard"].iloc[2], 0)

    def test_redacted_marker_is_a_flag_not_a_relevance_token(self):
        frame = example_frame()
        frame["query"] = ["[СКРЫТО]", "кот [скрыто]", "кот"]
        frame["title"] = ["[скрыто]", "[ скрыто ]", "[скрыто] кот"]
        result = build_features(frame)
        np.testing.assert_array_equal(result["query_redacted"], [1, 1, 0])
        np.testing.assert_array_equal(result["title_redacted"], [1, 1, 1])
        self.assertEqual(result.iloc[0]["query_title_exact_match"], 0)
        self.assertEqual(result.iloc[1]["query_title_shared_words"], 0)
        self.assertEqual(result.iloc[2]["query_title_query_coverage"], 1)

    def test_missing_and_zero_values_produce_finite_or_missing_numerics(self):
        frame = example_frame()
        frame["price"] = [0, 0, np.inf]
        frame["pctr"] = [0, 0, -np.inf]
        frame["item_age_days"] = [-1, np.nan, 1e300]
        frame["user_views_7d"] = [0, np.inf, -1]
        result = build_features(frame)
        numeric = result.drop(columns=CATEGORICAL_FEATURES).to_numpy()
        self.assertTrue((np.isfinite(numeric) | np.isnan(numeric)).all())
        self.assertTrue(result["price_to_search_median"].isna().all())
        self.assertTrue(result["pctr_to_search_max"].isna().all())
        self.assertEqual(result.iloc[0]["price_log1p"], 0)
        self.assertEqual(result.iloc[2]["price_missing"], 1)
        self.assertTrue(result["item_age_days_log1p"].isna().all())
        self.assertTrue(result["user_views_7d_log1p"].iloc[1:].isna().all())

    def test_categorical_values_are_strings_and_have_missing_indicators(self):
        frame = example_frame()
        frame["category"] = ["", None, "books"]
        frame["location_id"] = ["  ", 3, pd.NA]
        result = build_features(frame)
        self.assertEqual(result["category"].tolist(), ["__MISSING__", "__MISSING__", "books"])
        self.assertEqual(result["location_id"].tolist(), ["__MISSING__", "3", "__MISSING__"])
        np.testing.assert_array_equal(result["category_missing"], [1, 1, 0])
        self.assertTrue(all(isinstance(value, str) for name in CATEGORICAL_FEATURES for value in result[name]))
        self.assertTrue(all(result[name].dtype == np.float32 for name in result if name not in CATEGORICAL_FEATURES))

    def test_missing_schema_or_unknown_feature_set_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "feature_set"):
            build_features(example_frame(), "everything")
        for column in BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES + HISTORY_NUMERIC_FEATURES + ["search_id", "query", "title"]:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "missing feature input"):
                build_features(example_frame().drop(columns=column))

    def test_missing_search_identifier_is_rejected(self):
        for value in (None, ""):
            frame = example_frame()
            frame.loc[0, "search_id"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "search_id"):
                build_features(frame)


if __name__ == "__main__":
    unittest.main()
