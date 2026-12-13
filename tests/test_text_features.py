"""Изоляция IDF обучающей выборки, нормализация, сходство и выравнивание по позициям."""

import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from bootcamp_ranker.text_features import LexicalSignals, tokens


def corpus():
    return pd.DataFrame({"item_id": ["a", "b", "c"],
                         "title": ["общий редкий", "общий товар", "общий другое"],
                         "target": [0, 1, 3]})


def candidates():
    return pd.DataFrame({"search_id": ["q", "q", "other"], "item_id": ["a", "b", "c"],
                         "query": ["общий редкий", "общий редкий", "Ёлка"],
                         "title": ["общий", "редкий", "елка"], "target": [0, 3, 0]})


class LexicalTests(unittest.TestCase):
    def test_smooth_idf_and_rare_match_weight(self):
        fitted = LexicalSignals().fit(corpus())
        self.assertAlmostEqual(fitted.idf("общий"), 1)
        self.assertAlmostEqual(fitted.idf("редкий"), 1 + math.log(2))
        features = fitted.transform(candidates())
        self.assertGreater(features.idf_query_coverage.iloc[1], features.idf_query_coverage.iloc[0])
        self.assertAlmostEqual(features.idf_query_coverage.iloc[1],
                               (1 + math.log(2)) / (2 + math.log(2)), places=6)

    def test_fit_ignores_labels_and_duplicate_impressions(self):
        frame = corpus()
        duplicate = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
        duplicate.target = [3, 0, 0, 1]
        a, b = LexicalSignals().fit(frame), LexicalSignals().fit(duplicate)
        self.assertEqual(a.documents, 3)
        self.assertEqual(a.documents, b.documents)
        self.assertEqual(a.document_frequency, b.document_frequency)
        minimal = LexicalSignals().fit(frame[["item_id", "title"]])
        self.assertEqual(a.document_frequency, minimal.document_frequency)

    def test_validation_text_does_not_change_fitted_vocabulary(self):
        fitted = LexicalSignals().fit(corpus())
        before = copy.deepcopy(fitted.__dict__)
        frame = candidates()
        frame["query"] = "неизвестный"
        frame["title"] = "неизвестный"
        output = fitted.transform(frame)
        self.assertEqual(before, fitted.__dict__)
        self.assertNotIn("неизвестный", fitted.document_frequency)
        self.assertEqual(fitted.idf("неизвестный"), 1 + math.log(4))
        np.testing.assert_array_equal(output.idf_query_coverage, [1, 1, 1])

    def test_char_similarity_handles_typo_without_inventing_word_match(self):
        fitted = LexicalSignals().fit(corpus())
        frame = candidates().iloc[:1].copy()
        frame["query"], frame["title"] = "телефон", "телефн"
        output = fitted.transform(frame).iloc[0]
        self.assertGreater(output.char_ngram_cosine, 0)
        self.assertLess(output.char_ngram_cosine, 1)
        self.assertEqual(output.idf_query_coverage, 0)
        self.assertEqual(output.word_tfidf_cosine, 0)

    def test_unicode_redaction_and_empty_text(self):
        self.assertEqual(tokens(" ЁЛКА  [СКРЫТО] "), ("елка",))
        fitted = LexicalSignals().fit(corpus())
        frame = candidates()
        frame["query"] = ["Ёлка", "[скрыто]", ""]
        frame["title"] = ["елка", "[скрыто]", None]
        output = fitted.transform(frame)
        self.assertEqual(output.char_ngram_cosine.iloc[0], 1)
        self.assertEqual(output.word_tfidf_cosine.iloc[0], 1)
        self.assertTrue(output.char_ngram_cosine.iloc[1:].isna().all())
        self.assertTrue(output.idf_query_coverage.iloc[1:].isna().all())
        self.assertFalse(np.isinf(output.to_numpy()).any())

    def test_permutation_duplicate_indices_and_unrelated_queries(self):
        fitted = LexicalSignals().fit(corpus())
        frame = candidates()
        expected = fitted.transform(frame)
        pd.testing.assert_frame_equal(expected, fitted.transform(frame.iloc[[2, 0, 1]]).loc[expected.index])
        pd.testing.assert_frame_equal(expected.iloc[:2], fitted.transform(frame.iloc[:2]))
        frame.index = [7, 7, -1]
        actual = fitted.transform(frame)
        pd.testing.assert_frame_equal(expected.reset_index(drop=True), actual.reset_index(drop=True))
        self.assertEqual(actual.index.tolist(), [7, 7, -1])
        self.assertTrue(all(dtype == np.float32 for dtype in actual.dtypes))

    def test_transform_ignores_target_and_item_ids(self):
        fitted = LexicalSignals().fit(corpus())
        frame = candidates()
        expected = fitted.transform(frame)
        frame.target = [3, 0, 1]
        frame.item_id = ["new", "ids", "irrelevant"]
        pd.testing.assert_frame_equal(expected, fitted.transform(frame))

    def test_serialized_fitter_reproduces_features_exactly(self):
        fitted = LexicalSignals().fit(corpus())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "idf.json"
            fitted.save(path)
            restored = LexicalSignals.load(path)
            pd.testing.assert_frame_equal(fitted.transform(candidates()), restored.transform(candidates()))
            with self.assertRaises(FileExistsError):
                fitted.save(path)

    def test_unfitted_transform_is_rejected(self):
        with self.assertRaises(ValueError):
            LexicalSignals().transform(candidates())


if __name__ == "__main__":
    unittest.main()
