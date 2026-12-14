"""Попарное посимвольное сходство и признаки word-IDF по обучающей выборке."""

from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

from bootcamp_ranker.features import _REDACTED, _TOKEN, _WHITESPACE, _float32
from bootcamp_ranker.provenance import staging_file

CHAR_COLUMNS = ["char_ngram_cosine", "char_ngram_jaccard", "char_query_coverage", "char_cosine_rank_pct"]
IDF_COLUMNS = ["idf_query_coverage", "idf_title_coverage", "idf_jaccard", "word_tfidf_cosine", "idf_coverage_rank_pct"]


def tokens(text):
    normalized = unicodedata.normalize("NFKC", str(text)).lower().replace("ё", "е")
    cleaned = _WHITESPACE.sub(" ", _REDACTED.sub(" ", normalized)).strip()
    return tuple(_TOKEN.findall(cleaned))


class LexicalSignals:
    def __init__(self):
        self.documents = None
        self.document_frequency = {}

    def fit(self, training_frame):
        """Один документ на уникальную пару (item_id, нормализованный непустой заголовок).

        Обучение на всех заголовках обучающего окна до фильтрации запросов по меткам.
        Целевая переменная и текст запроса не используются. Валидация и тест в обучение не входят.
        """
        seen, frequency = set(), Counter()
        for item, title in training_frame[["item_id", "title"]].fillna("").itertuples(index=False, name=None):
            words = tokens(title)
            if not words:
                continue
            key = (str(item), words)
            if key in seen:
                continue
            seen.add(key)
            frequency.update(set(words))
        self.documents = len(seen)
        self.document_frequency = dict(frequency)
        return self

    def idf(self, word):
        if self.documents is None:
            raise ValueError("Fit the training-window document statistics first")
        # Для незнакомых слов df=0; словарь по валидации не строится.
        return 1.0 + math.log((1.0 + self.documents) / (1.0 + self.document_frequency.get(word, 0)))

    def save(self, path):
        if self.documents is None:
            raise ValueError("Cannot save unfitted statistics")
        with staging_file(path) as staging:
            with staging.open("w", encoding="utf-8") as handle:
                json.dump({"version": 1, "documents": self.documents,
                           "document_frequency": self.document_frequency,
                           "idf_formula": "1+log((N+1)/(df+1)); unseen df=0",
                           "corpus": "all training-window unique (item_id,normalized title), nonempty"},
                          handle, ensure_ascii=False, sort_keys=True)

    @classmethod
    def load(cls, path):
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if value["version"] != 1:
            raise ValueError("Unsupported lexical statistics version")
        result = cls()
        result.documents = int(value["documents"])
        result.document_frequency = value["document_frequency"]
        return result

    def transform(self, frame):
        if self.documents is None:
            raise ValueError("Fit training statistics before transform")

        @lru_cache(maxsize=2048)
        def describe(text):
            words = tokens(text)
            word_tf = Counter(words)
            grams = Counter()
            for word in words:
                padded = " " + word + " "
                for length in (3, 4, 5):
                    grams.update(padded[i:i + length] for i in range(len(padded) - length + 1))
            weighted = {word: count * self.idf(word) for word, count in word_tf.items()}
            word_norm = math.sqrt(math.fsum(weight * weight for weight in weighted.values()))
            char_norm = math.sqrt(math.fsum(count * count for count in grams.values()))
            return frozenset(words), grams, weighted, word_norm, char_norm

        @lru_cache(maxsize=8192)
        def pair(query, title):
            q, qgrams, qweights, qnorm, qc_norm = describe(query)
            t, tgrams, tweights, tnorm, tc_norm = describe(title)
            shared_grams, union_grams = qgrams.keys() & tgrams.keys(), qgrams.keys() | tgrams.keys()
            char_dot = math.fsum(qgrams[g] * tgrams[g] for g in shared_grams)
            shared, union = q & t, q | t
            shared_weight = math.fsum(self.idf(word) for word in shared)
            q_weight = math.fsum(self.idf(word) for word in q)
            t_weight = math.fsum(self.idf(word) for word in t)
            union_weight = math.fsum(self.idf(word) for word in union)
            word_dot = math.fsum(qweights[word] * tweights[word] for word in shared)
            return (
                char_dot / (qc_norm * tc_norm) if qc_norm and tc_norm else np.nan,
                len(shared_grams) / len(union_grams) if union_grams else np.nan,
                len(shared_grams) / len(qgrams) if qgrams else np.nan,
                shared_weight / q_weight if q_weight else np.nan,
                shared_weight / t_weight if t_weight else np.nan,
                shared_weight / union_weight if union_weight else np.nan,
                word_dot / (qnorm * tnorm) if qnorm and tnorm else np.nan,
            )

        values = np.empty((len(frame), 7), dtype=np.float32)
        for i, (query, title) in enumerate(zip(frame["query"].fillna("").astype(str), frame.title.fillna("").astype(str))):
            values[i] = pair(query, title)
        groups = pd.factorize(frame.search_id.astype("string"), sort=False)[0]
        char_rank = pd.Series(values[:, 0]).groupby(groups, sort=False).rank(method="average", pct=True).to_numpy()
        idf_rank = pd.Series(values[:, 3]).groupby(groups, sort=False).rank(method="average", pct=True).to_numpy()
        columns = {CHAR_COLUMNS[0]: values[:, 0], CHAR_COLUMNS[1]: values[:, 1], CHAR_COLUMNS[2]: values[:, 2],
                   CHAR_COLUMNS[3]: char_rank, IDF_COLUMNS[0]: values[:, 3], IDF_COLUMNS[1]: values[:, 4],
                   IDF_COLUMNS[2]: values[:, 5], IDF_COLUMNS[3]: values[:, 6], IDF_COLUMNS[4]: idf_rank}
        return pd.DataFrame({name: _float32(value) for name, value in columns.items()}, index=frame.index)
