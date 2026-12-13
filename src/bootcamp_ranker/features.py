"""Детерминированные признаки без меток, доступные при ранжировании.

Каждый признак получен из текущей строки или кандидатов её поиска.
Не используются статистики целевой переменной и состояние, полученное при
обучении на объединении обучающей и валидационной выборок.
Три набора признаков вложены, что позволяет проверить вклад истории и текста.
"""

from __future__ import annotations

from functools import lru_cache
import re
import unicodedata

import numpy as np
import pandas as pd


CATEGORICAL_FEATURES = ["category", "location_id"]
BASE_NUMERIC_FEATURES = ["pctr", "price", "item_age_days", "day"]
HISTORY_NUMERIC_FEATURES = [
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
_HISTORY_LOG_FEATURES = [
    name for name in HISTORY_NUMERIC_FEATURES
    if name not in {"user_known", "user_history_present", "price_vs_user_logcat_median_7d"}
]
_TEXT_FEATURES = [
    "query_missing", "title_missing", "query_redacted", "title_redacted",
    "query_char_count", "title_char_count", "query_word_count", "title_word_count",
    "query_unique_word_count", "title_unique_word_count", "query_title_shared_words",
    "query_title_query_coverage", "query_title_title_coverage", "query_title_jaccard",
    "query_title_exact_match", "query_in_title_phrase",
]
_TOKEN = re.compile(r"[^\W_]+", flags=re.UNICODE)
_REDACTED = re.compile(r"\[\s*скрыто\s*\]")
_WHITESPACE = re.compile(r"\s+")


def _float32(values) -> np.ndarray:
    """Вернуть компактные признаки без бесконечных значений."""
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=np.float32).copy()
    result[~np.isfinite(result)] = np.nan
    return result


def _numeric(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    return _float32(values)


def _log_nonnegative(values: np.ndarray) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float32)
    valid = np.isfinite(values) & (values >= 0)
    result[valid] = np.log1p(values[valid])
    return result


def _ratio(numerator, denominator) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    result = np.full(len(numerator), np.nan, dtype=np.float64)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    np.divide(numerator, denominator, out=result, where=valid)
    return _float32(result)


def _text_features(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    # Ограниченные кэши не удерживают миллионы уникальных заголовков. Они
    # содержат только значения из текста и освобождаются после этой сборки.
    @lru_cache(maxsize=16384)
    def describe(text: str):
        normalized = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
        normalized = _WHITESPACE.sub(" ", normalized).strip()
        missing = not normalized
        redacted = bool(_REDACTED.search(normalized))
        cleaned = _WHITESPACE.sub(" ", _REDACTED.sub(" ", normalized)).strip()
        words = _TOKEN.findall(cleaned)
        return missing, redacted, len(cleaned), len(words), frozenset(words), " ".join(words)

    @lru_cache(maxsize=8192)
    def pair(query: str, title: str) -> tuple[float, ...]:
        q_missing, q_hidden, q_chars, q_words, q_tokens, q_phrase = describe(query)
        t_missing, t_hidden, t_chars, t_words, t_tokens, t_phrase = describe(title)
        shared = len(q_tokens & t_tokens)
        union = len(q_tokens | t_tokens)
        # Неопределённое покрытие считается пропуском. В частности, две пустые
        # строки никогда не получают идеальное перекрытие или оценку точного совпадения.
        return (
            float(q_missing), float(t_missing), float(q_hidden), float(t_hidden),
            float(q_chars), float(t_chars), float(q_words), float(t_words),
            float(len(q_tokens)), float(len(t_tokens)), float(shared),
            shared / len(q_tokens) if q_tokens else np.nan,
            shared / len(t_tokens) if t_tokens else np.nan,
            shared / union if union else np.nan,
            float(bool(q_phrase) and q_phrase == t_phrase),
            float(bool(q_phrase) and f" {q_phrase} " in f" {t_phrase} "),
        )

    query_values = frame["query"].fillna("").astype(str).to_numpy()
    title_values = frame["title"].fillna("").astype(str).to_numpy()
    values = np.empty((len(frame), len(_TEXT_FEATURES)), dtype=np.float32)
    for position, (query, title) in enumerate(zip(query_values, title_values)):
        values[position] = pair(query, title)
    return {name: values[:, position] for position, name in enumerate(_TEXT_FEATURES)}


def build_features(frame: pd.DataFrame, feature_set: str = "text") -> pd.DataFrame:
    """Построить фиксированную матрицу признаков base, history или text.

    Идентификатор search_id используется только для признаков относительно кандидатов
    того же поиска и никогда не возвращается. Исходные идентификаторы объектов,
    строки запросов и заголовков, а также целевая переменная не становятся
    столбцами модели. Порядок строк и индекс входных данных сохраняются точно,
    включая повторяющиеся и непоследовательные значения индекса.

    Пропущенные и недопустимые числа остаются NaN; деление на ноль даёт NaN.
    Значения категорий и локаций — строки с явным маркером пропуска.
    Все числовые результаты имеют тип float32 для экономии памяти на полных данных.
    """
    if feature_set not in {"base", "history", "text"}:
        raise ValueError("feature_set must be one of: base, history, text")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("column names must be unique")
    required = {"search_id", *BASE_NUMERIC_FEATURES, *CATEGORICAL_FEATURES}
    if feature_set in {"history", "text"}:
        required.update(HISTORY_NUMERIC_FEATURES)
    if feature_set == "text":
        required.update({"query", "title"})
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"missing feature input columns: {sorted(missing_columns)}")
    if frame["search_id"].isna().any() or frame["search_id"].astype("string").eq("").any():
        raise ValueError("search_id must not be missing or empty")

    result: dict[str, np.ndarray] = {}
    numeric = {}
    for name in BASE_NUMERIC_FEATURES:
        numeric[name] = _numeric(frame, name)
        result[name] = numeric[name]
        result[f"{name}_missing"] = np.isnan(numeric[name]).astype(np.float32)
        result[f"{name}_log1p"] = _log_nonnegative(numeric[name])
    for name in CATEGORICAL_FEATURES:
        values = frame[name].astype("string")
        absent = values.isna() | values.str.strip().eq("").fillna(False)
        result[name] = values.mask(absent, "__MISSING__").to_numpy(dtype=object)
        result[f"{name}_missing"] = absent.to_numpy(dtype=np.float32)

    # Внутренние позиционные индексы не позволяют pandas выравнивать данные
    # по индексу вызывающей стороны, который может быть повторяющимся или непоследовательным.
    group_codes, _ = pd.factorize(frame["search_id"].astype("string"), sort=False)
    price = pd.Series(numeric["price"])
    pctr = pd.Series(numeric["pctr"])
    price_groups = price.groupby(group_codes, sort=False)
    pctr_groups = pctr.groupby(group_codes, sort=False)
    price_median = price_groups.transform("median").to_numpy()
    pctr_mean = pctr_groups.transform("mean").to_numpy()
    pctr_max = pctr_groups.transform("max").to_numpy()
    result["search_candidate_count"] = _float32(np.bincount(group_codes)[group_codes])
    result["price_search_median"] = _float32(price_median)
    result["price_to_search_median"] = _ratio(numeric["price"], price_median)
    result["price_minus_search_median"] = _float32(numeric["price"] - price_median)
    result["price_search_rank_pct"] = _float32(price_groups.rank(method="average", pct=True).to_numpy())
    result["pctr_search_mean"] = _float32(pctr_mean)
    result["pctr_minus_search_mean"] = _float32(numeric["pctr"] - pctr_mean)
    result["pctr_search_max"] = _float32(pctr_max)
    result["pctr_to_search_max"] = _ratio(numeric["pctr"], pctr_max)
    result["pctr_search_rank_pct"] = _float32(pctr_groups.rank(method="average", pct=True).to_numpy())

    if feature_set in {"history", "text"}:
        for name in HISTORY_NUMERIC_FEATURES:
            values = _numeric(frame, name)
            result[name] = values
            result[f"{name}_missing"] = np.isnan(values).astype(np.float32)
            if name in _HISTORY_LOG_FEATURES:
                result[f"{name}_log1p"] = _log_nonnegative(values)
    if feature_set == "text":
        result.update(_text_features(frame))
    return pd.DataFrame(result, index=frame.index)
