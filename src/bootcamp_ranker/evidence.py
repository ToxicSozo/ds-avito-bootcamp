"""Парные сравнения по запросам с явными предположениями о неопределённости."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd


def paired_comparison(candidate: pd.DataFrame, baseline: pd.DataFrame,
                      seed: int = 42, draws: int = 1000) -> dict:
    """Бутстреп сопоставленных поисков, а не отдельных строк кандидатов.

    Интервал условен при фиксированном разбиении и предполагает независимость поисков.
    Повторяющиеся пользователи и объекты, а также временная зависимость могут
    сделать его чрезмерно уверенным; он не доказывает улучшение на скрытом тесте.
    Интервал не учитывает смещение выбора модели, если модель выбрана на этом разбиении.
    """
    if isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 1:
        raise ValueError("draws must be a positive integer")
    draws = int(draws)
    joined = candidate[["search_id", "ndcg"]].merge(
        baseline[["search_id", "ndcg"]], on="search_id", how="outer",
        suffixes=("_candidate", "_baseline"), validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Comparisons must contain exactly the same searches")
    if not joined.ndcg_candidate.isna().equals(joined.ndcg_baseline.isna()):
        raise ValueError("Positive-action query masks differ")
    values = joined[["ndcg_candidate", "ndcg_baseline"]].to_numpy(dtype=float)
    observed = values[~np.isnan(values)]
    if not np.isfinite(observed).all() or ((observed < -1e-12) | (observed > 1 + 1e-12)).any():
        raise ValueError("Observed NDCGs must be finite values in [0, 1]")
    delta = (joined.ndcg_candidate - joined.ndcg_baseline).dropna().to_numpy()
    if not len(delta):
        raise ValueError("No eligible searches in comparison")
    rng = np.random.default_rng(seed)
    boot_means = np.empty(draws)
    for i in range(draws):
        boot_means[i] = rng.choice(delta, size=len(delta), replace=True).mean()
    lower, upper = np.quantile(boot_means, [0.025, 0.975])
    return {"eligible_searches": len(delta), "mean_delta": float(delta.mean()),
            "bootstrap_95_percent_interval": [float(lower), float(upper)],
            "fraction_improved": float((delta > 0).mean()), "bootstrap_draws": draws,
            "assumption": "paired searches are independent; conditional on this split",
            "selection_caveat": "exploratory if selected on this split; model-selection bias not corrected"}
