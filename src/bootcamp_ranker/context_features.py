"""Девять контекстных признаков внутри запроса без использования меток."""

import numpy as np
import pandas as pd

from bootcamp_ranker.features import _float32


CONTEXT = [
    "pctr_search_std", "pctr_search_z", "age_search_median",
    "age_minus_search_median", "age_search_rank_pct", "location_search_share",
    "coverage_search_rank_pct", "jaccard_search_rank_pct", "coverage_minus_search_mean",
]


def extra_features(frame, base):
    """Вычисляет только контекстные столбцы итоговой и базовой моделей."""
    groups = pd.factorize(frame.search_id.astype("string"), sort=False)[0]
    pctr = pd.Series(base.pctr.to_numpy())
    age = pd.Series(base.item_age_days.to_numpy())
    grouped = pctr.groupby(groups, sort=False)
    std = grouped.transform("std").to_numpy(dtype=float)
    center = pctr.to_numpy() - grouped.transform("mean").to_numpy()
    z = np.full(len(frame), np.nan)
    np.divide(center, std, out=z, where=np.isfinite(std) & (std > 0))
    flat = (std == 0) | (grouped.transform("count").to_numpy() == 1)
    z[flat & np.isfinite(pctr.to_numpy())] = 0.0
    age_groups = age.groupby(groups, sort=False)
    age_median = age_groups.transform("median").to_numpy()
    locations = pd.DataFrame({"g": groups, "loc": base.location_id.to_numpy()})
    sizes = np.bincount(groups)[groups]
    location_share = locations.groupby(["g", "loc"], sort=False).g.transform("size").to_numpy() / sizes
    location_share[base.location_id_missing.to_numpy() > 0] = np.nan
    coverage = pd.Series(base.query_title_query_coverage.to_numpy())
    jaccard = pd.Series(base.query_title_jaccard.to_numpy())
    result = dict(zip(CONTEXT, [
        std, z, age_median, age.to_numpy() - age_median,
        age_groups.rank(method="average", pct=True).to_numpy(), location_share,
        coverage.groupby(groups, sort=False).rank(method="average", pct=True).to_numpy(),
        jaccard.groupby(groups, sort=False).rank(method="average", pct=True).to_numpy(),
        coverage.to_numpy() - coverage.groupby(groups, sort=False).transform("mean").to_numpy(),
    ]))
    return pd.DataFrame({name: _float32(values) for name, values in result.items()}, index=base.index)
