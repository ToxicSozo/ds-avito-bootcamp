"""Label-free comparisons of an item's pctr in searches from the same day.

This is a batch feature: all candidate impressions for the prediction day must
be available. It is not an online feature computed before the day has finished.
"""

import numpy as np
import pandas as pd


PEER_COLUMNS = ["item_day_peer_count"] + [
    f"item_day_{signal}_{stat}"
    for signal in ("logit", "centered")
    for stat in ("mean_delta", "max_delta", "std", "percentile")
]


def peer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve row order; use IDs, day and pctr, never target.

    Mean deltas and percentiles compare with other impressions. Max deltas use
    the same-day group maximum, including the current row. Singletons have zero
    peers and missing values for all statistics except the peer count.
    """
    if frame[["search_id", "item_id"]].duplicated().any():
        raise ValueError("Peer features require unique candidate pairs")
    if frame.groupby("search_id").day.nunique(dropna=False).gt(1).any():
        raise ValueError("A search must belong to exactly one day")
    score = pd.to_numeric(frame.pctr, errors="raise").astype(float)
    if not np.isfinite(score).all() or not score.between(0, 1).all():
        raise ValueError("pctr must be finite and in [0, 1]")
    clipped = score.clip(1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped))
    work = frame[["item_id", "day"]].copy()
    work["logit"] = logit
    work["centered"] = logit - logit.groupby(frame.search_id, sort=False).transform("mean")
    grouped = work.groupby(["item_id", "day"], sort=False, dropna=False)
    count = grouped.logit.transform("size")
    peers = (count - 1).where(count.gt(1))
    result = pd.DataFrame({"item_day_peer_count": count - 1}, index=frame.index)
    for signal in ("logit", "centered"):
        values = work[signal]
        group = grouped[signal]
        prefix = f"item_day_{signal}_"
        result[prefix + "mean_delta"] = values - (group.transform("sum") - values) / peers
        result[prefix + "max_delta"] = (values - group.transform("max")).where(count.gt(1))
        result[prefix + "std"] = group.transform("std")
        # Other impressions below this score; tied peers count half.
        result[prefix + "percentile"] = (group.rank(method="average") - 1) / peers
    return result[PEER_COLUMNS].astype("float32")
