"""Dataset preparation that needs light modelling: relist groups, pseudo look-alikes,
label-noise flags."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import text as T
from .data import year_compatible


# --------------------------------------------------------------------------- relists
def relist_groups(df: pd.DataFrame, X: np.ndarray, sim_thr: float = 0.93) -> np.ndarray:
    """Union-find groups of listings that are very likely the same physical car.

    Two listings are linked when their photo embeddings are near-identical
    (re-encoded / re-cropped copies), the model year matches, and the
    odometer agrees within 3% (or is missing). Used as CV groups so the
    same car never sits on both sides of a split.
    """
    n = len(df)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    S = X @ X.T
    yr = df["year"].values
    km = df["mileage_km"].values
    ii, jj = np.where(np.triu(S, 1) >= sim_thr)
    for i, j in zip(ii, jj):
        if yr[i] != yr[j]:
            continue
        if np.isfinite(km[i]) and np.isfinite(km[j]) and abs(km[i] - km[j]) > 0.03 * max(km[i], km[j]):
            continue
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(n)])


# --------------------------------------------------------------------------- pseudo look-alikes
def pseudo_lookalikes(df: pd.DataFrame, catalog: pd.DataFrame) -> pd.Series:
    """Boolean mask: unlabeled listings we are confident are NOT catalog SKUs.

    Conservative rules (high precision, low recall by design):
      a) text names a non-catalog trim of a model and names none of that model's catalog trims, or
      b) text names a model and the year is outside every catalog SKU of that model.
    """
    out = []
    for r in df.itertuples(index=False):
        norm = r.norm
        named = [m for m, p in T.MODEL_PATTERNS.items() if re.search(p, norm)]
        if r.model and r.model in T.MODEL_PATTERNS and r.model not in named:
            named.append(r.model)
        look = T.lookalike_hits(norm)
        flag = False
        for m in named:
            skus = catalog[catalog["model"] == m]
            trims_named = any(T.any_match(T.TRIM_PATTERNS.get((m, t), []), norm) for t in skus["trim"])
            if look.get(m.lower(), False) and not trims_named:
                flag = True
            if len(skus) and not any(year_compatible(r.year, a, b) for a, b in zip(skus["year_min"], skus["year_max"])):
                flag = True
        out.append(flag)
    return pd.Series(out, index=df.index)


# --------------------------------------------------------------------------- label noise
def flag_label_noise(train: pd.DataFrame, oof_dist: np.ndarray, labels: list[str],
                     thr: float = 0.9) -> pd.DataFrame:
    """Confident-learning style: OOF model puts >= thr on a different SKU than the label."""
    top = oof_dist.argmax(1)
    pred = np.array(labels)[top]
    conf = oof_dist[np.arange(len(top)), top]
    lab_idx = [labels.index(s) for s in train["sku"]]
    p_label = oof_dist[np.arange(len(top)), lab_idx]
    m = (pred != train["sku"].values) & (conf >= thr)
    return pd.DataFrame({
        "listing_id": train["listing_id"], "label": train["sku"], "pred": pred,
        "conf": conf, "p_label": p_label, "suspect": m,
    })
