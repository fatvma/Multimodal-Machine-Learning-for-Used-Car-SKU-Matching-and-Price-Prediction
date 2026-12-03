"""End-to-end orchestration shared by validation and the final predict run."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .data import NO_MATCH, Dataset
from .image_features import embed_dataset, listing_matrix
from .mapping import (Decider, MappingModel, add_text_columns, apply_thresholds, breakeven_thresholds,
                      explicit_rule_precision)
from .prep import pseudo_lookalikes, relist_groups
from .pricing import PriceModel, fix_price_scale, volume_group


@dataclass
class Prepared:
    ds: Dataset
    train: pd.DataFrame
    unlabeled: pd.DataFrame
    test: pd.DataFrame
    img: dict
    X_train: np.ndarray
    X_unl: np.ndarray
    X_test: np.ndarray
    groups: np.ndarray
    neg_mask: pd.Series
    skus: list
    groups_unl: np.ndarray


def prepare(ds: Dataset, cache_dir: str | Path) -> Prepared:
    train = add_text_columns(ds.train)
    unl = add_text_columns(ds.unlabeled)
    test = add_text_columns(ds.test)
    img = embed_dataset(ds, Path(cache_dir) / "clip_embeddings.npz")
    X_tr, X_un, X_te = (listing_matrix(d["listing_id"], img) for d in (train, unl, test))
    both = pd.concat([train, unl], ignore_index=True)
    g = relist_groups(both, np.vstack([X_tr, X_un]))
    groups, groups_unl = g[:len(train)], g[len(train):]
    neg = pseudo_lookalikes(unl, ds.catalog) if len(unl) else pd.Series(dtype=bool)
    return Prepared(ds, train, unl, test, img, X_tr, X_un, X_te, groups, neg, ds.catalog["sku"].tolist(),
                    groups_unl)


def _neg(p: Prepared, date_max=None):
    m = p.neg_mask.values.copy() if len(p.neg_mask) else np.zeros(0, bool)
    if date_max is not None and len(m):
        m &= (p.unlabeled["listing_date"] < date_max).values
    return p.unlabeled[m], p.X_unl[m]


# --------------------------------------------------------------------------- mapping
def fit_mapping(p: Prepared, idx: np.ndarray, neg_df, neg_X, weight=None, C_pair=0.5) -> MappingModel:
    lab = p.train.iloc[idx]
    w = None if weight is None else weight[idx]
    return MappingModel(skus=p.skus, C_pair=C_pair).fit(
        lab, p.X_train[idx], p.groups[idx], neg_df, neg_X, p.ds.catalog, p.img, sample_weight=w)


def mapping_oof(p: Prepared, idx: np.ndarray, n_splits: int = 5, weight=None, date_max=None,
                C_pair=0.5) -> pd.DataFrame:
    """Grouped K-fold OOF *raw* predictions of the whole mapping stack on train rows idx, plus OOF on
    the pseudo look-alikes (each fold holds out a share of them too)."""
    neg_df, neg_X = _neg(p, date_max)
    neg_folds = np.arange(len(neg_df)) % n_splits
    out = []
    gkf = GroupKFold(n_splits=n_splits)
    for k, (tr, va) in enumerate(gkf.split(idx, groups=p.groups[idx])):
        nm = neg_folds != k
        m = fit_mapping(p, idx[tr], neg_df[nm], neg_X[nm], weight, C_pair)
        pr = m.predict_raw(p.train.iloc[idx[va]], p.X_train[idx[va]], p.ds.catalog, p.img)
        pr["truth"] = p.train["sku"].values[idx[va]]
        pr["fold"] = k
        out.append(pr)
        if (~nm).any():
            pn = m.predict_raw(neg_df[~nm], neg_X[~nm], p.ds.catalog, p.img)
            pn["truth"] = NO_MATCH
            pn["fold"] = k
            out.append(pn)
    return pd.concat(out, ignore_index=True)


def label_suspects(p: Prepared, raw_oof: pd.DataFrame, conf_thr: float = 0.9) -> pd.DataFrame:
    """Confident-learning flags on labelled rows.

    suspect if the label's model years exclude the listing year, or the out-of-fold model puts
    >= conf_thr on a *different catalog SKU* than the label.
    """
    cat = p.ds.catalog.set_index("sku")
    r = raw_oof[raw_oof["truth"] != NO_MATCH].merge(p.train[["listing_id", "year"]], on="listing_id")
    yr_bad = [not (cat.at[s, "year_min"] <= y <= cat.at[s, "year_max"]) if pd.notna(y) else False
              for s, y in zip(r["truth"], r["year"])]
    conf_bad = (r["top_label"] != r["truth"]) & (r["top_label"] != NO_MATCH) & (r["top_raw"] >= conf_thr)
    r["year_incompatible"] = yr_bad
    r["confident_disagreement"] = conf_bad.values
    r["suspect"] = r["year_incompatible"] | r["confident_disagreement"]
    return r[["listing_id", "truth", "top_label", "top_raw", "year", "year_incompatible",
              "confident_disagreement", "suspect"]]


def explicit_confidence(p: Prepared, idx: np.ndarray, date_max=None) -> float:
    """Confidence for the explicit look-alike rule: FP rate measured on labelled (in-catalog)
    rows; prevalence lower-bounded by the rule's firing rate on the unlabeled pool."""
    fires = int(pseudo_lookalikes(p.train.iloc[idx], p.ds.catalog).sum())
    unl = p.unlabeled if date_max is None else p.unlabeled[p.unlabeled["listing_date"] < date_max]
    prev = float(np.clip(pseudo_lookalikes(unl, p.ds.catalog).mean() if len(unl) else 0.05, 0.05, 0.3))
    return explicit_rule_precision(fires, len(idx), prev)


def fit_mapping_stack(p: Prepared, idx: np.ndarray, date_max=None, C_pair=0.5):
    """Full recipe used for both validation and production:
    OOF -> flag suspect labels -> drop them -> OOF on clean rows -> fit Decider -> final fit."""
    raw1 = mapping_oof(p, idx, date_max=date_max, C_pair=C_pair)
    sus = label_suspects(p, raw1)
    bad = set(sus.loc[sus["suspect"], "listing_id"])
    clean_idx = np.array([i for i in idx if p.train["listing_id"].iat[i] not in bad])
    raw2 = mapping_oof(p, clean_idx, date_max=date_max, C_pair=C_pair)
    decider = Decider(p.ds.catalog, explicit_conf=explicit_confidence(p, idx, date_max)).fit(raw2, raw2["truth"].values)
    neg_df, neg_X = _neg(p, date_max)
    model = fit_mapping(p, clean_idx, neg_df, neg_X, C_pair=C_pair)
    return model, decider, sus, raw2, clean_idx


def predict_mapping(model: MappingModel, decider: Decider, p: Prepared, df: pd.DataFrame, X: np.ndarray):
    return decider.transform(model.predict_raw(df, X, p.ds.catalog, p.img))


# --------------------------------------------------------------------------- pricing
def clean_prices(df: pd.DataFrame, sku: pd.Series, ref: dict) -> tuple[pd.Series, pd.Series]:
    res = [fix_price_scale(pr, ref.get(s, np.nan)) for pr, s in zip(df["price_aed"], sku)]
    return (pd.Series([r[0] for r in res], index=df.index), pd.Series([r[1] for r in res], index=df.index))


def sku_reference_prices(train: pd.DataFrame) -> dict:
    """Per-SKU median price, a robust reference for spotting decimal-shift typos."""
    return train.groupby("sku")["price_aed"].median().to_dict()


def price_oof_resid(pm_params: dict, catalog, df, sku, price, groups, n_splits=5) -> np.ndarray:
    resid = np.zeros(len(df))
    for tr, va in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        m = PriceModel(catalog=catalog, **pm_params).fit(df.iloc[tr], sku.iloc[tr], price.iloc[tr])
        resid[va] = np.log(price.iloc[va].values) - m.predict_log(df.iloc[va], sku.iloc[va])
    return resid


def volume_groups(train: pd.DataFrame, skus: list) -> dict:
    vc = train["sku"].value_counts()
    return {s: volume_group(int(vc.get(s, 0))) for s in skus}


def decide(pred: pd.DataFrame, thr: dict | None = None) -> pd.Series:
    thr = thr or breakeven_thresholds()
    return pd.Series(apply_thresholds(pred["pred_sku"].values, pred["match_confidence"].values, thr),
                     index=pred.index)
