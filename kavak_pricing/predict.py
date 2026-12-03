"""Production run: train on the labelled data and predict the test listings."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import NO_MATCH, SUBMISSION_COLS, DataError, load_dataset
from .overrides import apply_overrides, load_overrides
from .pipeline import (Prepared, clean_prices, fit_mapping_stack, predict_mapping, prepare,
                       price_oof_resid, sku_reference_prices)
from .pricing import PriceModel

PRICE_COLS = ["pred_price_aed", "pred_price_p10", "pred_price_p90"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


@dataclass
class FittedPipeline:
    prep: Prepared
    mapping_model: object
    decider: object
    price_model: PriceModel
    suspects: pd.DataFrame
    n_price_rows: int
    n_pseudo_rows: int


def fit_all(p: Prepared) -> FittedPipeline:
    all_idx = np.arange(len(p.train))
    model, decider, sus, _, clean_idx = fit_mapping_stack(p, all_idx, C_pair=config.MAPPING_C_PAIR)

    # ---- pricing data: clean labelled rows + confidently mapped unlabeled rows
    clean_train = p.train.iloc[clean_idx]
    ref = sku_reference_prices(clean_train)
    tr_price, _ = clean_prices(clean_train, clean_train["sku"], ref)
    parts = [(clean_train, clean_train["sku"], tr_price, p.groups[clean_idx])]
    n_pseudo = 0
    if len(p.unlabeled):
        up = predict_mapping(model, decider, p, p.unlabeled, p.X_unl).reset_index(drop=True)
        m = ((up["pred_sku"] != NO_MATCH) & (up["match_confidence"] >= config.PSEUDO_LABEL_MIN_CONF)).to_numpy()
        uu = p.unlabeled[m]
        us = pd.Series(up.loc[m, "pred_sku"].values, index=uu.index)
        u_price, _ = clean_prices(uu, us, ref)
        parts.append((uu, us, u_price, p.groups_unl[m]))
        n_pseudo = int(u_price.notna().sum())
    df = pd.concat([x[0] for x in parts], ignore_index=True)
    sku = pd.concat([x[1] for x in parts], ignore_index=True)
    price = pd.concat([x[2] for x in parts], ignore_index=True)
    groups = np.concatenate([x[3] for x in parts])
    keep = price.notna().to_numpy()
    df, sku, price, groups = df[keep].reset_index(drop=True), sku[keep].reset_index(drop=True), \
        price[keep].reset_index(drop=True), groups[keep]

    pm = PriceModel(catalog=p.ds.catalog, interval_k=config.INTERVAL_K, **config.PRICE_PARAMS).fit(df, sku, price)
    pm.set_interval(price_oof_resid(config.PRICE_PARAMS, p.ds.catalog, df, sku, price, groups),
                    coverage=config.INTERVAL_NOMINAL)
    return FittedPipeline(p, model, decider, pm, sus, len(df), n_pseudo)


def price_rows(fp: FittedPipeline, listings: pd.DataFrame, skus) -> pd.DataFrame:
    skus = pd.Series(list(skus), index=listings.index)
    out = pd.DataFrame(np.nan, index=listings.index, columns=PRICE_COLS)
    m = (skus != NO_MATCH).to_numpy()
    if m.any():
        pr = fp.price_model.predict(listings[m], skus[m])
        out.loc[m, PRICE_COLS] = pr[PRICE_COLS].values
    return out


def predict_test(fp: FittedPipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = fp.prep
    mp = predict_mapping(fp.mapping_model, fp.decider, p, p.test, p.X_test).reset_index(drop=True)
    test = p.test.reset_index(drop=True)
    prices = price_rows(fp, test, mp["pred_sku"])
    sub = pd.DataFrame({
        "listing_id": test["listing_id"].values,
        "pred_sku": mp["pred_sku"].values,
        "match_confidence": mp["match_confidence"].round(4).values,
        "auto_accept": mp["auto_accept"].astype(int).values,
    })
    for c in PRICE_COLS:
        sub[c] = prices[c].round(0).values
    # rounding can never break p10 <= price <= p90 since all are rounded the same way, but be safe
    sub["pred_price_p10"] = np.minimum(sub["pred_price_p10"], sub["pred_price_aed"])
    sub["pred_price_p90"] = np.maximum(sub["pred_price_p90"], sub["pred_price_aed"])
    return sub, mp


def validate_submission(sub: pd.DataFrame, test_ids: list, catalog_skus: set):
    """Raise if the output would be scored as a schema error."""
    if list(sub.columns) != SUBMISSION_COLS:
        raise AssertionError(f"columns {list(sub.columns)} != {SUBMISSION_COLS}")
    if sub["listing_id"].tolist() != list(test_ids):
        raise AssertionError("output rows do not match the test listings 1:1 in order")
    bad_sku = set(sub["pred_sku"]) - catalog_skus - {NO_MATCH}
    if bad_sku:
        raise AssertionError(f"unknown predicted skus: {bad_sku}")
    if not sub["match_confidence"].between(0, 1).all():
        raise AssertionError("match_confidence outside [0, 1]")
    if not sub["auto_accept"].isin([0, 1]).all():
        raise AssertionError("auto_accept not in {0, 1}")
    nm = sub["pred_sku"] == NO_MATCH
    if sub.loc[nm, PRICE_COLS].notna().any().any():
        raise AssertionError("NO_MATCH rows must have blank prices")
    pr = sub.loc[~nm, PRICE_COLS]
    if pr.isna().any().any() or (pr <= 0).any().any():
        raise AssertionError("catalog-SKU rows need positive numeric prices")
    if ((pr["pred_price_p10"] > pr["pred_price_aed"]) | (pr["pred_price_aed"] > pr["pred_price_p90"])).any():
        raise AssertionError("interval does not contain the point prediction")


def atomic_write_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_predict(data_dir: str, out: str, overrides: str | None = None, as_of: str | None = None,
                seed: int = 0, cache_dir: str = ".cache") -> dict:
    t0 = time.time()
    set_seed(seed)
    out = Path(out)
    ds = load_dataset(data_dir)
    ov = load_overrides(overrides) if overrides else None  # fail fast, before the slow part

    all_dates = pd.concat([ds.train["listing_date"], ds.unlabeled["listing_date"], ds.test["listing_date"]])
    as_of_ts = pd.Timestamp(as_of) if as_of else all_dates.max()
    if pd.isna(as_of_ts):
        raise DataError(f"Could not parse --as-of {as_of!r}")

    print(f"[predict] data={data_dir}  test rows={len(ds.test)}  as-of={as_of_ts.date()}  seed={seed}")
    p = prepare(ds, cache_dir)
    fp = fit_all(p)
    sub, mp = predict_test(fp)

    log = pd.DataFrame(columns=["override_id", "listing_id", "field", "status", "detail", "reviewer", "reason"])
    if ov is not None:
        test = p.test.reset_index(drop=True)

        def reprice(ids, skus):
            rows = test.set_index("listing_id").loc[ids].reset_index()
            return price_rows(fp, rows, skus).round(0)

        res = apply_overrides(sub, test, ov, set(ds.catalog["sku"]), as_of_ts, reprice)
        sub, log = res.predictions, res.log
        print(f"[predict] overrides: {int((log['status'] == 'applied').sum())} applied, "
              f"{int((log['status'] == 'inactive').sum())} inactive/expired, "
              f"{int((log['status'] == 'invalid').sum())} invalid")

    validate_submission(sub, ds.test["listing_id"].tolist(), set(ds.catalog["sku"]))

    # ---- side outputs (all written before the main file so a crash never leaves a partial result)
    side = out.with_suffix("")
    atomic_write_csv(log, Path(f"{side}_overrides_log.csv"))
    queue = sub.merge(mp[["listing_id", "top3", "p_nomatch", "reason"]], on="listing_id")
    queue = queue.merge(p.test[["listing_id", "title", "year", "mileage_km", "image_files"]], on="listing_id")
    atomic_write_csv(queue[queue["auto_accept"] == 0], Path(f"{side}_review_queue.csv"))
    meta = {
        "data_dir": str(data_dir), "as_of": str(as_of_ts.date()), "seed": seed,
        "n_test": len(sub), "n_auto_accept": int(sub["auto_accept"].sum()),
        "n_no_match": int((sub["pred_sku"] == NO_MATCH).sum()),
        "n_label_suspects_dropped": int(fp.suspects["suspect"].sum()),
        "n_price_training_rows": fp.n_price_rows, "n_pseudo_labelled_price_rows": fp.n_pseudo_rows,
        "explicit_lookalike_conf": fp.decider.explicit_conf,
        "interval_log_quantiles": fp.price_model.q_, "runtime_s": round(time.time() - t0, 1),
    }
    Path(f"{side}_run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    atomic_write_csv(sub, out)
    print(f"[predict] wrote {out} ({len(sub)} rows; {meta['n_auto_accept']} auto-accepted, "
          f"{meta['n_no_match']} NO_MATCH) in {meta['runtime_s']}s")
    return meta
