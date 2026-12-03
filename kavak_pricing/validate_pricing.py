"""Pricing validation.

P1  time split (fit Jan-Jul, score Aug-Sep with the TRUE SKU): hierarchical ridge vs
    no-pooling / full-pooling ablations, SKU-year median and LightGBM baselines.
P2  grouped OOF on all train: an error estimate for every SKU, incl. low-volume, with CIs.
P3  thin-data simulation: keep only k listings of a high-volume SKU, price the rest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import NO_MATCH
from .pipeline import Prepared, clean_prices, price_oof_resid, sku_reference_prices, volume_groups
from .pricing import PriceModel, ape
from .validate import SPLIT_DATE, bootstrap_ci

PRICE_GRID = [dict(alpha=a, s_family=f, s_sku=s, s_slope=sl)
              for a in (0.5, 1.0, 3.0) for f in (0.7, 1.5) for s in (0.3, 0.6, 1.2) for sl in (0.1, 0.25)]


def price_training_set(p: Prepared, idx: np.ndarray, unl_pred: pd.DataFrame | None, ref: dict,
                       conf_min: float = 0.9, date_max=None):
    """Clean labelled rows idx (+ confidently mapped unlabeled rows) into a pricing table.

    Returns df, sku, price, groups, cleaning actions (pre-filter), is_pseudo flag.
    """
    tr = p.train.iloc[idx]
    price, act = clean_prices(tr, tr["sku"], ref)
    parts = [(tr, tr["sku"], price, p.groups[idx], act, np.zeros(len(tr), bool))]
    if unl_pred is not None and len(unl_pred):
        u = p.unlabeled.reset_index(drop=True)
        up = unl_pred.reset_index(drop=True)
        m = ((up["pred_sku"] != NO_MATCH) & (up["match_confidence"] >= conf_min)).to_numpy().copy()
        if date_max is not None:
            m = m & (u["listing_date"] < date_max).to_numpy()
        uu = u[m]
        us = pd.Series(up.loc[m, "pred_sku"].values, index=uu.index)
        uprice, uact = clean_prices(uu, us, ref)
        parts.append((uu, us, uprice, p.groups_unl[m], uact, np.ones(len(uu), bool)))
    df = pd.concat([x[0] for x in parts], ignore_index=True)
    sku = pd.concat([x[1] for x in parts], ignore_index=True)
    price = pd.concat([x[2] for x in parts], ignore_index=True)
    groups = np.concatenate([x[3] for x in parts])
    act = pd.concat([x[4] for x in parts], ignore_index=True)
    is_unl = np.concatenate([x[5] for x in parts])
    keep = price.notna().values
    return (df[keep].reset_index(drop=True), sku[keep].reset_index(drop=True),
            price[keep].reset_index(drop=True), groups[keep], act, is_unl[keep])


def select_price_params(catalog, df, sku, price, groups) -> tuple[dict, pd.DataFrame]:
    """Pick hierarchy penalties by grouped-CV OOF MAPE inside the training window only."""
    rows = []
    for g in PRICE_GRID:
        r = price_oof_resid(g, catalog, df, sku, price, groups)
        a = np.abs(np.expm1(-r))  # pred = true * exp(-r)
        rows.append({**g, "mape": a.mean(), "mdape": np.median(a)})
    t = pd.DataFrame(rows).sort_values("mape")
    best = {k: float(t.iloc[0][k]) for k in ("alpha", "s_family", "s_sku", "s_slope")}
    return best, t


def _metrics(pred, true, lo, hi, groups_s) -> pd.DataFrame:
    a = ape(pred, true)
    d = pd.DataFrame({"group": groups_s, "ape": a, "inside": (true >= lo) & (true <= hi),
                      "width": (hi - lo) / true})
    out = d.groupby("group").agg(n=("ape", "size"), mape=("ape", "mean"), mdape=("ape", "median"),
                                 coverage=("inside", "mean"), width=("width", "mean"))
    out.loc["all"] = [len(d), d["ape"].mean(), d["ape"].median(), d["inside"].mean(), d["width"].mean()]
    return out


def run_pricing_validation(p: Prepared, out: Path, unl_pred_early: pd.DataFrame | None) -> tuple[dict, dict]:
    res = {}
    cat = p.ds.catalog
    vol = volume_groups(p.train, p.skus)
    name_of = dict(zip(cat["sku"], cat["model"] + " " + cat["trim"]))

    # ---------------------------------------------------------------- P1
    early = np.where(p.train["listing_date"] < SPLIT_DATE)[0]
    late = np.where(p.train["listing_date"] >= SPLIT_DATE)[0]
    ref = sku_reference_prices(p.train.iloc[early])
    df, sku, price, groups, act, is_unl = price_training_set(p, early, unl_pred_early, ref, date_max=SPLIT_DATE)
    res["clean_actions_early"] = act.value_counts().to_dict()
    res["n_pseudo_rows_early"] = int(is_unl.sum())
    best, grid = select_price_params(cat, df, sku, price, groups)
    grid.to_csv(out / "pricing_grid_early.csv", index=False)
    res["best_params"] = best

    ev = p.train.iloc[late]
    _, ev_act = clean_prices(ev, ev["sku"], ref)
    ok = (ev_act == "ok").values  # score only prices that are not obvious typos
    ev = ev[ok]
    ev_true = ev["price_aed"].values
    ev_sku = ev["sku"]
    gs = ev_sku.map(vol).values
    res["eval_rows_excluded_as_typos"] = int((~ok).sum())

    pm = PriceModel(catalog=cat, **best).fit(df, sku, price)
    pm.set_interval(price_oof_resid(best, cat, df, sku, price, groups))
    models = {
        "hier_ridge": pm,
        "no_pooling": PriceModel(catalog=cat, **{**best, "s_sku": 10.0, "s_slope": 3.0}).fit(df, sku, price),
        "full_pooling": PriceModel(catalog=cat, **{**best, "s_sku": 1e-4, "s_slope": 1e-4,
                                                   "s_family": 1e-4}).fit(df, sku, price),
    }
    # hier_ridge trained on labelled rows only: is pseudo-labelling helping?
    lab_only = ~is_unl
    models["hier_ridge_no_pseudo"] = PriceModel(catalog=cat, **best).fit(df[lab_only], sku[lab_only], price[lab_only])
    tables = []
    for name, mdl in models.items():
        mdl.q_ = pm.q_
        mdl.interval_k = pm.interval_k
        pr = mdl.predict(ev, ev_sku)
        t = _metrics(pr["pred_price_aed"].values, ev_true, pr["pred_price_p10"].values,
                     pr["pred_price_p90"].values, gs)
        t["model"] = name
        tables.append(t)
    tmp = df.assign(_sku=sku.values, _price=price.values)
    med_y = tmp.groupby(["_sku", "year"])["_price"].median()
    med = tmp.groupby("_sku")["_price"].median()
    base = np.array([med_y.get((s, y), med.get(s, np.nan)) for s, y in zip(ev_sku, ev["year"])])
    t = _metrics(base, ev_true, base * np.exp(pm.q_[0]), base * np.exp(pm.q_[1]), gs)
    t["model"] = "sku_year_median"
    tables.append(t)
    try:
        import lightgbm as lgb

        def lgb_X(d, s):
            X = pm._design(d, s)[[c for c in pm.cols_ if not c.startswith(("sku", "fam"))]].copy()
            X["log_msrp"] = np.log(s.map(cat.set_index("sku")["msrp_new_aed"]).astype(float).values)
            X["sku_code"] = pd.Categorical(s.values, categories=p.skus).codes
            return X

        gbm = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
        gbm.fit(lgb_X(df, sku), np.log(price.values), categorical_feature=["sku_code"])
        gp = np.exp(gbm.predict(lgb_X(ev, ev_sku)))
        t = _metrics(gp, ev_true, gp * np.exp(pm.q_[0]), gp * np.exp(pm.q_[1]), gs)
        t["model"] = "lightgbm"
        tables.append(t)
    except Exception as exc:  # pragma: no cover
        print("[validate] lightgbm baseline skipped:", exc)
    p1 = pd.concat(tables).reset_index()
    p1.to_csv(out / "pricing_P1_time_split.csv", index=False)
    res["P1_time_split"] = p1.round(4).to_dict(orient="records")

    pr = pm.predict(ev, ev_sku)
    per = pd.DataFrame({"sku": ev_sku.values, "ape": ape(pr["pred_price_aed"].values, ev_true),
                        "inside": (ev_true >= pr["pred_price_p10"].values) & (ev_true <= pr["pred_price_p90"].values)})
    per = per.groupby("sku").agg(n=("ape", "size"), mape=("ape", "mean"), coverage=("inside", "mean")).reset_index()
    per["name"] = per["sku"].map(name_of)
    per["group"] = per["sku"].map(vol)
    per.to_csv(out / "pricing_P1_by_sku.csv", index=False)

    # ---------------------------------------------------------------- P2
    ref_all = sku_reference_prices(p.train)
    dfa, skua, pra, ga, acta, _ = price_training_set(p, np.arange(len(p.train)), None, ref_all)
    ra = price_oof_resid(best, cat, dfa, skua, pra, ga)
    a = np.abs(np.expm1(-ra))
    infl = np.sqrt(1 + pm.interval_k / skua.map(skua.value_counts()).values)
    inside = (ra >= pm.q_[0] * infl) & (ra <= pm.q_[1] * infl)
    p2 = pd.DataFrame({"sku": skua, "ape": a, "inside": inside}).groupby("sku").agg(
        n=("ape", "size"), mape=("ape", "mean"), mdape=("ape", "median"), coverage=("inside", "mean")).reset_index()
    p2["name"] = p2["sku"].map(name_of)
    p2["group"] = p2["sku"].map(vol)
    p2["mape_ci95"] = [tuple(round(v, 3) for v in bootstrap_ci(a[(skua == s).values])) for s in p2["sku"]]
    p2.to_csv(out / "pricing_P2_oof_by_sku.csv", index=False)
    res["clean_actions_all"] = acta.value_counts().to_dict()
    g2 = pd.DataFrame({"g": skua.map(vol), "ape": a, "inside": inside}).groupby("g").agg(
        n=("ape", "size"), mape=("ape", "mean"), coverage=("inside", "mean"))
    res["P2_oof_by_group"] = g2.round(4).to_dict(orient="index")

    # ---------------------------------------------------------------- P3
    rng = np.random.default_rng(0)
    rows = []
    for s in [x for x in p.skus if vol[x] == "high"]:
        idx_s = np.where(skua == s)[0]
        for k in (2, 3, 6):
            for rep in range(5):
                keep_s = rng.choice(idx_s, size=k, replace=False)
                hold = np.setdiff1d(idx_s, keep_s)
                trn = np.concatenate([np.where(skua != s)[0], keep_s])
                mdl = PriceModel(catalog=cat, **best).fit(dfa.iloc[trn], skua.iloc[trn], pra.iloc[trn])
                ph = np.exp(mdl.predict_log(dfa.iloc[hold], skua.iloc[hold]))
                naive = np.median(pra.iloc[keep_s])
                rows.append({"sku": name_of[s], "k": k, "rep": rep,
                             "mape_hier": ape(ph, pra.iloc[hold].values).mean(),
                             "mape_naive_median": ape(np.full(len(hold), naive), pra.iloc[hold].values).mean()})
    p3 = pd.DataFrame(rows).groupby(["sku", "k"])[["mape_hier", "mape_naive_median"]].mean().reset_index()
    p3.to_csv(out / "pricing_P3_thin_simulation.csv", index=False)
    res["P3_thin_simulation"] = p3.groupby("k")[["mape_hier", "mape_naive_median"]].mean().round(4).to_dict()
    return res, best
