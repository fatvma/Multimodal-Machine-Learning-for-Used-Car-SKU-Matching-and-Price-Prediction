"""Mapping validation. Produces the numbers in the report.

V1  grouped 5-fold OOF on all (label-cleaned) train, decider cross-fitted across folds
    -> per-SKU accuracy, coverage, cost; label-noise flags
V2  time split: the full production recipe fitted on Jan-Jul only (cleaning, calibration,
    thresholds), scored on Aug-Sep  -> the headline, honest estimate
V3  sibling hold-out: remove one SKU from catalog+train, score its listings (truth = NO_MATCH)
    -> how often an unseen look-alike is forced into its catalog sibling and auto-accepted
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import NO_MATCH
from .mapping import Decider, MappingModel, apply_thresholds, breakeven_thresholds, decision_cost
from .pipeline import Prepared, _neg, fit_mapping_stack, predict_mapping, volume_groups

SPLIT_DATE = pd.Timestamp("2026-08-01")


def bootstrap_ci(x, stat=np.mean, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    s = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def mapping_report(pred: pd.DataFrame, truth: np.ndarray, name_of: dict, vol: dict):
    pred = pred.copy()
    pred["truth"] = truth
    acc = pred["auto_accept"].values
    cost = decision_cost(pred["pred_sku"].values, truth, acc)
    correct = pred["pred_sku"].values == truth
    pred["cost"], pred["correct"] = cost, correct
    in_cat = truth != NO_MATCH
    summ = {
        "n": int(len(pred)), "n_in_catalog": int(in_cat.sum()), "n_lookalike": int((~in_cat).sum()),
        "top1_acc": float(correct.mean()),
        "coverage_auto": float(acc.mean()),
        "precision_auto": float(correct[acc == 1].mean()) if acc.any() else float("nan"),
        "cost_per_listing": float(cost.mean()),
        "cost_ci95": bootstrap_ci(cost),
        "wrong_sku_auto": int(((~correct) & (acc == 1) & (pred["pred_sku"] != NO_MATCH)).sum()),
        "wrong_nomatch_auto": int(((~correct) & (acc == 1) & (pred["pred_sku"] == NO_MATCH)).sum()),
        "in_catalog_priced_share": float((pred.loc[in_cat, "pred_sku"] != NO_MATCH).mean()) if in_cat.any() else float("nan"),
        "mean_conf": float(pred["match_confidence"].mean()),
    }
    by = pred.groupby("truth").agg(n=("correct", "size"), acc=("correct", "mean"),
                                   coverage=("auto_accept", "mean"), cost=("cost", "mean"),
                                   mean_conf=("match_confidence", "mean")).reset_index()
    by["name"] = by["truth"].map(lambda s: name_of.get(s, s))
    by["group"] = by["truth"].map(lambda s: "lookalike" if s == NO_MATCH else vol.get(s))
    grp = pred.assign(group=pred["truth"].map(lambda s: "lookalike" if s == NO_MATCH else vol.get(s))) \
        .groupby("group").agg(n=("correct", "size"), acc=("correct", "mean"),
                              coverage=("auto_accept", "mean"), cost=("cost", "mean"))
    summ["by_group"] = grp.round(3).to_dict(orient="index")
    return summ, by, pred


def reliability(pred: pd.DataFrame, bins=(0, .5, .7, .8, .9, .95, 1.01)) -> pd.DataFrame:
    b = pd.cut(pred["match_confidence"], bins, right=False)
    return pred.groupby(b, observed=True).agg(n=("correct", "size"), mean_conf=("match_confidence", "mean"),
                                              accuracy=("correct", "mean")).reset_index()


def run_mapping_validation(p: Prepared, out, C_pair: float = 0.5) -> dict:
    cat = p.ds.catalog
    name_of = dict(zip(cat["sku"], cat["model"] + " " + cat["trim"]))
    vol = volume_groups(p.train, p.skus)
    res = {"thresholds": breakeven_thresholds()}
    # The V3 hold-out removes a SKU from the catalog: the explicit rule must then be re-evaluated
    # against the reduced catalog, which predict_raw does (it receives sub_cat).

    # ---------------------------------------------------------------- V1
    all_idx = np.arange(len(p.train))
    model_all, decider_all, sus, raw2, clean_idx = fit_mapping_stack(p, all_idx, C_pair=C_pair)
    sus.assign(name_label=sus["truth"].map(name_of), name_pred=sus["top_label"].map(name_of)) \
        .loc[sus["suspect"]].to_csv(out / "label_suspects.csv", index=False)
    res["label_suspects"] = {"n": int(sus["suspect"].sum()),
                             "year_incompatible": int(sus["year_incompatible"].sum()),
                             "confident_disagreement": int(sus["confident_disagreement"].sum())}
    parts = []
    for k in sorted(raw2["fold"].unique()):
        tr, te = raw2[raw2["fold"] != k], raw2[raw2["fold"] == k]
        d = Decider(cat, explicit_conf=decider_all.explicit_conf).fit(tr, tr["truth"].values)
        parts.append(d.transform(te).assign(truth=te["truth"].values))
    oof = pd.concat(parts, ignore_index=True)
    s1, by1, oof_s = mapping_report(oof.drop(columns="truth"), oof["truth"].values, name_of, vol)
    res["V1_grouped_oof_clean"] = s1
    by1.to_csv(out / "mapping_V1_by_sku.csv", index=False)
    oof_s.to_csv(out / "mapping_V1_oof.csv", index=False)
    reliability(oof_s).to_csv(out / "mapping_V1_reliability.csv", index=False)

    # ---------------------------------------------------------------- V2
    early = np.where(p.train["listing_date"] < SPLIT_DATE)[0]
    late = np.where(p.train["listing_date"] >= SPLIT_DATE)[0]
    m_e, d_e, sus_e, _, _ = fit_mapping_stack(p, early, date_max=SPLIT_DATE, C_pair=C_pair)
    pv = predict_mapping(m_e, d_e, p, p.train.iloc[late], p.X_train[late])
    truth = p.train["sku"].values[late]
    nm = (p.neg_mask.values & (p.unlabeled["listing_date"] >= SPLIT_DATE).values) if len(p.neg_mask) else np.zeros(0, bool)
    if nm.any():
        pn = predict_mapping(m_e, d_e, p, p.unlabeled[nm], p.X_unl[nm])
        pv = pd.concat([pv, pn], ignore_index=True)
        truth = np.concatenate([truth, [NO_MATCH] * int(nm.sum())])
    s2, by2, pv_s = mapping_report(pv, truth, name_of, vol)
    res["V2_time_split"] = s2
    bad = set(sus.loc[sus["suspect"], "listing_id"])
    keep = ~pv["listing_id"].isin(bad).values
    s2c, _, _ = mapping_report(pv[keep], truth[keep], name_of, vol)
    res["V2_time_split_excl_suspect_labels"] = s2c
    by2.to_csv(out / "mapping_V2_by_sku.csv", index=False)
    pv_s.to_csv(out / "mapping_V2_pred.csv", index=False)
    reliability(pv_s).to_csv(out / "mapping_V2_reliability.csv", index=False)

    sweep = []
    for ts in np.round(np.arange(0.5, 1.0, 0.02), 2):
        for tn in (0.5, 2 / 3, 0.8, 0.9, 1.01):
            a = apply_thresholds(pv["pred_sku"].values, pv["match_confidence"].values, {"sku": ts, "no_match": tn})
            sweep.append({"thr_sku": ts, "thr_nomatch": round(tn, 3), "coverage": a.mean(),
                          "cost": decision_cost(pv["pred_sku"].values, truth, a).mean()})
    pd.DataFrame(sweep).to_csv(out / "mapping_V2_threshold_sweep.csv", index=False)

    # ---------------------------------------------------------------- V3
    rows = []
    neg_df, neg_X = _neg(p)
    for s in p.skus:
        if (cat["model"] == cat.set_index("sku").at[s, "model"]).sum() < 2:
            continue
        keep_idx = np.array([i for i in clean_idx if p.train["sku"].iat[i] != s])
        held = np.where(p.train["sku"] == s)[0]
        sub_cat = cat[cat["sku"] != s].reset_index(drop=True)
        mm = MappingModel(skus=sub_cat["sku"].tolist(), C_pair=C_pair).fit(
            p.train.iloc[keep_idx], p.X_train[keep_idx], p.groups[keep_idx], neg_df, neg_X, sub_cat, p.img)
        dd = Decider(sub_cat, explicit_conf=decider_all.explicit_conf)
        dd.none_cal, dd.sku_cal = decider_all.none_cal, decider_all.sku_cal
        ph = dd.transform(mm.predict_raw(p.train.iloc[held], p.X_train[held], sub_cat, p.img))
        c = decision_cost(ph["pred_sku"].values, np.array([NO_MATCH] * len(ph)), ph["auto_accept"].values)
        title_named = p.train.iloc[held]["norm"].map(
            lambda t: any(__import__("re").search(pt, t) for pt in
                          __import__("kavak_pricing.text", fromlist=["TRIM_PATTERNS"]).TRIM_PATTERNS.get(
                              (cat.set_index("sku").at[s, "model"], cat.set_index("sku").at[s, "trim"]), []))).values
        wrong_auto = (ph["pred_sku"] != NO_MATCH).values & (ph["auto_accept"].values == 1)
        rows.append({"held_out": name_of[s], "n": len(ph),
                     "pred_nomatch": float((ph["pred_sku"] == NO_MATCH).mean()),
                     "wrong_sku_auto": float(wrong_auto.mean()),
                     "wrong_sku_auto_trim_named": float(wrong_auto[title_named].mean()) if title_named.any() else np.nan,
                     "wrong_sku_auto_silent": float(wrong_auto[~title_named].mean()) if (~title_named).any() else np.nan,
                     "cost_per_listing": float(c.mean())})
    v3 = pd.DataFrame(rows)
    v3.to_csv(out / "mapping_V3_sibling_holdout.csv", index=False)
    w = v3["n"] / v3["n"].sum()
    res["V3_sibling_holdout"] = {"listings": int(v3["n"].sum()),
                                 "pred_nomatch_rate": float((v3["pred_nomatch"] * w).sum()),
                                 "wrong_sku_auto_rate": float((v3["wrong_sku_auto"] * w).sum()),
                                 "cost_per_listing": float((v3["cost_per_listing"] * w).sum())}
    res["pair_coef"] = {k: float(v) for k, v in model_all.coef_.items()}
    return res, {"model": model_all, "decider": decider_all, "clean_idx": clean_idx, "suspects": sus,
                 "early_model": m_e, "early_decider": d_e}
