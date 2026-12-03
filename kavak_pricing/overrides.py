"""Reviewer overrides: loading, activity window, conflict resolution, application, logging.

Policy (documented in README / report):

* Active iff  created_at <= as_of < expires_at.
* Blank expires_at -> default expiry by what is being overridden:
    - listing-level SKU   : created_at + 180 days  (a car's identity does not change;
                            bounded so stale corrections do not live forever)
    - listing-level price : created_at + 14 days   (asking prices go stale fast)
    - pattern (regex)     : created_at + 90 days   (aliases / catalog drift: re-check quarterly)
  When a listing-level row sets both SKU and price, each field gets its own expiry.
* Conflicts are resolved per field (sku, price) independently:
    listing-level beats pattern; within the same level the most recent created_at
    wins; ties broken by override_id (last wins) so the result is deterministic.
* Applying a SKU override sets match_confidence = 1 and auto_accept = 1 (a human decided).
  If the SKU changes to a catalog SKU without a price override, the listing is re-priced
  by the model for the new SKU. NO_MATCH clears the price columns.
* A price override sets pred_price_aed and collapses the interval to that price.
* Structural problems (missing columns, unparseable dates) abort the run with a clear message.
  Row-level problems (bad regex, unknown SKU, no target) skip that row and are logged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import NO_MATCH, DataError

OVERRIDE_COLS = ["override_id", "listing_id", "title_pattern", "sku", "price_aed",
                 "created_at", "expires_at", "reviewer", "reason"]
DEFAULT_TTL_DAYS = {"listing_sku": 180, "listing_price": 14, "pattern": 90}
SECOND_REVIEW_CONF = 0.95  # model this confident AND overruled -> send to a second reviewer


@dataclass
class OverrideResult:
    predictions: pd.DataFrame
    log: pd.DataFrame


def load_overrides(path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        raise DataError(f"Overrides file not found: {path}")
    except Exception as exc:
        raise DataError(f"Could not parse overrides file {path}: {exc}") from exc
    missing = [c for c in OVERRIDE_COLS if c not in df.columns]
    if missing:
        raise DataError(f"Overrides file is missing columns: {missing}")
    for c in OVERRIDE_COLS:
        df[c] = df[c].astype(str).str.strip()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    if df["created_at"].isna().any():
        bad = df.loc[df["created_at"].isna(), "override_id"].tolist()
        raise DataError(f"Overrides with missing/unparseable created_at: {bad}")
    exp = pd.to_datetime(df["expires_at"].replace("", None), errors="coerce")
    bad_exp = exp.isna() & (df["expires_at"] != "")
    if bad_exp.any():
        raise DataError(f"Overrides with unparseable expires_at: {df.loc[bad_exp, 'override_id'].tolist()}")
    df["expires_at"] = exp
    df["price_num"] = pd.to_numeric(df["price_aed"].str.replace(",", ""), errors="coerce")
    return df


def _expiry(row, field: str) -> pd.Timestamp:
    if pd.notna(row.expires_at):
        return row.expires_at
    key = "pattern" if not row.listing_id else f"listing_{field}"
    return row.created_at + pd.Timedelta(days=DEFAULT_TTL_DAYS[key])


def resolve(overrides: pd.DataFrame, listings: pd.DataFrame, catalog_skus: set, as_of: pd.Timestamp
            ) -> tuple[dict, list]:
    """Return ({listing_id: {"sku": (value, override_id), "price": (value, override_id)}}, log rows)."""
    log = []
    candidates: dict[str, dict[str, list]] = {}
    ids = set(listings["listing_id"])
    for r in overrides.itertuples(index=False):
        base = {"override_id": r.override_id, "reviewer": r.reviewer, "reason": r.reason}
        fields = {}
        if r.sku:
            if r.sku != NO_MATCH and r.sku not in catalog_skus:
                log.append({**base, "listing_id": "", "field": "sku", "status": "invalid",
                            "detail": f"unknown sku {r.sku}"})
            else:
                fields["sku"] = r.sku
        if r.price_aed:
            if not np.isfinite(r.price_num) or r.price_num <= 0:
                log.append({**base, "listing_id": "", "field": "price", "status": "invalid",
                            "detail": f"bad price {r.price_aed!r}"})
            else:
                fields["price"] = float(r.price_num)
        if not fields:
            continue
        if r.listing_id:
            targets, level = ([r.listing_id] if r.listing_id in ids else []), 1
        elif r.title_pattern:
            try:
                rx = re.compile(r.title_pattern)
            except re.error as exc:
                log.append({**base, "listing_id": "", "field": "", "status": "invalid",
                            "detail": f"bad regex: {exc}"})
                continue
            targets = listings.loc[listings["title"].map(lambda t: bool(rx.search(t))), "listing_id"].tolist()
            level = 0
        else:
            log.append({**base, "listing_id": "", "field": "", "status": "invalid",
                        "detail": "neither listing_id nor title_pattern"})
            continue
        for f, v in fields.items():
            exp = _expiry(r, f)
            active = r.created_at <= as_of < exp
            for lid in targets:
                if not active:
                    log.append({**base, "listing_id": lid, "field": f, "status": "inactive",
                                "detail": f"window [{r.created_at.date()}, {exp.date()}) vs as-of {as_of.date()}"})
                    continue
                candidates.setdefault(lid, {}).setdefault(f, []).append(
                    (level, r.created_at, r.override_id, v, base))
    resolved = {}
    for lid, by_field in candidates.items():
        for f, cands in by_field.items():
            cands.sort(key=lambda c: (c[0], c[1], c[2]))
            win = cands[-1]
            resolved.setdefault(lid, {})[f] = (win[3], win[2])
            for c in cands[:-1]:
                log.append({**c[4], "listing_id": lid, "field": f, "status": "superseded",
                            "detail": f"lost to {win[2]} ({'listing' if win[0] else 'pattern'}-level)"})
            log.append({**win[4], "listing_id": lid, "field": f, "status": "applied",
                        "detail": f"{'listing' if win[0] else 'pattern'}-level, value={win[3]}"})
    return resolved, log


def apply_overrides(pred: pd.DataFrame, listings: pd.DataFrame, overrides: pd.DataFrame,
                    catalog_skus: set, as_of: pd.Timestamp, reprice) -> OverrideResult:
    """pred: submission-format frame indexed like listings. reprice(listing_ids, skus) -> price frame."""
    pred = pred.copy()
    model_view = pred.set_index("listing_id")[["pred_sku", "match_confidence"]].copy()
    resolved, log = resolve(overrides, listings, catalog_skus, as_of)
    pos = {lid: i for i, lid in enumerate(pred["listing_id"])}
    to_reprice = []
    for lid, fields in resolved.items():
        i = pos[lid]
        if "sku" in fields:
            new = fields["sku"][0]
            changed = new != pred.at[i, "pred_sku"]
            pred.at[i, "pred_sku"] = new
            pred.at[i, "match_confidence"] = 1.0
            pred.at[i, "auto_accept"] = 1
            if new == NO_MATCH:
                pred.loc[i, ["pred_price_aed", "pred_price_p10", "pred_price_p90"]] = np.nan
            elif changed and "price" not in fields:
                to_reprice.append(i)
        if "price" in fields and pred.at[i, "pred_sku"] != NO_MATCH:
            v = fields["price"][0]
            pred.loc[i, ["pred_price_aed", "pred_price_p10", "pred_price_p90"]] = v
    if to_reprice:
        pr = reprice(pred.loc[to_reprice, "listing_id"].tolist(), pred.loc[to_reprice, "pred_sku"].tolist())
        pred.loc[to_reprice, ["pred_price_aed", "pred_price_p10", "pred_price_p90"]] = pr.values
    cols = ["override_id", "listing_id", "field", "status", "detail", "reviewer", "reason"]
    log = pd.DataFrame(log, columns=cols)
    # Override vs model: record what the model said, and flag confident disagreements for a
    # second reviewer (one of the two is wrong and both errors are costly).
    is_sku = (log["status"] == "applied") & (log["field"] == "sku")
    log["model_sku"] = log["listing_id"].map(model_view["pred_sku"]).where(is_sku, "")
    log["model_conf"] = log["listing_id"].map(model_view["match_confidence"]).where(is_sku)
    new_sku = log["listing_id"].map(lambda l: resolved.get(l, {}).get("sku", (None,))[0])
    log["model_disagrees"] = is_sku & (log["model_sku"] != new_sku)
    log["second_review"] = log["model_disagrees"] & (log["model_conf"] >= SECOND_REVIEW_CONF)
    return OverrideResult(pred, log)
