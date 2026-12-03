"""Listing -> catalog SKU mapping (or NO_MATCH).

Stage 1 - base evidence per (listing, SKU), computed out-of-fold for training rows:
  * text_prob : TF-IDF char n-grams -> 10-class logistic regression
  * img_prob  : frozen CLIP listing embedding -> 10-class logistic regression
  * knn_txt / knn_img : max cosine similarity to any training listing of that SKU.
    These work with 1-2 examples, where a 10-class model cannot (Sportage).

Stage 2 - pairwise scorer. One row per (listing, candidate SKU) with SKU-agnostic
evidence: year compatible, engine consistent, model named, trim named, a *higher-* or
*lower-priced* sibling trim named (sellers over-claim, so these differ), a known
non-catalog trim named (look-alike), photo similar to the SKU's catalog car, plus the
stage-1 scores. One logistic regression shared by all SKUs estimates p(listing is SKU k).
Listings without any usable photo are scored by a text-only twin of that model.

Combination under "exactly one catalog SKU or none":
    P(k) ∝ p_k * prod_{j!=k}(1-p_j),   P(NO_MATCH) ∝ prod_j(1-p_j)

Calibration - isotonic on out-of-fold top-1 confidence, separately for
{SKU in a multi-trim family, SKU in a single-trim family, NO_MATCH}.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import text as T
from .data import NO_MATCH

TEXT_FEATURES = [
    "year_ok", "year_gap", "cyl_match", "cc_match", "make_field", "model_ev", "single_family",
    "trim_hit", "sib_higher_hit", "sib_lower_hit", "noncatalog_trim_hit",
    "feat_own_frac", "feat_distinct_diff", "text_prob", "knn_txt",
]
IMAGE_FEATURES = ["img_prob", "knn_img", "img_cat_sim_rel"]
PAIR_FEATURES = TEXT_FEATURES + IMAGE_FEATURES


# --------------------------------------------------------------------------- features
def add_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["norm"] = df["text"].map(T.normalize)
    return df


def _catalog_feature_sets(catalog: pd.DataFrame) -> tuple[dict, dict]:
    feats = {r.sku: [T.normalize(f) for f in r.key_features.split("|") if f.strip()]
             for r in catalog.itertuples()}
    distinct = {}
    for r in catalog.itertuples():
        sib = catalog[(catalog["model"] == r.model) & (catalog["sku"] != r.sku)]["sku"]
        sib_feats = {f for s in sib for f in feats[s]}
        distinct[r.sku] = [f for f in feats[r.sku] if not any(f in g or g in f for g in sib_feats)]
    return feats, distinct


def candidate_frame(df: pd.DataFrame, catalog: pd.DataFrame, img: dict, base: dict) -> pd.DataFrame:
    """Long frame: one row per (listing, catalog sku) with PAIR_FEATURES (+ has_img)."""
    feats, distinct = _catalog_feature_sets(catalog)
    skus = catalog["sku"].tolist()
    cat = catalog.set_index("sku")
    cat_trims = set(zip(catalog["model"], catalog["trim"]))
    siblings = {s: [o for o in skus if o != s and cat.at[o, "model"] == cat.at[s, "model"]] for s in skus}
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        norm = r.norm
        look = T.lookalike_hits(norm)
        models_named = {m for m, p in T.MODEL_PATTERNS.items() if re.search(p, norm)}
        if r.model in T.MODEL_PATTERNS:
            models_named.add(r.model)
        # every known trim of every model named in the text (static vocabulary, not the catalog)
        named_trims = {key for key, pats in T.TRIM_PATTERNS.items() if T.any_match(pats, norm)}
        lim = img["listing_imgs"].get(r.listing_id)
        has_img = lim is not None and len(lim) > 0
        cat_sims = {s: (float((lim @ img["catalog_emb"][s].T).max()) if has_img and len(img["catalog_emb"][s]) else 0.0)
                    for s in skus}
        best_cat = max(cat_sims.values())
        for k, s in enumerate(skus):
            c = cat.loc[s]
            if pd.isna(r.year):
                year_ok, gap = 1, 0
            else:
                gap = max(c.year_min - r.year, r.year - c.year_max, 0)
                year_ok = int(gap == 0)
            cyl = 0 if pd.isna(r.cylinders) else (1 if r.cylinders == c.cylinders else -1)
            if pd.isna(r.engine_cc):
                cc = 0
            else:
                d = abs(r.engine_cc - 1000 * c.engine_capacity_l)
                cc = 1 if d <= 120 else (0 if d <= 300 else -1)
            make_f = 0 if not r.make else (1 if r.make.lower() == c.make.lower() else -1)
            model_ev = 1 if c.model in models_named else (-1 if models_named else 0)
            own_key = (c.model, c.trim)
            other_trims = [t for t in named_trims if t[0] == c.model and t != own_key]
            sib_hi = sib_lo = 0
            noncat = int(look.get(c.model.lower(), False))
            for t in other_trims:
                if t in cat_trims:
                    sib_msrp = catalog[(catalog["model"] == t[0]) & (catalog["trim"] == t[1])]["msrp_new_aed"].iloc[0]
                    if sib_msrp > c.msrp_new_aed:
                        sib_hi = 1
                    else:
                        sib_lo = 1
                else:
                    noncat = 1  # a real trim of this model that the catalog does not carry
            dist_own = sum(f in norm for f in distinct[s])
            dist_sib = max([sum(f in norm for f in distinct[o]) for o in siblings[s]], default=0)
            rows.append({
                "row": i, "listing_id": r.listing_id, "sku": s, "has_img": int(has_img),
                "year_ok": year_ok, "year_gap": min(gap, 5), "cyl_match": cyl, "cc_match": cc,
                "make_field": make_f, "model_ev": model_ev, "single_family": int(not siblings[s]),
                "trim_hit": int(T.any_match(T.TRIM_PATTERNS.get(own_key, []), norm)),
                "sib_higher_hit": sib_hi, "sib_lower_hit": sib_lo, "noncatalog_trim_hit": noncat,
                "feat_own_frac": sum(f in norm for f in feats[s]) / max(len(feats[s]), 1),
                "feat_distinct_diff": dist_own - dist_sib,
                "text_prob": base["text_prob"][i, k], "knn_txt": base["knn_txt"][i, k],
                "img_prob": base["img_prob"][i, k], "knn_img": base["knn_img"][i, k],
                "img_cat_sim_rel": cat_sims[s] - best_cat,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- stage 1
class BaseModels:
    """Text + image 10-class models and nearest-neighbour similarity to training listings."""

    def __init__(self, skus: list[str]):
        self.skus = skus

    def fit(self, norm: pd.Series, X: np.ndarray, has_img: np.ndarray, y: np.ndarray) -> "BaseModels":
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        Tm = self.tfidf.fit_transform(norm)
        self.text_lr = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(Tm, y)
        self.img_lr = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(X[has_img], y[has_img])
        self.T_ref, self.X_ref, self.y_ref, self.has_ref = Tm, X, y, has_img
        return self

    def _full(self, model, Xq) -> np.ndarray:
        p = model.predict_proba(Xq)
        out = np.zeros((p.shape[0], len(self.skus)))
        for j, c in enumerate(model.classes_):
            out[:, self.skus.index(c)] = p[:, j]
        return out

    def _knn(self, S: np.ndarray, valid_ref: np.ndarray) -> np.ndarray:
        out = np.zeros((S.shape[0], len(self.skus)))
        for k, s in enumerate(self.skus):
            m = (self.y_ref == s) & valid_ref
            if m.any():
                out[:, k] = S[:, m].max(axis=1)
        return out

    def transform(self, norm: pd.Series, X: np.ndarray, has_img: np.ndarray) -> dict:
        Tq = self.tfidf.transform(norm)
        img_prob = self._full(self.img_lr, X)
        img_prob[~has_img] = 0.0
        knn_img = self._knn(X @ self.X_ref.T, self.has_ref)
        knn_img[~has_img] = 0.0
        return {"text_prob": self._full(self.text_lr, Tq),
                "knn_txt": self._knn((Tq @ self.T_ref.T).toarray(), np.ones(len(self.y_ref), bool)),
                "img_prob": img_prob, "knn_img": knn_img}


def has_image(df: pd.DataFrame, img: dict) -> np.ndarray:
    return np.array([lid in img["listing_emb"] for lid in df["listing_id"]])


def base_oof(df: pd.DataFrame, X: np.ndarray, img: dict, skus: list[str], groups: np.ndarray,
             n_splits: int = 5) -> dict:
    hi = has_image(df, img)
    y = df["sku"].values
    out = {k: np.zeros((len(df), len(skus))) for k in ("text_prob", "knn_txt", "img_prob", "knn_img")}
    for tr, va in GroupKFold(n_splits=n_splits).split(df, y, groups):
        bm = BaseModels(skus).fit(df["norm"].iloc[tr], X[tr], hi[tr], y[tr])
        b = bm.transform(df["norm"].iloc[va], X[va], hi[va])
        for k in out:
            out[k][va] = b[k]
    return out


# --------------------------------------------------------------------------- combination
def combine(p: np.ndarray) -> np.ndarray:
    """(n, K) independent per-SKU probabilities -> (n, K+1) distribution; last col = NO_MATCH."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    log1m = np.log1p(-p)
    tot = log1m.sum(axis=1, keepdims=True)
    L = np.concatenate([np.log(p) + tot - log1m, tot], axis=1)
    L -= L.max(axis=1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(axis=1, keepdims=True)


def _pair_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


@dataclass
class MappingModel:
    skus: list[str]
    C_pair: float = 0.5
    base: BaseModels | None = None
    pair_full: object = None
    pair_text: object = None
    calibrator: object = None
    coef_: dict = field(default_factory=dict)

    def fit(self, lab: pd.DataFrame, X_lab: np.ndarray, groups: np.ndarray,
            neg: pd.DataFrame, X_neg: np.ndarray, catalog: pd.DataFrame, img: dict,
            sample_weight: np.ndarray | None = None) -> "MappingModel":
        """lab: labelled rows (sku in catalog). neg: rows believed to be NO_MATCH look-alikes."""
        b_lab = base_oof(lab, X_lab, img, self.skus, groups)
        self.base = BaseModels(self.skus).fit(lab["norm"], X_lab, has_image(lab, img), lab["sku"].values)
        if len(neg):
            b_neg = self.base.transform(neg["norm"], X_neg, has_image(neg, img))
            b = {k: np.vstack([b_lab[k], b_neg[k]]) for k in b_lab}
        else:
            b = b_lab
        both = pd.concat([lab.assign(_y=lab["sku"]), neg.assign(_y=NO_MATCH)], ignore_index=True)
        cf = candidate_frame(both, catalog, img, b)
        y = (cf["sku"].values == both["_y"].values[cf["row"].values]).astype(int)
        w = np.ones(len(cf))
        if sample_weight is not None:
            w = np.concatenate([sample_weight, np.ones(len(neg))])[cf["row"].values]
        self.pair_text = _pair_lr(self.C_pair).fit(cf[TEXT_FEATURES], y, logisticregression__sample_weight=w)
        m = cf["has_img"].values == 1
        self.pair_full = _pair_lr(self.C_pair).fit(cf.loc[m, PAIR_FEATURES], y[m],
                                                   logisticregression__sample_weight=w[m])
        self.coef_ = dict(zip(PAIR_FEATURES, self.pair_full[-1].coef_[0].round(3)))
        return self

    def distribution(self, df: pd.DataFrame, X: np.ndarray, catalog: pd.DataFrame, img: dict,
                     return_frame: bool = False):
        b = self.base.transform(df["norm"], X, has_image(df, img))
        cf = candidate_frame(df, catalog, img, b)
        p = self.pair_text.predict_proba(cf[TEXT_FEATURES])[:, 1]
        m = cf["has_img"].values == 1
        if m.any():
            p[m] = self.pair_full.predict_proba(cf.loc[m, PAIR_FEATURES])[:, 1]
        P = np.zeros((len(df), len(self.skus)))
        P[cf["row"].values, [self.skus.index(s) for s in cf["sku"]]] = p
        return (combine(P), cf) if return_frame else combine(P)

    def predict_raw(self, df, X, catalog, img) -> pd.DataFrame:
        """Uncalibrated outputs: top label (may be NO_MATCH), best catalog SKU, their probabilities,
        guardrail flags for the best SKU and the explicit look-alike rule."""
        from .prep import pseudo_lookalikes

        dist, cf = self.distribution(df, X, catalog, img, return_frame=True)
        labels = self.skus + [NO_MATCH]
        top = dist.argmax(axis=1)
        best = dist[:, :-1].argmax(axis=1)
        order = np.argsort(-dist, axis=1)
        best_sku = [self.skus[b] for b in best]
        g = cf.set_index(["row", "sku"])
        flags = g.loc[list(zip(range(len(df)), best_sku)),
                      ["year_ok", "noncatalog_trim_hit", "sib_higher_hit", "sib_lower_hit", "trim_hit"]]
        conflict = ((flags["year_ok"] == 0) | (flags["noncatalog_trim_hit"] == 1) |
                    (((flags["sib_higher_hit"] == 1) | (flags["sib_lower_hit"] == 1)) & (flags["trim_hit"] == 0)))
        return pd.DataFrame({
            "listing_id": df["listing_id"].values,
            "top_label": [labels[t] for t in top],
            "top_raw": dist[np.arange(len(df)), top],
            "best_sku": best_sku,
            "best_sku_raw": dist[np.arange(len(df)), best],
            "p_nomatch": dist[:, -1],
            "guard_conflict": conflict.values,
            "explicit_lookalike": pseudo_lookalikes(df.reset_index(drop=True), catalog).values,
            "top3": [[(labels[j], round(float(dist[i, j]), 3)) for j in order[i, :3]] for i in range(len(df))],
        })


# --------------------------------------------------------------------------- decision layer
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Platt:
    """2-parameter logistic calibration on logit(raw score). Chosen over isotonic because with a
    few hundred rows isotonic learns a flat ~1.0 plateau at the top and is over-confident on new
    data - the costliest failure under a 10x wrong-accept penalty."""

    def fit(self, raw, correct):
        self.lr = LogisticRegression(C=1.0).fit(_logit(raw)[:, None], correct.astype(int))
        return self

    def predict(self, raw):
        return self.lr.predict_proba(_logit(raw)[:, None])[:, 1]


class ConstantRate:
    """Used when a segment has only one outcome in OOF data (e.g. every model-only NO_MATCH was
    in fact a catalog car): Laplace-smoothed observed rate instead of trusting the raw score."""

    def fit(self, raw, correct):
        self.rate = (float(np.sum(correct)) + 1) / (len(correct) + 2)
        return self

    def predict(self, raw):
        return np.full(len(raw), self.rate)


def _calibrator(raw, correct):
    correct = np.asarray(correct, bool)
    if len(correct) == 0:
        return None
    if correct.all() or not correct.any():
        return ConstantRate().fit(raw, correct)
    return Platt().fit(raw, correct)


def explicit_rule_precision(fires_on_catalog: int, n_catalog: int, prevalence: float,
                            recall: float = 0.5) -> float:
    """P(look-alike | explicit rule fires) by Bayes.
    FP rate measured on labelled in-catalog rows (Laplace-smoothed); recall is an assumption
    (conservative: the rule only catches listings whose text names the variant)."""
    fp = (fires_on_catalog + 1) / (n_catalog + 2)
    return recall * prevalence / (recall * prevalence + fp * (1 - prevalence))


class Decider:
    """Calibration + guardrails + NO_MATCH fallback + cost-based auto-accept, fitted on OOF rows.

    1. Explicit look-alike evidence (text names a non-catalog trim, or the year is outside every
       catalog SKU of the named model) -> NO_MATCH with confidence = measured rule precision.
    2. Otherwise, a model-predicted NO_MATCH is calibrated (Platt, OOF). If not confident enough
       to auto-drop (<= 2/3) the listing goes to review anyway, so we output the best catalog SKU
       instead: same mapping cost (1), but the row is priced and the reviewer gets a suggestion.
    3. SKU confidence is Platt-calibrated per model family (Patrol trims are far less separable
       than Pajero trims); small families use a pooled curve.
    4. auto_accept = break-even thresholds of the cost table, AND no guardrail conflict
       (year outside the SKU's range, a non-catalog trim named, or a different sibling trim named).
    """

    def __init__(self, catalog: pd.DataFrame, min_n: int = 20, explicit_conf: float = 0.95):
        fam_size = catalog.groupby("model")["sku"].transform("size")
        self.segment_of = {s: (m if n > 1 else "single")
                           for s, m, n in zip(catalog["sku"], catalog["model"], fam_size)}
        self.min_n = min_n
        self.thr = breakeven_thresholds()
        self.explicit_conf = explicit_conf
        self.none_cal = None
        self.sku_cal = {}

    def _segments(self, skus) -> np.ndarray:
        return np.array([self.segment_of.get(s, "single") for s in skus])

    def _stage1(self, raw: pd.DataFrame):
        explicit = raw["explicit_lookalike"].values.astype(bool)
        is_none = (raw["top_label"] == NO_MATCH).values & ~explicit
        none_conf = raw["top_raw"].values.astype(float).copy()
        if self.none_cal is not None:
            none_conf = self.none_cal.predict(none_conf)
        none_conf[explicit] = self.explicit_conf
        keep_none = explicit | (is_none & (none_conf > self.thr["no_match"]))
        pred = np.where(keep_none, NO_MATCH, raw["best_sku"].values)
        sku_raw = np.where(raw["top_label"].values == NO_MATCH, raw["best_sku_raw"].values, raw["top_raw"].values)
        return pred, keep_none, explicit, none_conf, sku_raw

    def fit(self, raw_oof: pd.DataFrame, truth: np.ndarray) -> "Decider":
        explicit = raw_oof["explicit_lookalike"].values.astype(bool)
        is_none = (raw_oof["top_label"] == NO_MATCH).values & ~explicit
        # model-only NO_MATCH: if no OOF evidence at all, be maximally sceptical (never auto-drop)
        self.none_cal = _calibrator(raw_oof["top_raw"].values[is_none], truth[is_none] == NO_MATCH) \
            or ConstantRate().fit([], [])
        pred, keep_none, _, _, sku_raw = self._stage1(raw_oof)
        m = ~keep_none
        correct = pred == truth
        seg = self._segments(pred)
        self.sku_cal["_pooled"] = _calibrator(sku_raw[m], correct[m])
        for s in np.unique(seg[m]):
            mm = m & (seg == s)
            if mm.sum() >= self.min_n and 0 < correct[mm].mean() < 1:
                self.sku_cal[s] = Platt().fit(sku_raw[mm], correct[mm])
        return self

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        pred, keep_none, explicit, none_conf, sku_raw = self._stage1(raw)
        seg = self._segments(pred)
        conf = sku_raw.astype(float).copy()
        for s in np.unique(seg):
            sel = (seg == s) & ~keep_none
            cal = self.sku_cal.get(s, self.sku_cal.get("_pooled"))
            if cal is not None and sel.any():
                conf[sel] = cal.predict(sku_raw[sel])
        conf[keep_none] = none_conf[keep_none]
        conf = np.clip(conf, 0.0, 1.0)
        out = raw[["listing_id", "top3", "p_nomatch"]].copy()
        out["pred_sku"] = pred
        out["match_confidence"] = conf
        accept = apply_thresholds(pred, conf, self.thr)
        guard = raw["guard_conflict"].values.astype(bool) & (pred != NO_MATCH)
        out["auto_accept"] = np.where(guard, 0, accept)
        out["guardrail_blocked"] = guard & (accept == 1)
        out["segment"] = np.where(keep_none, "none", seg)
        out["reason"] = np.select(
            [explicit, keep_none, (raw["top_label"].values == NO_MATCH) & ~keep_none, guard],
            ["explicit_lookalike", "model_nomatch", "nomatch_fallback_to_best_sku", "guardrail_conflict"],
            default="model")
        return out


# Cost table from the brief (units = one manual review).
COST_REVIEW = 1.0
COST_WRONG_SKU = 10.0
COST_WRONG_NOMATCH = 3.0


def breakeven_thresholds() -> dict:
    """Accept iff expected cost of accepting < cost of review.
    SKU:      (1-p)*10 < 1  ->  p > 0.9
    NO_MATCH: (1-p)*3  < 1  ->  p > 2/3
    """
    return {"sku": 1 - COST_REVIEW / COST_WRONG_SKU, "no_match": 1 - COST_REVIEW / COST_WRONG_NOMATCH}


def decision_cost(pred: np.ndarray, truth: np.ndarray, accept: np.ndarray) -> np.ndarray:
    """Per-listing realised cost under the brief's table."""
    cost = np.where(accept == 0, COST_REVIEW, 0.0)
    wrong = (pred != truth) & (accept == 1)
    cost = np.where(wrong & (pred != NO_MATCH), COST_WRONG_SKU, cost)
    cost = np.where(wrong & (pred == NO_MATCH), COST_WRONG_NOMATCH, cost)
    return cost


def apply_thresholds(pred: np.ndarray, conf: np.ndarray, thr: dict) -> np.ndarray:
    is_none = pred == NO_MATCH
    return np.where(is_none, conf > thr["no_match"], conf > thr["sku"]).astype(int)
