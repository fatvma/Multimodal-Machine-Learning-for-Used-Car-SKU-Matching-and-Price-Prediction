"""Asking-price model that still works for SKUs with 2-6 listings.

Target: y = log(price) - log(msrp_new)   ("value retention").
Depreciation with age/mileage, the GCC-vs-import discount, accident and seller
effects are broadly shared across cars, so they are learned once from all
data. What is SKU-specific is a level (and a little bit of slope), and that is
shrunk toward the model family and the global curve.

Implementation: a hierarchical (mixed-effects) model fitted as ridge
regression with group-specific penalties - the MAP estimate of a Gaussian
random-effects model:

    y = X_global b + family_offset + sku_offset + sku_age_slope * age + e
    penalties:  b ~ small,   family ~ medium,   sku ~ larger,   slopes ~ largest

With ridge, a column scaled by s gets effective penalty alpha / s^2, so the
hierarchy is encoded by scaling one-hot blocks before a single Ridge fit.

Intervals: split-conformal on log residuals from grouped out-of-fold
predictions, with a per-SKU inflation sqrt(1 + k/n_sku) so thin SKUs get wider
intervals (their level itself is uncertain).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

CAT_LEVELS = {
    "spec_region": ["GCC", "American", "Japanese", "Canadian", "Other"],
    "accident_history": ["None", "Minor", "Major", "Unknown"],
    "seller_type": ["Dealer", "Private"],
    "source": ["site_a", "site_b", "site_c"],
    "city": ["Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Ras Al Khaimah"],
}
REF_DATE = pd.Timestamp("2026-01-01")


def fix_price_scale(price: float, ref: float, outlier: float = 3.0, ok: float = 1.8) -> tuple[float, str]:
    """Repair decimal-shift typos (x10, /10, x100 ...) relative to a reference price.

    Returns (new_price, action) with action in {"ok", "rescaled", "dropped"}.
    Only rescales when the original is far off AND one power of ten lands it
    close to the reference; otherwise a far-off price is dropped (NaN).
    """
    if not np.isfinite(price) or price <= 0 or not np.isfinite(ref) or ref <= 0:
        return np.nan, "dropped"
    r = price / ref
    if 1 / outlier <= r <= outlier:
        return price, "ok"
    for f in (10, 0.1, 100, 0.01, 1000, 0.001):
        if 1 / ok <= r * f <= ok:
            return price * f, "rescaled"
    return np.nan, "dropped"


def volume_group(n: int) -> str:
    """Brief: high 40+, mid 15-40, low <= ~12 (VXR has 13 raw labels, treated as low)."""
    if n >= 40:
        return "high"
    if n >= 15:
        return "mid"
    return "low"


@dataclass
class PriceModel:
    alpha: float = 1.0
    s_family: float = 0.7
    s_sku: float = 0.5
    s_slope: float = 0.15
    interval_k: float = 6.0
    catalog: pd.DataFrame | None = None
    ridge: Ridge | None = None
    cols_: list = field(default_factory=list)
    km_med_: dict = field(default_factory=dict)
    q_: tuple = (-0.15, 0.15)
    n_sku_: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- design matrix
    def _design(self, df: pd.DataFrame, sku: pd.Series) -> pd.DataFrame:
        cat = self.catalog.set_index("sku")
        listing_t = df["listing_date"].dt.year + (df["listing_date"].dt.day_of_year - 1) / 365.25
        age = (listing_t - df["year"]).clip(lower=0, upper=15).fillna(5.0)
        km = df["mileage_km"].copy()
        # impute missing/sentinel mileage from age (median km per year of age, from training)
        imp = age.round().map(self.km_med_).fillna(self.km_med_.get("all", 80000))
        km_missing = km.isna().astype(float)
        km = km.fillna(imp)
        X = pd.DataFrame(index=df.index)
        X["age"] = age
        X["age2"] = age ** 2 / 10
        X["log_km"] = np.log1p(km / 1000)
        X["km_missing"] = km_missing
        X["months"] = (df["listing_date"] - REF_DATE).dt.days / 30.44
        for col, levels in CAT_LEVELS.items():
            for lv in levels[1:]:
                X[f"{col}={lv}"] = (df[col] == lv).astype(float)
        fam = sku.map(cat["model"])
        for f in sorted(self.catalog["model"].unique()):
            X[f"fam={f}"] = (fam == f).astype(float) * self.s_family
        for s in self.catalog["sku"]:
            ind = (sku == s).astype(float)
            X[f"sku={s[:8]}"] = ind * self.s_sku
            X[f"sku_age={s[:8]}"] = ind * (age - 4) * self.s_slope
        return X

    def _offset(self, sku: pd.Series) -> np.ndarray:
        return np.log(sku.map(self.catalog.set_index("sku")["msrp_new_aed"]).astype(float).values)

    # ---------------------------------------------------------------- fit / predict
    def fit(self, df: pd.DataFrame, sku: pd.Series, price: pd.Series, weight=None) -> "PriceModel":
        listing_t = df["listing_date"].dt.year + (df["listing_date"].dt.day_of_year - 1) / 365.25
        age = (listing_t - df["year"]).clip(lower=0, upper=15).round()
        km = df["mileage_km"]
        self.km_med_ = km.groupby(age).median().dropna().to_dict()
        self.km_med_["all"] = float(km.median())
        X = self._design(df, sku)
        self.cols_ = list(X.columns)
        y = np.log(price.values) - self._offset(sku)
        self.ridge = Ridge(alpha=self.alpha).fit(X.values, y, sample_weight=weight)
        self.n_sku_ = sku.value_counts().to_dict()
        return self

    def predict_log(self, df: pd.DataFrame, sku: pd.Series) -> np.ndarray:
        X = self._design(df, sku)[self.cols_]
        return self.ridge.predict(X.values) + self._offset(sku)

    def set_interval(self, oof_resid: np.ndarray, coverage: float = 0.85):
        """Split-conformal quantiles of OOF log residuals. Nominal 0.85 (not 0.80): on the time
        split, intervals calibrated in-sample under-covered by ~4 points because of market drift."""
        lo, hi = (1 - coverage) / 2, 1 - (1 - coverage) / 2
        self.q_ = (float(np.quantile(oof_resid, lo)), float(np.quantile(oof_resid, hi)))
        return self

    def predict(self, df: pd.DataFrame, sku: pd.Series) -> pd.DataFrame:
        mu = self.predict_log(df, sku)
        n = sku.map(self.n_sku_).fillna(0).values
        infl = np.sqrt(1 + self.interval_k / np.maximum(n, 1))
        lo, hi = self.q_
        return pd.DataFrame({
            "pred_price_aed": np.exp(mu),
            "pred_price_p10": np.exp(mu + lo * infl),
            "pred_price_p90": np.exp(mu + hi * infl),
        }, index=df.index)

    def sku_effects(self) -> pd.DataFrame:
        coef = dict(zip(self.cols_, self.ridge.coef_))
        rows = []
        for s in self.catalog["sku"]:
            fam = self.catalog.set_index("sku").at[s, "model"]
            rows.append({"sku": s, "n": self.n_sku_.get(s, 0),
                         "family_effect": coef[f"fam={fam}"] * self.s_family,
                         "sku_effect": coef[f"sku={s[:8]}"] * self.s_sku})
        return pd.DataFrame(rows)


def ape(pred, true) -> np.ndarray:
    return np.abs(np.asarray(pred) - np.asarray(true)) / np.asarray(true)
