"""Loading, schema validation and generic cleaning of the input folder.

Everything that touches raw files lives here so that the rest of the pipeline
can assume typed, validated DataFrames.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NO_MATCH = "NO_MATCH"

CATALOG_COLS = [
    "sku", "make", "model", "generation", "trim", "model_years", "engine_capacity_l",
    "cylinders", "horse_power", "fuel", "transmission", "drive_type", "body_type",
    "doors", "seats", "key_features", "msrp_new_aed", "catalog_images",
]
LISTING_COLS = [
    "listing_id", "source", "listing_date", "title", "description", "make", "model",
    "year", "mileage_km", "engine_cc", "cylinders", "transmission", "body_type",
    "exterior_color", "spec_region", "city", "seller_type", "accident_history",
    "image_files",
]
SUBMISSION_COLS = [
    "listing_id", "pred_sku", "match_confidence", "auto_accept",
    "pred_price_aed", "pred_price_p10", "pred_price_p90",
]

# Odometer values that are placeholders rather than readings.
MILEAGE_SENTINELS = {999999, 9999999, 0}


class DataError(Exception):
    """Raised when an input file is missing or malformed. Message is user-facing."""


@dataclass
class Dataset:
    catalog: pd.DataFrame
    train: pd.DataFrame
    unlabeled: pd.DataFrame
    test: pd.DataFrame
    data_dir: Path

    @property
    def image_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def catalog_image_dir(self) -> Path:
        return self.data_dir / "catalog_images"


def _read_csv(path: Path, required: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"Missing input file: {path}")
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    except Exception as exc:  # pragma: no cover - depends on file corruption mode
        raise DataError(f"Could not parse {path}: {exc}") from exc
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataError(f"{path.name} is missing required columns: {missing}")
    return df


def parse_model_years(s: str) -> tuple[int, int]:
    """'2022-2025' -> (2022, 2025); '2020' -> (2020, 2020)."""
    parts = [int(p) for p in str(s).replace(" ", "").split("-") if p]
    if not parts:
        raise DataError(f"Bad model_years value: {s!r}")
    return min(parts), max(parts)


def clean_catalog(cat: pd.DataFrame) -> pd.DataFrame:
    cat = cat.copy()
    if cat["sku"].duplicated().any():
        raise DataError("catalog.csv has duplicate sku values")
    years = cat["model_years"].map(parse_model_years)
    cat["year_min"] = years.map(lambda t: t[0])
    cat["year_max"] = years.map(lambda t: t[1])
    for c in ["engine_capacity_l", "cylinders", "horse_power", "msrp_new_aed", "doors", "seats"]:
        cat[c] = pd.to_numeric(cat[c], errors="coerce")
    cat["image_list"] = cat["catalog_images"].map(lambda s: [f for f in s.split(";") if f])
    cat["name"] = cat["make"] + " " + cat["model"] + " " + cat["trim"]
    return cat.reset_index(drop=True)


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace(",", "", regex=False).str.strip(), errors="coerce")


def clean_listings(df: pd.DataFrame, has_price: bool, has_sku: bool) -> pd.DataFrame:
    """Type coercion and value-level cleaning that needs no model.

    Price *scale* errors (x10 / /10 typos) need a per-SKU reference and are
    handled in pricing.fix_price_scale, not here.
    """
    df = df.copy()
    if df["listing_id"].duplicated().any():
        dups = df.loc[df["listing_id"].duplicated(), "listing_id"].tolist()[:5]
        raise DataError(f"Duplicate listing_id values, e.g. {dups}")
    for c in ["title", "description", "make", "model", "transmission", "body_type",
              "exterior_color", "spec_region", "city", "seller_type", "accident_history",
              "source", "image_files"]:
        df[c] = df[c].fillna("").astype(str).str.strip()

    df["listing_date"] = pd.to_datetime(df["listing_date"], errors="coerce")
    if df["listing_date"].isna().any():
        bad = df.loc[df["listing_date"].isna(), "listing_id"].tolist()[:5]
        raise DataError(f"Unparseable listing_date for listings {bad}")

    df["year"] = _to_num(df["year"])
    df["engine_cc"] = _to_num(df["engine_cc"])
    df["cylinders"] = _to_num(df["cylinders"])

    km = _to_num(df["mileage_km"])
    df["mileage_flag"] = km.isna() | km.isin(MILEAGE_SENTINELS) | (km > 600_000)
    df["mileage_km"] = km.where(~df["mileage_flag"])

    # Engine size typed in litres (e.g. "4.0") rather than cc.
    small = df["engine_cc"] < 20
    df.loc[small, "engine_cc"] = df.loc[small, "engine_cc"] * 1000

    df["image_list"] = df["image_files"].map(lambda s: [f for f in s.split(";") if f.strip()])
    df["text"] = (df["title"] + " . " + df["description"]).str.strip()

    if has_price:
        df["price_aed"] = _to_num(df["price_aed"])
    if has_sku:
        df["sku"] = df["sku"].fillna("").astype(str).str.strip()
    return df.reset_index(drop=True)


def load_dataset(data_dir: str | Path) -> Dataset:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise DataError(f"--data-dir does not exist or is not a folder: {data_dir}")
    catalog = clean_catalog(_read_csv(data_dir / "catalog.csv", CATALOG_COLS))
    train = clean_listings(_read_csv(data_dir / "listings_train.csv", LISTING_COLS + ["price_aed", "sku"]),
                           has_price=True, has_sku=True)
    unl_path = data_dir / "listings_unlabeled.csv"
    if unl_path.exists():
        unlabeled = clean_listings(_read_csv(unl_path, LISTING_COLS + ["price_aed"]),
                                   has_price=True, has_sku=False)
    else:  # optional input: the pipeline still works without it
        unlabeled = train.iloc[0:0].drop(columns=["sku"])
    test = clean_listings(_read_csv(data_dir / "listings_test.csv", LISTING_COLS),
                          has_price=False, has_sku=False)
    if len(test) == 0:
        raise DataError("listings_test.csv has no rows")

    unknown = sorted(set(train["sku"]) - set(catalog["sku"]))
    if unknown:
        # Labels pointing outside the catalog cannot be learned from; drop them loudly.
        print(f"[data] WARNING: dropping {(train['sku'].isin(unknown)).sum()} train rows "
              f"with sku not in catalog: {unknown[:3]}")
        train = train[~train["sku"].isin(unknown)].reset_index(drop=True)

    for name, df in [("train", train), ("unlabeled", unlabeled), ("test", test)]:
        missing = [f for files in df["image_list"] for f in files
                   if not (data_dir / "images" / f).exists()]
        if missing:
            print(f"[data] WARNING: {len(missing)} image files referenced in {name} are missing, "
                  f"e.g. {missing[:3]}; those images are skipped.")
    return Dataset(catalog=catalog, train=train, unlabeled=unlabeled, test=test, data_dir=data_dir)


def year_compatible(year: float, year_min: int, year_max: int) -> bool:
    if year is None or np.isnan(year):
        return True  # unknown year cannot rule a SKU out
    return year_min <= year <= year_max
