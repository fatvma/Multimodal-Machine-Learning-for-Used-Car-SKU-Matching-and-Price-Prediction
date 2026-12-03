import numpy as np
import pandas as pd
import pytest

from kavak_pricing.data import DataError, clean_listings, parse_model_years
from kavak_pricing.mapping import breakeven_thresholds, combine, decision_cost, apply_thresholds
from kavak_pricing.pricing import fix_price_scale
from kavak_pricing.text import lookalike_hits, normalize


def _listing(**kw):
    base = dict(listing_id="L1", source="site_a", listing_date="2026-05-01", title="t", description="d",
                make="", model="", year="2020", mileage_km="50000", engine_cc="", cylinders="",
                transmission="Automatic", body_type="", exterior_color="White", spec_region="GCC",
                city="Dubai", seller_type="Dealer", accident_history="None", image_files="a.jpg;b.jpg",
                price_aed="50000")
    base.update(kw)
    return base


# ------------------------------------------------------------------ cleaning
def test_mileage_sentinels_become_missing():
    df = pd.DataFrame([_listing(listing_id="A", mileage_km="999999"),
                       _listing(listing_id="B", mileage_km="0"),
                       _listing(listing_id="C", mileage_km="81,600")])
    out = clean_listings(df, has_price=True, has_sku=False)
    assert out["mileage_km"].isna().tolist() == [True, True, False]
    assert out.loc[2, "mileage_km"] == 81600
    assert out["mileage_flag"].tolist() == [True, True, False]


def test_engine_in_litres_is_converted_to_cc():
    out = clean_listings(pd.DataFrame([_listing(engine_cc="4.0")]), has_price=True, has_sku=False)
    assert out.loc[0, "engine_cc"] == 4000


def test_duplicate_listing_ids_rejected():
    df = pd.DataFrame([_listing(), _listing()])
    with pytest.raises(DataError):
        clean_listings(df, has_price=True, has_sku=False)


def test_bad_date_rejected():
    with pytest.raises(DataError):
        clean_listings(pd.DataFrame([_listing(listing_date="not-a-date")]), has_price=True, has_sku=False)


def test_model_years():
    assert parse_model_years("2022-2025") == (2022, 2025)
    assert parse_model_years("2020") == (2020, 2020)


# ------------------------------------------------------------------ price scale repair
@pytest.mark.parametrize("price,ref,expected,action", [
    (1_940_000, 147_500, 194_000, "rescaled"),   # extra zero
    (16_200, 147_500, 162_000, "rescaled"),      # missing zero
    (3_350, 35_500, 33_500, "rescaled"),
    (150_000, 147_500, 150_000, "ok"),
    (60_000, 147_500, 60_000, "ok"),              # cheap but plausible: keep
])
def test_fix_price_scale(price, ref, expected, action):
    new, act = fix_price_scale(price, ref)
    assert act == action
    assert new == pytest.approx(expected)


def test_fix_price_scale_drops_unfixable():
    new, act = fix_price_scale(700_000, 147_500)  # 4.7x: no power of ten lands near ref
    assert act == "dropped" and np.isnan(new)


# ------------------------------------------------------------------ text
@pytest.mark.parametrize("raw,expected_sub", [
    ("Toyoa Ladn Cruiser VXR 2023", "toyota land cruiser vxr 2023"),
    ("Nissan Patrol SE Titanimu2 024", "titanium 2024"),
    ("نيسان باترول LE بلاتينيوم 2021", "nissan patrol le platinum 2021"),
    ("land cruiser جي اكس ار 2024", "land cruiser gxr 2024"),
    ("Nissan Sunny SV2 020", "sunny sv 2020"),
])
def test_normalize(raw, expected_sub):
    assert expected_sub in normalize(raw)


def test_cruise_control_not_corrected_to_cruiser():
    assert "cruise control" in normalize("Features: cruise control")


def test_lookalike_hits():
    assert lookalike_hits(normalize("Nissan Patrol Nismo 2021"))["patrol"]
    assert lookalike_hits(normalize("Nissan Sunny S 2024"))["sunny"]
    assert not lookalike_hits(normalize("Nissan Sunny SV 2024"))["sunny"]
    assert not any(lookalike_hits(normalize("Nissan Patrol SE Titanium 2022")).values())


# ------------------------------------------------------------------ decision layer
def test_breakeven_thresholds_follow_cost_table():
    thr = breakeven_thresholds()
    assert thr["sku"] == pytest.approx(0.9)
    assert thr["no_match"] == pytest.approx(2 / 3)


def test_decision_cost():
    pred = np.array(["A", "A", "NO_MATCH", "NO_MATCH", "A"])
    truth = np.array(["A", "B", "NO_MATCH", "A", "B"])
    acc = np.array([1, 1, 1, 1, 0])
    assert decision_cost(pred, truth, acc).tolist() == [0, 10, 0, 3, 1]


def test_apply_thresholds():
    pred = np.array(["A", "A", "NO_MATCH", "NO_MATCH"])
    conf = np.array([0.95, 0.85, 0.7, 0.6])
    assert apply_thresholds(pred, conf, breakeven_thresholds()).tolist() == [1, 0, 1, 0]


def test_combine_is_a_distribution_and_rejects_when_nothing_fits():
    p = np.array([[0.9, 0.05, 0.05], [0.02, 0.01, 0.03]])
    d = combine(p)
    assert np.allclose(d.sum(1), 1)
    assert d[0].argmax() == 0
    assert d[1].argmax() == 3  # NO_MATCH column
