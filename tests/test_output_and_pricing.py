import shutil

import numpy as np
import pandas as pd
import pytest

from kavak_pricing.__main__ import main
from kavak_pricing.data import SUBMISSION_COLS, load_dataset
from kavak_pricing.mapping import Decider, explicit_rule_precision
from kavak_pricing.predict import validate_submission
from kavak_pricing.pricing import PriceModel

CAT = {"SKU_A", "SKU_B"}


def _sub(**over):
    d = {"listing_id": ["L1", "L2"], "pred_sku": ["SKU_A", "NO_MATCH"], "match_confidence": [0.95, 0.9],
         "auto_accept": [1, 1], "pred_price_aed": [100.0, np.nan], "pred_price_p10": [90.0, np.nan],
         "pred_price_p90": [110.0, np.nan]}
    d.update(over)
    return pd.DataFrame(d)[SUBMISSION_COLS]


# ------------------------------------------------------------------ output schema
def test_valid_submission_passes():
    validate_submission(_sub(), ["L1", "L2"], CAT)


@pytest.mark.parametrize("bad", [
    dict(pred_price_p10=[101.0, np.nan]),                 # p10 > price
    dict(pred_price_aed=[np.nan, np.nan]),                # catalog sku without price
    dict(pred_price_aed=[100.0, 5.0]),                    # NO_MATCH with a price
    dict(match_confidence=[1.2, 0.9]),
    dict(auto_accept=[2, 1]),
    dict(pred_sku=["SKU_Z", "NO_MATCH"]),
])
def test_invalid_submissions_rejected(bad):
    with pytest.raises(AssertionError):
        validate_submission(_sub(**bad), ["L1", "L2"], CAT)


def test_rows_must_match_test_order():
    with pytest.raises(AssertionError):
        validate_submission(_sub(), ["L2", "L1"], CAT)


# ------------------------------------------------------------------ CLI failure modes
def test_missing_input_exits_cleanly_without_output(tmp_path, capsys):
    d = tmp_path / "data"
    shutil.copytree("data", d, ignore=shutil.ignore_patterns("*.jpg"))
    (d / "listings_test.csv").unlink()
    out = tmp_path / "pred.csv"
    rc = main(["predict", "--data-dir", str(d), "--out", str(out)])
    assert rc == 2
    assert "listings_test.csv" in capsys.readouterr().err
    assert not out.exists()


def test_malformed_overrides_fail_before_training(tmp_path, capsys):
    bad = tmp_path / "ov.csv"
    bad.write_text("override_id,listing_id\nX,L1\n")
    out = tmp_path / "pred.csv"
    rc = main(["predict", "--data-dir", "data", "--out", str(out), "--overrides", str(bad)])
    assert rc == 2 and not out.exists()


def test_loader_reads_real_data():
    ds = load_dataset("data")
    assert len(ds.catalog) == 10 and len(ds.test) == 187
    assert ds.train["sku"].isin(ds.catalog["sku"]).all()


# ------------------------------------------------------------------ pricing model
def _toy_market(rng, n_a=60, n_b=2):
    """Two SKUs of the same family; B is thin and genuinely 10% pricier than A."""
    cat = pd.DataFrame({"sku": ["A", "B"], "model": ["Fam", "Fam"], "msrp_new_aed": [100_000, 100_000]})
    rows = []
    for sku, n, lvl in (("A", n_a, 1.0), ("B", n_b, 1.1)):
        for _ in range(n):
            age = rng.uniform(1, 6)
            rows.append({"sku": sku, "year": 2026 - round(age), "listing_date": pd.Timestamp("2026-06-01"),
                         "mileage_km": 20_000 * age, "spec_region": "GCC", "accident_history": "None",
                         "seller_type": "Dealer", "source": "site_a", "city": "Dubai",
                         "price": 100_000 * lvl * np.exp(-0.1 * age + rng.normal(0, 0.03))})
    return cat, pd.DataFrame(rows)


def test_thin_sku_is_shrunk_but_not_ignored():
    rng = np.random.default_rng(0)
    cat, df = _toy_market(rng)
    pm = PriceModel(catalog=cat).fit(df, df["sku"], df["price"])
    probe = df.iloc[[0]].copy()
    pa = pm.predict_log(probe, pd.Series(["A"]))[0]
    pb = pm.predict_log(probe, pd.Series(["B"]))[0]
    gap = np.exp(pb - pa) - 1
    assert 0.0 < gap < 0.10  # moves toward the true +10% but is shrunk with only 2 listings


def test_interval_contains_point_and_is_wider_for_thin_skus():
    rng = np.random.default_rng(1)
    cat, df = _toy_market(rng)
    pm = PriceModel(catalog=cat).fit(df, df["sku"], df["price"]).set_interval(rng.normal(0, 0.1, 500))
    probe = pd.concat([df.iloc[[0]], df.iloc[[0]]])
    pr = pm.predict(probe, pd.Series(["A", "B"], index=probe.index))
    assert (pr["pred_price_p10"] <= pr["pred_price_aed"]).all() and (pr["pred_price_aed"] <= pr["pred_price_p90"]).all()
    w = (pr["pred_price_p90"] - pr["pred_price_p10"]) / pr["pred_price_aed"]
    assert w.iloc[1] > w.iloc[0]


# ------------------------------------------------------------------ decision layer
def test_explicit_rule_precision_bayes():
    # 0 false fires on 352 catalog cars, 10% prevalence, 50% recall -> well above the 2/3 bar
    assert explicit_rule_precision(0, 352, 0.10) > 0.9
    # a noisy rule should NOT clear the auto-drop bar
    assert explicit_rule_precision(60, 352, 0.10) < 2 / 3


def test_guardrail_blocks_auto_accept():
    cat = pd.DataFrame({"sku": ["A", "B"], "model": ["M", "N"]})
    raw = pd.DataFrame({"listing_id": ["L1", "L2"], "top_label": ["A", "A"], "top_raw": [0.999, 0.999],
                        "best_sku": ["A", "A"], "best_sku_raw": [0.999, 0.999], "p_nomatch": [0.0, 0.0],
                        "guard_conflict": [False, True], "explicit_lookalike": [False, False],
                        "top3": [[], []]})
    d = Decider(cat)
    d.sku_cal = {}  # identity calibration
    out = d.transform(raw)
    assert out["auto_accept"].tolist() == [1, 0]
    assert out["guardrail_blocked"].tolist() == [False, True]
