import numpy as np
import pandas as pd
import pytest

from kavak_pricing.data import DataError
from kavak_pricing.overrides import apply_overrides, load_overrides

SKUS = {"SKU_A", "SKU_B"}
COLS = "override_id,listing_id,title_pattern,sku,price_aed,created_at,expires_at,reviewer,reason\n"


def _write(tmp_path, rows):
    p = tmp_path / "ov.csv"
    p.write_text(COLS + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def _setup():
    listings = pd.DataFrame({"listing_id": ["L1", "L2", "L3"],
                             "title": ["Patrol Nismo 2021", "Patrol SE 2022", "Sunny SV 2020"]})
    pred = pd.DataFrame({"listing_id": ["L1", "L2", "L3"], "pred_sku": ["SKU_A", "SKU_A", "SKU_B"],
                         "match_confidence": [0.8, 0.95, 0.99], "auto_accept": [0, 1, 1],
                         "pred_price_aed": [100.0, 200.0, 50.0], "pred_price_p10": [90.0, 180.0, 45.0],
                         "pred_price_p90": [110.0, 220.0, 55.0]})
    return listings, pred


def _reprice(ids, skus):
    return pd.DataFrame({"p": [999.0] * len(ids), "lo": [900.0] * len(ids), "hi": [1100.0] * len(ids)})


def _run(tmp_path, rows, as_of="2026-11-15"):
    listings, pred = _setup()
    ov = load_overrides(_write(tmp_path, rows))
    return apply_overrides(pred, listings, ov, SKUS, pd.Timestamp(as_of), _reprice)


def test_expired_override_is_ignored(tmp_path):
    res = _run(tmp_path, ["O1,L1,,NO_MATCH,,2026-01-01,2026-02-01,R1,x"])
    assert res.predictions.loc[0, "pred_sku"] == "SKU_A"
    assert (res.log["status"] == "inactive").all()


def test_expires_at_is_exclusive(tmp_path):
    res = _run(tmp_path, ["O1,L1,,NO_MATCH,,2026-11-01,2026-11-15,R1,x"], as_of="2026-11-15")
    assert res.predictions.loc[0, "pred_sku"] == "SKU_A"


def test_future_override_not_yet_active(tmp_path):
    res = _run(tmp_path, ["O1,L1,,NO_MATCH,,2026-12-01,,R1,x"])
    assert res.predictions.loc[0, "pred_sku"] == "SKU_A"


def test_default_expiry_price_is_short_sku_is_long(tmp_path):
    # created 30 days before as-of, no expiry: price (14d) expired, sku (180d) active
    res = _run(tmp_path, ["O1,L2,,SKU_B,123456,2026-10-16,,R1,x"])
    p = res.predictions.loc[1]
    assert p["pred_sku"] == "SKU_B"
    assert p["pred_price_aed"] == 999.0  # re-priced for the new SKU, not the stale fixed price


def test_listing_beats_pattern_and_nomatch_clears_price(tmp_path):
    res = _run(tmp_path, [
        "O1,,(?i)nismo,SKU_B,,2026-11-01,,R1,pattern",
        "O2,L1,,NO_MATCH,,2026-10-01,,R2,listing",  # older, but listing-level wins
    ])
    p = res.predictions.loc[0]
    assert p["pred_sku"] == "NO_MATCH" and p["auto_accept"] == 1 and p["match_confidence"] == 1.0
    assert np.isnan(p["pred_price_aed"])
    st = res.log.set_index("override_id")["status"]
    assert st["O2"] == "applied" and st["O1"] == "superseded"


def test_confident_model_disagreement_flagged_for_second_review(tmp_path):
    # L3: model said SKU_B with 0.99; reviewer says SKU_A -> disagreement + second review
    # L1: model said SKU_A with 0.80; reviewer says SKU_B -> disagreement, no second review
    res = _run(tmp_path, ["O1,L3,,SKU_A,,2026-11-10,,R1,x", "O2,L1,,SKU_B,,2026-11-10,,R1,y"])
    log = res.log.set_index("override_id")
    assert log.at["O1", "model_disagrees"] and log.at["O1", "second_review"]
    assert log.at["O2", "model_disagrees"] and not log.at["O2", "second_review"]
    assert log.at["O1", "model_sku"] == "SKU_B"


def test_newest_wins_within_same_level(tmp_path):
    res = _run(tmp_path, ["O1,,(?i)patrol,SKU_B,,2026-10-01,,R1,a",
                          "O2,,(?i)patrol se,SKU_A,,2026-11-01,,R1,b"])
    assert res.predictions.loc[0, "pred_sku"] == "SKU_B"   # only O1 matches L1
    assert res.predictions.loc[1, "pred_sku"] == "SKU_A"   # both match L2, O2 newer


def test_price_override_collapses_interval(tmp_path):
    res = _run(tmp_path, ["O1,L3,,,48000,2026-11-10,,R1,dealer confirmed"])
    p = res.predictions.loc[2]
    assert p["pred_price_p10"] == p["pred_price_aed"] == p["pred_price_p90"] == 48000
    assert p["pred_sku"] == "SKU_B"  # mapping untouched


def test_bad_rows_are_logged_not_fatal(tmp_path):
    res = _run(tmp_path, ["O1,,([unclosed,SKU_A,,2026-11-01,,R1,x",
                          "O2,L1,,NOT_A_SKU,,2026-11-01,,R1,x"])
    assert set(res.log["status"]) == {"invalid"}
    assert res.predictions.loc[0, "pred_sku"] == "SKU_A"


def test_structurally_bad_file_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("override_id,listing_id\nO1,L1\n")
    with pytest.raises(DataError):
        load_overrides(p)


def test_example_file_loads():
    ov = load_overrides("data/overrides_example.csv")
    assert len(ov) == 4
