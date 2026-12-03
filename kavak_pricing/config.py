"""Hyper-parameters fixed from validation (see artifacts/validation and the report).

They are frozen here so the production command is fast and does exactly what was validated.
Re-run `python -m kavak_pricing validate` to re-select them.
"""

# Pair-scorer regularisation (logistic regression C).
MAPPING_C_PAIR = 0.5

# Unlabeled listings are used as extra pricing data when mapped with at least this calibrated
# confidence (same bar as auto-accept: we would trust them in production too).
PSEUDO_LABEL_MIN_CONF = 0.9

# Hierarchical ridge penalties, chosen by grouped-CV MAPE on Jan-Jul (pricing_grid_early.csv).
PRICE_PARAMS = {"alpha": 0.5, "s_family": 1.5, "s_sku": 0.3, "s_slope": 0.1}

# Interval: nominal conformal level and thin-SKU inflation sqrt(1 + k / n_sku).
INTERVAL_NOMINAL = 0.85
INTERVAL_K = 6.0
