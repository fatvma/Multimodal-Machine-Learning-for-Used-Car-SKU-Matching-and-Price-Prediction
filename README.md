# Kavak UAE — listing-to-SKU mapping and pricing

Maps scraped used-car listings to catalog SKUs (or `NO_MATCH`) using specs, bilingual text and
photos, decides which matches can skip human review using the brief's cost table, and prices every
mapped listing with an 80% interval, including SKUs with only 2–6 listings.

The design, validation and results are in `report.pdf`. This file covers setup and running the code.

## Setup (CPU, Python 3.12)

```bash
python3.12 -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the open-source CLIP ViT-B/32 weights (`laion2b_s34b_b79k`, ~600 MB) from
Hugging Face and embeds every photo (~3 minutes on a laptop CPU). Embeddings are cached in
`.cache/` and keyed by **file content hash**, so a copy of `data/` in another folder reuses the cache.
If your network has trouble with Hugging Face's transfer backend, set `HF_HUB_DISABLE_XET=1`.

## Data

The `data/` folder is not included in this repository or archive. Put the provided data folder
(`catalog.csv`, `listings_*.csv`, `images/`, `catalog_images/` and the rest) at `data/`, or point
`--data-dir` at any folder with the same layout.

## Produce `predictions.csv`

```bash
python -m kavak_pricing predict --data-dir data/ --out predictions.csv
```

Full interface:

```
python -m kavak_pricing predict --data-dir <folder> --out <predictions.csv>
                                [--overrides <file.csv>] [--as-of YYYY-MM-DD] [--seed <int>]
                                [--cache-dir .cache]
```

* Trains from scratch on `listings_train.csv` (+ `listings_unlabeled.csv` if present) and predicts
  exactly the rows of `listings_test.csv`, in their order. Training does not depend on the test rows.
* `--as-of` defaults to the latest `listing_date` in the data and decides which overrides are active.
* Same `--seed` gives the same output (the pipeline is deterministic; the seed fixes any RNG use).
* Missing or malformed inputs stop the run with `ERROR: ...` and exit code 2. The output is validated
  against the submission schema and written atomically, so a failed run never leaves a partial file.
* Runtime: about 6 minutes with a warm cache, about 9 minutes cold, on a 4-core / 8 GB laptop.

Side outputs, written next to `--out`:

| File | Contents |
|---|---|
| `<out>_review_queue.csv` | `auto_accept = 0` rows with the top-3 SKUs, why they were sent to review, title and photos (input to the Streamlit app) |
| `<out>_overrides_log.csv` | every override row and what happened to it (`applied`, `superseded`, `inactive` meaning not yet active or expired, or `invalid`), plus the model's own SKU and confidence, `model_disagrees`, and `second_review` (set when the model was at least 0.95 confident and was overruled) |
| `<out>_run_meta.json` | run parameters and counts (auto-accepted, NO_MATCH, label suspects dropped, pricing rows, runtime) |

## Reviewer overrides (Task D)

```bash
python -m kavak_pricing predict --data-dir data/ --out predictions.csv --overrides data/overrides_example.csv
```

Policy, implemented in `kavak_pricing/overrides.py` and tested in `tests/test_overrides.py`:

* **Active** when `created_at <= as-of < expires_at`.
* **Default expiry** when `expires_at` is blank:
  * a listing's SKU lasts 180 days, because a car's identity does not change;
  * a listing's price lasts 14 days, because asking prices go stale quickly;
  * a title pattern lasts 90 days, because aliases and the catalog drift, so patterns are re-checked each quarter.
  A listing-level row that sets both SKU and price gets a separate expiry for each.
* **Conflicts** are resolved separately for each field (`sku`, `price`):
  * a listing-level override beats a pattern override;
  * within the same level, the newest `created_at` wins;
  * remaining ties go to the highest `override_id`.
  A listing override that only fixes the price therefore does not block a pattern's SKU.
* An applied SKU override sets `match_confidence = 1` and `auto_accept = 1`. If the SKU changes and
  no price is given, the listing is re-priced for the new SKU. `NO_MATCH` clears the prices.
  A price override collapses the interval to that price.
* Bad individual rows (an invalid regex, an unknown SKU) are logged as `invalid` and skipped. A file
  that is structurally malformed stops the run.

## Validation and MLflow tracking (Task D option 1)

```bash
python -m kavak_pricing validate --data-dir data/ --mlflow
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db    # optional: browse at http://127.0.0.1:5000
```

This runs every experiment in the report and writes tables to `artifacts/validation/`:

* **Mapping:** grouped cross-validation, a time split (Jan–Jul → Aug–Sep) and a sibling hold-out;
  reliability tables and a threshold sweep.
* **Pricing:** a time split against baselines, per-SKU out-of-fold errors with confidence intervals,
  and a thin-data simulation.

With `--mlflow` it logs parameters, metrics by volume group, the tables and the fitted mapping model
to a local store: a SQLite file at `mlruns/mlflow.db`, with artifacts in `mlruns/artifacts/`. No server is
needed. MLflow 3 put the plain `./mlruns` file store into maintenance mode, so SQLite is used instead.

## Review queue UI (Task D option 3)

```bash
streamlit run app/review_app.py -- --queue predictions_review_queue.csv --data-dir data/ \
    --overrides-out reviewer_overrides.csv
```

The app shows each listing sent to review with its photos, the model's top-3 SKUs, the catalog
reference photos and the price. The reviewer's decision is saved as a row in the overrides format;
pass that file to the next `predict --overrides` run to close the loop.

## Tests

```bash
pytest
```

The tests cover:

* cleaning: mileage placeholders, engine size in litres, duplicate IDs, bad dates;
* repair of price decimal-shift typos;
* Arabic and typo text normalisation, and look-alike detection;
* the cost table and threshold derivation;
* override activity windows, default expiry and precedence;
* output schema validation;
* CLI failure modes (exit code 2, no file written);
* pricing shrinkage and interval width for thin SKUs;
* guardrails.

## Layout

```
kavak_pricing/
  data.py             load + schema-check inputs, generic cleaning
  text.py             Arabic/typo normalisation, trim and look-alike vocabularies
  images.py           CLIP embeddings with content-hash cache, zero-shot photo-type filter
  image_features.py   listing-level image features
  prep.py             relist grouping, pseudo look-alikes, label-noise flags
  mapping.py          base models, pairwise SKU scorer, calibration, guardrails, cost thresholds
  pricing.py          hierarchical (partially pooled) price model, conformal intervals
  pipeline.py         shared training recipe (validation and production use the same code)
  predict.py          production run, schema validation, atomic writes
  overrides.py        reviewer overrides
  validate.py, validate_pricing.py, run_validation.py   experiments + MLflow
  config.py           hyper-parameters frozen from validation
app/review_app.py     Streamlit review queue
tests/                unit tests
```
