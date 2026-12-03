"""Review queue for listings the model did not auto-accept.

Run:
    streamlit run app/review_app.py -- --queue predictions_review_queue.csv --data-dir data/ \
        --overrides-out reviewer_overrides.csv

Shows each auto_accept = 0 listing with its photos, the model's top-3 SKUs and the price,
and saves the reviewer's decision as a row in the overrides format (Task D), which the
next `python -m kavak_pricing predict --overrides reviewer_overrides.csv` run applies.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

OVERRIDE_COLS = ["override_id", "listing_id", "title_pattern", "sku", "price_aed",
                 "created_at", "expires_at", "reviewer", "reason"]


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default="predictions_review_queue.csv")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--overrides-out", default="reviewer_overrides.csv")
    return ap.parse_known_args(sys.argv[1:])[0]


args = _args()
st.set_page_config(page_title="Kavak pricing review queue", layout="wide")


@st.cache_data
def load(queue_path: str, data_dir: str):
    q = pd.read_csv(queue_path)
    cat = pd.read_csv(Path(data_dir) / "catalog.csv")
    return q, cat


queue, catalog = load(args.queue, args.data_dir)
names = dict(zip(catalog["sku"], catalog["make"] + " " + catalog["model"] + " " + catalog["trim"]))
names["NO_MATCH"] = "NO_MATCH (not in catalog)"
out_path = Path(args.overrides_out)
done = set(pd.read_csv(out_path)["listing_id"].dropna()) if out_path.exists() else set()

st.title("Review queue")
reviewer = st.sidebar.text_input("Reviewer ID", value="R01")
hide_done = st.sidebar.checkbox("Hide reviewed", value=True)
todo = queue[~queue["listing_id"].isin(done)] if hide_done else queue
st.sidebar.metric("Pending", len(queue[~queue["listing_id"].isin(done)]))
st.sidebar.metric("Reviewed", len(done))
if todo.empty:
    st.success("Queue is empty.")
    st.stop()

lid = st.sidebar.selectbox("Listing", todo["listing_id"].tolist())
r = todo.set_index("listing_id").loc[lid]

st.subheader(f"{lid} — {r['title']}")
st.caption(f"Year {r['year']} · {r['mileage_km']} km · reason sent to review: {r.get('reason', '')}")
cols = st.columns(4)
for i, f in enumerate(str(r["image_files"]).split(";")):
    p = Path(args.data_dir) / "images" / f
    if p.exists():
        cols[i % 4].image(str(p), width="stretch")

left, right = st.columns(2)
with left:
    st.markdown("**Model suggestion**")
    st.write(f"Predicted: **{names.get(r['pred_sku'], r['pred_sku'])}** "
             f"(confidence {r['match_confidence']:.2f})")
    top3 = ast.literal_eval(r["top3"]) if isinstance(r["top3"], str) else []
    st.table(pd.DataFrame([(names.get(s, s), p) for s, p in top3], columns=["SKU", "score"]))
    if pd.notna(r["pred_price_aed"]):
        st.write(f"Price: **{r['pred_price_aed']:,.0f} AED** "
                 f"(80% interval {r['pred_price_p10']:,.0f} – {r['pred_price_p90']:,.0f})")
    st.markdown("Reference photos of the suggested SKU:")
    crow = catalog[catalog["sku"] == r["pred_sku"]]
    if len(crow):
        cc = st.columns(3)
        for i, f in enumerate(crow.iloc[0]["catalog_images"].split(";")):
            cc[i % 3].image(str(Path(args.data_dir) / "catalog_images" / f), width="stretch")

with right:
    st.markdown("**Your decision**")
    options = list(names)
    default = options.index(r["pred_sku"]) if r["pred_sku"] in options else 0
    sku = st.selectbox("Correct SKU", options, index=default, format_func=lambda s: names[s])
    price = st.text_input("Fixed asking price (optional, AED)", value="")
    scope = st.radio("Apply to", ["This listing only", "All titles matching a pattern"])
    pattern = st.text_input("Title regex (pattern overrides only)", value="") if scope != "This listing only" else ""
    expires = st.date_input("Expires (leave as default to use the policy)", value=None)
    reason = st.text_input("Reason", value="")
    if st.button("Save decision", type="primary"):
        if scope != "This listing only" and not pattern:
            st.error("A pattern override needs a regex.")
        else:
            prev = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=OVERRIDE_COLS)
            row = {"override_id": f"OVR-{len(prev) + 1:05d}",
                   "listing_id": lid if scope == "This listing only" else "",
                   "title_pattern": pattern, "sku": sku, "price_aed": price.replace(",", ""),
                   "created_at": dt.date.today().isoformat(),
                   "expires_at": expires.isoformat() if expires else "",
                   "reviewer": reviewer, "reason": reason or "reviewed in queue"}
            pd.concat([prev, pd.DataFrame([row])], ignore_index=True)[OVERRIDE_COLS].to_csv(out_path, index=False)
            st.success(f"Saved {row['override_id']} to {out_path}")
            st.rerun()
