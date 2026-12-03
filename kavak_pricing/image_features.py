"""Listing-level image features built from cached CLIP embeddings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import Dataset
from .images import ImageEmbedder, informative_weight, photo_type_probs, PHOTO_TYPES


def embed_dataset(ds: Dataset, cache_path: str | Path) -> dict:
    """Embed every listing photo and catalog photo.

    Returns a dict with
      'listing_emb': {listing_id: (d,) weighted-mean embedding, L2-normalised}
      'listing_imgs': {listing_id: (k, d) per-photo embeddings (informative photos only)}
      'catalog_emb': {sku: (m, d)}
      'photo_types': DataFrame of per-photo zero-shot type probabilities (for data-issue reporting)
    """
    emb = ImageEmbedder(cache_path)
    frames = [ds.train, ds.unlabeled, ds.test]
    rows = []
    for df in frames:
        for lid, files in zip(df["listing_id"], df["image_list"]):
            for f in files:
                p = ds.image_dir / f
                if p.exists():
                    rows.append((lid, f, p))
    E = emb.embed_files([r[2] for r in rows])
    types = photo_type_probs(E, emb)
    w = informative_weight(types)

    photo_df = pd.DataFrame(types, columns=list(PHOTO_TYPES))
    photo_df.insert(0, "file", [r[1] for r in rows])
    photo_df.insert(0, "listing_id", [r[0] for r in rows])
    photo_df["informative_w"] = w

    listing_emb, listing_imgs = {}, {}
    for lid, idx in photo_df.groupby("listing_id").indices.items():
        ww = w[idx]
        keep = ww >= 0.5
        if not keep.any():
            # Only placeholders / banners / interiors: no visual evidence about the trim.
            # Leave the listing without image features rather than let placeholder
            # embeddings make unrelated listings look alike.
            continue
        v = (E[idx][keep] * ww[keep, None]).sum(0)
        listing_emb[lid] = v / (np.linalg.norm(v) + 1e-12)
        listing_imgs[lid] = E[idx][keep]

    cat_rows = [(sku, ds.catalog_image_dir / f) for sku, files in zip(ds.catalog["sku"], ds.catalog["image_list"])
                for f in files if (ds.catalog_image_dir / f).exists()]
    CE = emb.embed_files([p for _, p in cat_rows])
    catalog_emb = {}
    for sku in ds.catalog["sku"]:
        idx = [i for i, (s, _) in enumerate(cat_rows) if s == sku]
        catalog_emb[sku] = CE[idx] if idx else np.zeros((0, E.shape[1]))
    return {"listing_emb": listing_emb, "listing_imgs": listing_imgs,
            "catalog_emb": catalog_emb, "photo_types": photo_df, "dim": E.shape[1]}


def listing_matrix(ids: pd.Series, img: dict) -> np.ndarray:
    d = img["dim"]
    return np.stack([img["listing_emb"].get(i, np.zeros(d)) for i in ids])
