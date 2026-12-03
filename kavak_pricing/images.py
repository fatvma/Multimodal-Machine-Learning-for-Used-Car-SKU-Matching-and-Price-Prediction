"""CLIP image embeddings with a content-addressed on-disk cache.

We use a pretrained open_clip ViT-B/32 as a frozen feature extractor: with
~350 labelled listings, fine-tuning would overfit; frozen embeddings plus a
linear model (and nearest-neighbour similarity) is the right capacity.

The cache key is the md5 of the file bytes, so a copy of data/ in another
folder (as the evaluators will use) reuses the cache, and a changed file is
re-embedded.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

# Zero-shot photo-type prompts: used to down-weight photos that carry no
# information about the trim (placeholders, dealer banners, interiors).
PHOTO_TYPES = {
    "exterior": "a photo of the exterior of a car",
    "wheel": "a close-up photo of a car wheel and tyre",
    "interior": "a photo of the interior of a car, dashboard and seats",
    "placeholder": "a placeholder graphic with the text image not available",
    "banner": "a dealer advertisement banner with a logo and text",
}
INFORMATIVE_TYPES = ("exterior", "wheel")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


class ImageEmbedder:
    def __init__(self, cache_path: str | Path, batch_size: int = 32, threads: int | None = None):
        self.cache_path = Path(cache_path)
        self.batch_size = batch_size
        self.threads = threads
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        if self.cache_path.exists():
            z = np.load(self.cache_path)
            self._cache = {k: z[k] for k in z.files}

    def _load_model(self):
        if self._model is None:
            import open_clip
            import torch

            torch.manual_seed(0)
            if self.threads:
                torch.set_num_threads(self.threads)
            model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
            model.eval()
            tokenizer = open_clip.get_tokenizer(MODEL_NAME)
            self._model, self._preprocess, self._tokenizer = model, preprocess, tokenizer
        return self._model

    def text_embeddings(self, prompts: list[str]) -> np.ndarray:
        key = "txt::" + hashlib.md5("||".join(prompts).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        import torch

        model = self._load_model()
        with torch.no_grad():
            e = model.encode_text(self._tokenizer(prompts)).float().numpy()
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        self._cache[key] = e
        self._save()
        return e

    def embed_files(self, paths: list[Path]) -> np.ndarray:
        """Return L2-normalised embeddings (n, d) for the given files, using the cache."""
        import torch
        from PIL import Image

        keys = [_md5(p) for p in paths]
        todo = [(k, p) for k, p in dict(zip(keys, paths)).items() if k not in self._cache]
        if todo:
            model = self._load_model()
            print(f"[images] embedding {len(todo)} new images with CLIP {MODEL_NAME} (CPU)...")
            for i in range(0, len(todo), self.batch_size):
                chunk = todo[i:i + self.batch_size]
                ims = []
                for _, p in chunk:
                    with Image.open(p) as im:
                        ims.append(self._preprocess(im.convert("RGB")))
                with torch.no_grad():
                    e = model.encode_image(torch.stack(ims)).float().numpy()
                e /= np.linalg.norm(e, axis=1, keepdims=True)
                for (k, _), v in zip(chunk, e):
                    self._cache[k] = v
                if (i // self.batch_size) % 10 == 0:
                    print(f"[images]   {min(i + self.batch_size, len(todo))}/{len(todo)}")
            self._save()
        return np.stack([self._cache[k] for k in keys])

    def _save(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_name(self.cache_path.stem + ".tmp.npz")
        np.savez(tmp, **self._cache)
        tmp.replace(self.cache_path)


def photo_type_probs(img_emb: np.ndarray, embedder: ImageEmbedder) -> np.ndarray:
    """Zero-shot probabilities over PHOTO_TYPES for each image (n, len(PHOTO_TYPES))."""
    txt = embedder.text_embeddings(list(PHOTO_TYPES.values()))
    logits = 100.0 * img_emb @ txt.T
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def informative_weight(type_probs: np.ndarray) -> np.ndarray:
    idx = [list(PHOTO_TYPES).index(t) for t in INFORMATIVE_TYPES]
    return type_probs[:, idx].sum(axis=1)
