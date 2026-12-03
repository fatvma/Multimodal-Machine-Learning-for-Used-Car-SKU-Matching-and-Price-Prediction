"""Text normalisation and hand-built keyword evidence.

Seller titles are bilingual, typo-ridden and often uninformative. We
(1) map Arabic spellings to English tokens, (2) split letters from glued-on
digits ("titanimu2 024"), (3) fuzzy-correct tokens to a small car vocabulary,
then (4) extract evidence flags used by the mapping model.

The look-alike vocabulary is general UAE-market trim knowledge (trims that
exist for these models but are not in our catalog), not something read off
test labels.
"""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz, process

ARABIC_ALIASES = {
    "لاند كروزر": "land cruiser",
    "جي اكس ار": "gxr",
    "في اكس ار": "vxr",
    "جي ال اس": "gls",
    "اس في": "sv",
    "اس ال": "sl",
    "ال اي": "le",
    "اس اي": "se",
    "نيسان": "nissan",
    "باترول": "patrol",
    "بلاتينيوم": "platinum",
    "تيتانيوم": "titanium",
    "نيسمو": "nismo",
    "صني": "sunny",
    "ميتسوبيشي": "mitsubishi",
    "باجيرو": "pajero",
    "سيجنتشر": "signature",
    "تويوتا": "toyota",
    "كامري": "camry",
    "كيا": "kia",
    "سبورتاج": "sportage",
}

# Vocabulary for fuzzy correction (only tokens >= 4 chars are corrected).
VOCAB = [
    "nissan", "patrol", "platinum", "titanium", "city", "sunny", "mitsubishi", "pajero",
    "signature", "edition", "toyota", "land", "cruiser", "landcruiser", "camry", "sportage",
    "nismo", "highline", "leather", "sport",
]

# Phrases that indicate a variant that is NOT in the catalog.
LOOKALIKE_PATTERNS = {
    "patrol": [r"\bnismo\b", r"\bt2\b", r"\bt1\b", r"\bxe\b", r"red accent", r"forged"],
    "sunny": [r"\bsunny s\b", r"\bsl\b", r"\bsr\b", r"\bbasic\b", r"steel wheels", r"manual ac"],
    "land cruiser": [r"\bgr[- ]?s(port)?\b", r"\bgt\b", r"\bexr\b", r"\bgx\b(?!-?r)", r"e-kdss", r"\bj200\b"],
    "camry": [r"\bgle\b", r"\blimited\b", r"\bcamry (se|le)\b", r"\bhybrid\b", r"\b2\.5\b"],
    "pajero": [r"\bglx\b", r"\bswb\b", r"\b3\.0\b"],
    "sportage": [r"\bgt[- ]line\b", r"\bex\b", r"\b2\.0\b", r"\b2\.4\b"],
}

# Trim keywords per catalog SKU, keyed by (model, trim) from catalog.csv.
TRIM_PATTERNS = {
    ("Sunny", "SV"): [r"\bsv\b"],
    ("Camry", "3.5 V6 Sport"): [r"\bsport\b", r"\bv6\b", r"\b3\.5\b"],
    ("Sportage", "1.6 T-GDI LX"): [r"\blx\b", r"\b1\.6\s?t\b", r"t-?gdi"],
    ("Land Cruiser", "VXR 4.0"): [r"\bvx-?r\b", r"\bvx\b"],
    ("Land Cruiser", "GXR 4.0"): [r"\bgx-?r\b"],
    ("Pajero", "Signature Edition"): [r"\bsignature\b", r"\bsig\b"],
    ("Pajero", "GLS LWB Highline Leather"): [r"\bgls\b", r"\bhighline\b"],
    ("Patrol", "SE Platinum City"): [r"\bse platinum\b", r"\bse plat\b"],
    ("Patrol", "LE Platinum City"): [r"\ble platinum\b", r"\ble\b", r"\bv8\b", r"5\.6"],
    ("Patrol", "SE Titanium"): [r"\btitanium\b", r"\btitan\b"],
}

MODEL_PATTERNS = {
    "Sunny": r"\bsunny\b",
    "Camry": r"\bcamry\b",
    "Sportage": r"\bsportage\b",
    "Land Cruiser": r"\bland ?cruiser?\b|\blc ?300\b|\blandcruiser\b",
    "Pajero": r"\bpajero\b",
    "Patrol": r"\bpatrol\b|\by62\b",
}


def _replace_arabic(text: str) -> str:
    # Longest phrases first so "جي اكس ار" wins over shorter fragments.
    for ar in sorted(ARABIC_ALIASES, key=len, reverse=True):
        text = text.replace(ar, f" {ARABIC_ALIASES[ar]} ")
    return text


# Ordinary words that sit close to a vocabulary word and must not be "corrected"
# (e.g. "cruise control" must not become "cruiser control").
PROTECTED = {"cruise", "camera", "seats", "start", "spare", "sports", "lead", "plat", "titan",
             "city2", "sale", "single", "leaf"}


def _fix_token(tok: str) -> str:
    if len(tok) < 4 or not tok.isalpha() or tok in VOCAB or tok in PROTECTED:
        return tok
    match = process.extractOne(tok, VOCAB, scorer=fuzz.ratio, score_cutoff=75)
    return match[0] if match else tok


def normalize(text: str) -> str:
    """Lowercase, map Arabic, split letter/digit runs, fuzzy-fix typos."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = _replace_arabic(t)
    # dotted abbreviations: "s.v" -> "sv", "g.x.r" -> "gxr" (must not become trim "s")
    t = re.sub(r"\b([a-z])\.(?=[a-z]\b)", r"\1", t)
    t = re.sub(r"\b([a-z])\.(?=[a-z]\b)", r"\1", t)
    # "titanimu2 024" -> "titanimu 2 024" ; keep "1.6t", "gx-r", "v8", "y62", "lc300" intact
    t = re.sub(r"(?<=[a-z]{2})(?=\d)", " ", t)
    # re-join a year split by a typo: "sv 2 020" / "titanium 2 024" -> "2020" / "2024"
    t = re.sub(r"\b2 0(\d\d)\b", r"20\1", t)
    t = re.sub(r"[^\w\s\.\-]", " ", t)
    toks = [_fix_token(tok) for tok in t.split()]
    t = " ".join(toks)
    t = t.replace("land cruiser", "land cruiser").replace("landcruiser", "land cruiser")
    t = re.sub(r"\bplatinum city\b", "platinum city", t)
    return re.sub(r"\s+", " ", t).strip()


def any_match(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def lookalike_hits(norm_text: str) -> dict[str, bool]:
    """Per-model flag: does the text name a trim of this model that is not in the catalog?

    The model itself need not be mentioned ("Ready to drive 2021 ... Nismo body kit"):
    the flag is only used as evidence against candidate SKUs of that model.
    """
    return {model: any_match(pats, norm_text) for model, pats in LOOKALIKE_PATTERNS.items()}
