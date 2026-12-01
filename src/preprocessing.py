"""
Module: src/preprocessing.py
Social-Aware Text Normalization, Teencode v2 Expansion & Train Data Auditing for ViHSD.
Supports both word-segmented models (PhoBERT via PyVi) and raw subword models (ViSoBERT / XLM-R).
"""

from __future__ import annotations

import csv
import html
import io
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None

LABELS = [0, 1, 2]
NAMES = ["CLEAN", "OFFENSIVE", "HATE"]

VIETNAMESE_WORD_CHARS = (
    r"a-zA-Z0-9_"
    r"àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệđìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆĐÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
)

VIETNAMESE_ALPHA_CHARS = (
    r"a-zA-Z"
    r"àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệđìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆĐÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
)

# Collapse >=3 consecutive identical alphabetic characters (e.g., "nguuuu" -> "ngu", "quáááá" -> "quá")
_ELONG_ALPHA_RE = re.compile(rf"([{VIETNAMESE_ALPHA_CHARS}])\1{{2,}}", flags=re.IGNORECASE)
# Also collapse accented Vietnamese vowel followed by >=2 unaccented repeats of the same base vowel (e.g., "gìiiii" -> "gì")
_VOWEL_REPEAT_PATTERNS = [
    (re.compile(r"([àáảãạăằắẳẵặâầấẩẫậ])a{2,}", flags=re.IGNORECASE), r"\1"),
    (re.compile(r"([èéẻẽẹêềếểễệ])e{2,}", flags=re.IGNORECASE), r"\1"),
    (re.compile(r"([ìíỉĩị])i{2,}", flags=re.IGNORECASE), r"\1"),
    (re.compile(r"([òóỏõọôồốổỗộơờớởỡợ])o{2,}", flags=re.IGNORECASE), r"\1"),
    (re.compile(r"([ùúủũụưừứửữự])u{2,}", flags=re.IGNORECASE), r"\1"),
    (re.compile(r"([ỳýỷỹỵ])y{2,}", flags=re.IGNORECASE), r"\1"),
]
# Collapse excessive punctuation repeats (e.g., "!!!!!" -> "!!", "?????" -> "??")
_ELONG_PUNCT_RE = re.compile(r"([!?.,])\1{2,}")


def load_vihsd_splits(zip_path: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, dev, test DataFrames from pinned ViHSD zip archive."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        df_train = pd.read_csv(io.BytesIO(zf.read("vihsd/train.csv")), keep_default_na=False)
        df_dev = pd.read_csv(io.BytesIO(zf.read("vihsd/dev.csv")), keep_default_na=False)
        df_test = pd.read_csv(io.BytesIO(zf.read("vihsd/test.csv")), keep_default_na=False)

    for df in (df_train, df_dev, df_test):
        df["free_text"] = df["free_text"].astype(str)
        df["label_id"] = df["label_id"].astype(int)
    return df_train, df_dev, df_test


def _text_key(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip()


def compute_unseen_mask(
    df_train: pd.DataFrame,
    df_dev: pd.DataFrame,
    df_test: pd.DataFrame,
) -> pd.Series:
    """
    Build boolean mask over df_test identifying rows whose NFC + whitespace-normalized
    text does NOT appear in train or dev (leakage-free Unseen Test subset: 5,796 rows).
    """
    train_keys = df_train["free_text"].map(_text_key)
    dev_keys = df_dev["free_text"].map(_text_key)
    test_keys = df_test["free_text"].map(_text_key)
    seen = set(train_keys) | set(dev_keys)
    return (~test_keys.isin(seen)) & (test_keys != "")


def audit_and_clean_train(
    df_train: pd.DataFrame,
    drop_empty: bool = True,
    resolve_conflicts: str = "none",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Audit and optionally clean training data (NEVER applied to dev/test).

    Args:
        df_train: Training DataFrame with 'free_text' and 'label_id'.
        drop_empty: Remove empty/whitespace-only rows (2 rows in ViHSD train).
        resolve_conflicts: One of:
            - 'none': keep all non-empty rows as-is.
            - 'drop_ambiguous': drop duplicate texts that have conflicting labels (131 texts).
            - 'majority': deduplicate exact texts; keep majority label, drop exact ties.
    Returns:
        (cleaned_df, audit_stats)
    """
    df = df_train.copy()
    raw_len = len(df)
    empty_mask = df["free_text"].str.strip() == ""
    n_empty = int(empty_mask.sum())

    if drop_empty:
        df = df[~empty_mask].reset_index(drop=True)

    text_to_labels: Dict[str, List[int]] = defaultdict(list)
    for t, y in zip(df["free_text"].str.strip(), df["label_id"]):
        text_to_labels[t].append(int(y))

    conflict_texts = {t for t, ys in text_to_labels.items() if len(set(ys)) > 1}
    n_conflict_texts = len(conflict_texts)
    n_conflict_rows = int(df["free_text"].str.strip().isin(conflict_texts).sum())

    if resolve_conflicts == "drop_ambiguous":
        df = df[~df["free_text"].str.strip().isin(conflict_texts)].reset_index(drop=True)
    elif resolve_conflicts == "majority":
        kept_rows = []
        seen_texts = set()
        for idx, row in df.iterrows():
            key = row["free_text"].strip()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            counts = Counter(text_to_labels[key]).most_common()
            # Keep only if unique majority exists (skip ties)
            if len(counts) == 1 or counts[0][1] > counts[1][1]:
                kept_rows.append({"free_text": row["free_text"], "label_id": counts[0][0]})
        df = pd.DataFrame(kept_rows)
    elif resolve_conflicts != "none":
        raise ValueError(f"Unknown resolve_conflicts mode: {resolve_conflicts}")

    stats = {
        "raw_rows": raw_len,
        "empty_rows_found": n_empty,
        "conflict_unique_texts": n_conflict_texts,
        "conflict_total_rows": n_conflict_rows,
        "final_rows": len(df),
    }
    return df, stats


def load_teencode_dict(filepath: str | Path) -> Dict[str, str]:
    """Load CSV teencode dictionary into lowercase {teencode: replacement} mapping."""
    mapping: Dict[str, str] = {}
    with open(filepath, mode="r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return mapping
        cols = [c.strip() for c in header]
        idx_k = cols.index("teencode") if "teencode" in cols else 0
        idx_v = cols.index("replacement") if "replacement" in cols else 1
        for row in reader:
            if len(row) > max(idx_k, idx_v):
                k = str(row[idx_k]).strip().lower()
                v = str(row[idx_v]).strip()
                if k and v:
                    mapping[k] = v
    return mapping


def build_teencode_replacer(teencode_dict: Dict[str, str]) -> Callable[[str], str]:
    """Compile Longest-Match-First regex replacer with Vietnamese-safe word boundaries."""
    if not teencode_dict:
        return lambda text: text

    sorted_keys = sorted(teencode_dict.keys(), key=len, reverse=True)
    escaped_keys = [re.escape(k) for k in sorted_keys]
    pattern_str = (
        rf"(?<![{VIETNAMESE_WORD_CHARS}])"
        rf"(" + "|".join(escaped_keys) + r")"
        rf"(?![{VIETNAMESE_WORD_CHARS}])"
    )
    pattern = re.compile(pattern_str, flags=re.IGNORECASE)
    lower_dict = {k.lower(): v for k, v in teencode_dict.items()}

    def _replace(match: re.Match) -> str:
        tok = match.group(0)
        return lower_dict.get(tok.lower(), tok)

    return lambda text: pattern.sub(_replace, text)


def normalize_elongation(text: str) -> str:
    """Normalize elongated characters (e.g., 'gìiiiiii' -> 'gì', 'nguuuu' -> 'ngu')."""
    for pat, repl in _VOWEL_REPEAT_PATTERNS:
        text = pat.sub(repl, text)
    text = _ELONG_ALPHA_RE.sub(r"\1", text)
    text = _ELONG_PUNCT_RE.sub(r"\1\1", text)
    return text


class SocialPreprocessor:
    """
    Unified Social-Aware Preprocessor for Vietnamese Hate Speech Detection.

    Pipeline:
      1. Unicode NFC normalization & HTML entity unescaping.
      2. Anonymization tag normalization (<person>, @user -> USER; <loc> -> LOCATION; URLs -> URL).
      3. Control character stripping (preserving emojis, negation, and profanity).
      4. Elongation normalization (optional).
      5. Teencode / Slang expansion via Longest-Match-First regex (optional).
      6. Whitespace normalization.
      7. Vietnamese word segmentation via PyVi (enabled for PhoBERT; disabled for ViSoBERT/XLM-R).
    """

    def __init__(
        self,
        teencode_path: Optional[str | Path] = None,
        normalize_elong: bool = True,
        use_pyvi: bool = True,
    ) -> None:
        self.teencode_dict: Dict[str, str] = (
            load_teencode_dict(teencode_path) if teencode_path is not None else {}
        )
        self._replacer = build_teencode_replacer(self.teencode_dict)
        self.normalize_elong = normalize_elong
        self.use_pyvi = use_pyvi

    def __call__(self, text: str) -> str:
        text = str(text)
        if not text.strip():
            return ""

        text = unicodedata.normalize("NFC", text)
        text = html.unescape(text)

        text = re.sub(r"<\s*person(?:\s+name)?\s*>", " USER ", text, flags=re.IGNORECASE)
        text = re.sub(r"<\s*loc\s*>", " LOCATION ", text, flags=re.IGNORECASE)
        text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
        text = re.sub(r"(?<!\w)@[\w.]+", " USER ", text)
        text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)

        text = "".join(" " if unicodedata.category(c) == "Cc" else c for c in text)

        if self.normalize_elong:
            text = normalize_elongation(text)

        if self.teencode_dict:
            text = self._replacer(text)

        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""

        if self.use_pyvi and ViTokenizer is not None:
            return ViTokenizer.tokenize(text)
        return text

    def transform(self, texts: Iterable[str]) -> List[str]:
        return [self(t) for t in texts]
