#!/usr/bin/env python3
"""Safe, generalizable query normalization for FTS5 and vector search."""
from __future__ import annotations

import re
import unicodedata

_DASHES_RE = re.compile(r"[\u2010-\u2015\u2212]")
_NOISY_PUNCT_RE = re.compile(r"[?!,;:\"`~@#$%^&*=|\\<>\[\]{}]+")


def normalize_unicode_ws(query: str) -> str:
    """Apply NFKC Unicode normalization, unify dashes/quotes, and collapse whitespace."""
    if not query:
        return ""
    s = unicodedata.normalize("NFKC", query)
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = _DASHES_RE.sub("-", s)
    return " ".join(s.split())


def normalize_for_vector(query: str) -> str:
    """Preserve case and technical operators (+, -, /, (), ') while stripping noisy punctuation."""
    s = normalize_unicode_ws(query)
    s = _NOISY_PUNCT_RE.sub(" ", s)
    s = re.sub(r"\.+$", "", s)
    return " ".join(s.split())


def normalize_for_fts(query: str) -> str:
    """Lowercase and normalize for FTS5 tokenization."""
    return normalize_unicode_ws(query).lower()
