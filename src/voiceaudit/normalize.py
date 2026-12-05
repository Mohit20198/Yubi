"""Text normalization for voice transcripts (homoglyphs, zero-width, digit-words)."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

# Zero-width and invisible formatting characters
_ZERO_WIDTH_RE = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u180e]"
)

# Common Cyrillic / Greek / confusable homoglyphs mapped to ASCII equivalents
_HOMOGLYPH_MAP: Dict[str, str] = {
    # Cyrillic lowercase
    "а": "a", "е": "e", "ё": "e", "і": "i", "ї": "i", "ј": "j",
    "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "ԁ": "d", "ɡ": "g", "ӏ": "l", "ԝ": "w", "ѵ": "v",
    # Cyrillic uppercase
    "А": "A", "В": "B", "Е": "E", "Ё": "E", "І": "I", "Ј": "J",
    "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C",
    "Т": "T", "У": "Y", "Х": "X", "Ѕ": "S",
    # Greek lookalikes
    "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v",
    "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I",
    "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
    "Χ": "X",
    # Common typographic dashes/spaces
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2212": "-", "\u00a0": " ",
}
_HOMOGLYPH_TRANS = str.maketrans(_HOMOGLYPH_MAP)

_MULTISPACE_RE = re.compile(r"\s+")

# Unambiguous digit words (English + Hinglish)
_UNAMBIGUOUS_DIGIT_WORDS: Dict[str, str] = {
    "zero": "0",
    "shunya": "0",
    "shoonya": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "chaar": "4",
    "char": "4",
    "five": "5",
    "paanch": "5",
    "panch": "5",
    "six": "6",
    "chhe": "6",
    "chhah": "6",
    "che": "6",
    "seven": "7",
    "saat": "7",
    "sat": "7",
    "eight": "8",
    "aath": "8",
    "ath": "8",
    "nine": "9",
    "nau": "9",
}

# Ambiguous words that are valid English words ("do", "no", "oh", "o")
# Only treated as digits inside a sequence containing >=2 unambiguous digit tokens.
_AMBIGUOUS_DIGIT_WORDS: Dict[str, str] = {
    "oh": "0",
    "o": "0",
    "do": "2",
    "no": "9",
}

_ALL_DIGIT_WORDS: Dict[str, str] = {
    **_UNAMBIGUOUS_DIGIT_WORDS,
    **_AMBIGUOUS_DIGIT_WORDS,
}

# Tokenize into word/digit tokens or separator chunks
_TOKEN_SPLIT_RE = re.compile(r"([a-z0-9]+|[^a-z0-9]+)")
_DIGIT_SEP_RE = re.compile(r"(?<=\d)[\s\-\._]+(?=\d)")
_MULTIPLIER_WORDS: Dict[str, int] = {"double": 2, "triple": 3}


def strip_invisible_and_homoglyphs(text: str) -> str:
    """Strip zero-width characters, normalize NFKC, and fold homoglyphs."""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    # Remove any remaining Unicode format characters (category Cf)
    cleaned = "".join(
        ch for ch in cleaned if unicodedata.category(ch) != "Cf"
    )
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.translate(_HOMOGLYPH_TRANS)
    return cleaned


def normalize_text(text: str) -> str:
    """Standard normalized lowercase text for deterministic rules and Tier 2."""
    cleaned = strip_invisible_and_homoglyphs(text)
    cleaned = cleaned.lower()
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_digits_view(text: str) -> str:
    """
    Produce a digit-canonical view of normalized text:
    - Converts sequences of English/Hinglish digit-words into digits.
    - Collapses spaces/hyphens/dots/underscores between adjacent digits.
    Preserves non-digit context words so reference prefixes remain detectable.
    """
    norm = normalize_text(text)
    if not norm:
        return ""

    parts = _TOKEN_SPLIT_RE.findall(norm)

    # Expand "double <digit_or_word>" / "triple <digit_or_word>" into repeated tokens
    expanded_parts: List[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok in _MULTIPLIER_WORDS:
            mult = _MULTIPLIER_WORDS[tok]
            # Look ahead past a single whitespace separator
            j = i + 1
            while j < len(parts) and re.fullmatch(r"[\s,\-\.]+", parts[j]):
                j += 1
            if j < len(parts):
                nxt = parts[j]
                if nxt in _ALL_DIGIT_WORDS or (nxt.isdigit() and len(nxt) == 1):
                    for k in range(mult):
                        if k > 0:
                            expanded_parts.append(" ")
                        expanded_parts.append(nxt)
                    i = j + 1
                    continue
        expanded_parts.append(tok)
        i += 1
    parts = expanded_parts

    # Identify token indices that are digits or digit words
    # A run is contiguous across whitespace/hyphen/comma/dot separators.
    is_sep = [bool(re.fullmatch(r"[\s,\-\.]+", p)) for p in parts]

    def token_kind(p: str) -> str:
        if p.isdigit():
            return "digit"
        if p in _UNAMBIGUOUS_DIGIT_WORDS:
            return "unambig"
        if p in _AMBIGUOUS_DIGIT_WORDS:
            return "ambig"
        return "other"

    kinds = [token_kind(p) for p in parts]

    # Group contiguous runs of digit / unambig / ambig separated only by simple separators
    runs: List[List[int]] = []
    current_run: List[int] = []
    for idx, p in enumerate(parts):
        if kinds[idx] in ("digit", "unambig", "ambig"):
            current_run.append(idx)
        elif is_sep[idx] and current_run:
            continue
        else:
            if current_run:
                runs.append(current_run)
                current_run = []
    if current_run:
        runs.append(current_run)

    out_parts = list(parts)
    for run in runs:
        # Count total digit-equivalent characters and unambiguous tokens
        unambig_or_digit = sum(
            1 for idx in run if kinds[idx] in ("digit", "unambig")
        )
        total_digits_if_converted = sum(
            len(parts[idx]) if kinds[idx] == "digit" else 1 for idx in run
        )
        # Convert digit-words only if part of a sequence of >= 3 digits/digit-words
        # and at least 2 unambiguous digit/word tokens (prevents "do not", "no one", etc.)
        if total_digits_if_converted >= 3 and unambig_or_digit >= 2:
            for idx in run:
                if kinds[idx] in ("unambig", "ambig"):
                    out_parts[idx] = _ALL_DIGIT_WORDS[parts[idx]]

    joined = "".join(out_parts)
    # Collapse spaces/hyphens/dots/underscores strictly between digits
    collapsed = _DIGIT_SEP_RE.sub("", joined)
    return _MULTISPACE_RE.sub(" ", collapsed).strip()


def luhn_valid(digits: str) -> bool:
    """Return True if the numeric string passes the Luhn check."""
    if not digits.isdigit() or len(digits) < 13:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for i, ch in enumerate(reverse_digits):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def split_normalized_views(text: str) -> Tuple[str, str]:
    """Return (normalize_text, normalize_digits_view)."""
    return normalize_text(text), normalize_digits_view(text)
