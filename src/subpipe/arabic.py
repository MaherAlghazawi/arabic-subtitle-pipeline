"""Arabic text utilities: diacritics, normalization, punctuation and RTL marks."""

from __future__ import annotations

import re
import unicodedata

RLM = "‏"
# Harakat, tanwin, shadda, sukun, Quranic marks, superscript alef, tatweel
_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_BIDI_MARKS = re.compile(r"[‎‏‪-‮⁦-⁩]")
_ARABIC_LETTER = re.compile(r"[ء-يٮ-ۓۺ-ۿ]")
_PUNCT = re.compile(r"[^\w\s]|_")


def has_arabic(text: str) -> bool:
    return bool(_ARABIC_LETTER.search(text))


def strip_diacritics(text: str) -> str:
    return _DIACRITICS.sub("", text)


def visible_length(text: str) -> int:
    """Characters a viewer reads: diacritics and bidi control marks do not count."""
    text = _BIDI_MARKS.sub("", strip_diacritics(unicodedata.normalize("NFC", text)))
    return len(text)


def normalize_arabic(text: str) -> str:
    """Normalization for Arabic WER: diacritics, alef forms, ya/alef maqsura,
    ta marbuta/ha, punctuation and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = _BIDI_MARKS.sub("", strip_diacritics(text))
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def arabic_punctuation(text: str) -> str:
    """Use Arabic comma, semicolon and question mark in Arabic text.

    Commas between digits (1,000) are left alone.
    """
    if not has_arabic(text):
        return text
    text = re.sub(r"(?<!\d),|,(?!\d)", "،", text)
    return text.replace(";", "؛").replace("?", "؟")


def add_rlm(line: str) -> str:
    """Prefix a right-to-left mark so leading/trailing punctuation renders on the
    correct side in players that apply the Unicode bidi algorithm per line."""
    if not line or line.startswith(RLM):
        return line
    return RLM + line
