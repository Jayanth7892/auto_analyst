"""
grounding.py - PLAIN CODE. Checks LLM-written text against computed statistics.

Every number in the text must equal a number in the evidence, allowing only for
rounding and for K / M / lakh / crore style abbreviations. This proves a number was
computed, not that the sentence around it uses it correctly.
"""

import re

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_PERIOD = re.compile(r"\b(?:19|20)\d{2}-\d{2}(?:-\d{2})?\b")
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d[\d,]*\d|\d)(?:\.\d+)?")
_SCALES = [(r"\s?(?:k|thousand)\b", 1e3), (r"\s?(?:m|mn|million)\b", 1e6), (r"\s?lakhs?\b", 1e5),
           (r"\s?(?:cr|crores?)\b", 1e7), (r"\s?(?:b|bn|billion)\b", 1e9)]


def extract_numbers(text: str) -> list[tuple[float, float, str]]:
    """[(absolute value, rounding tolerance, text as shown)]. Signs are ignored."""
    text = str(text).translate(_DASHES).replace("\u202f", " ").replace("\u00a0", " ")
    text = _PERIOD.sub(lambda m: m.group()[:4], text)      # '2025-10' counts as the year 2025
    found = []
    for m in _NUMBER.finditer(text):
        raw = m.group().replace(",", "")
        after = text[m.end():m.end() + 10].lower()
        scale = next((s for pat, s in _SCALES if re.match(pat, after)), 1)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        found.append((abs(float(raw)) * scale, 0.5 * 10 ** -decimals * scale * 1.001, m.group()))
    return found


def find_ungrounded(text: str, evidence: str) -> list[str]:
    """Numbers in `text` that do not appear in `evidence`."""
    known = [v for v, _, _ in extract_numbers(evidence)]
    return [shown for value, tol, shown in extract_numbers(text)
            if not any(abs(value - k) <= tol for k in known)]


_RATIO_WORDS = [(re.compile(r"\b(?:doubl(?:ed|es|ing)|double the|twice)\b", re.I), 2),
                (re.compile(r"\b(?:tripl(?:ed|es|ing)|triple the|three times)\b", re.I), 3)]


def find_wrong_ratios(text: str) -> list[str]:
    """
    Words like 'doubled' or 'twice' that no two figures in the same text support.
    'More than doubled' needs a ratio of at least 2; otherwise within about 10% is accepted.
    """
    values = [v for v, _, _ in extract_numbers(text) if v]
    wrong = []
    for pattern, factor in _RATIO_WORDS:
        for m in pattern.finditer(text):
            before = text[max(0, m.start() - 12):m.start()].lower()
            low, high = (factor, factor * 1.5) if "more than" in before else (factor * 0.9, factor * 1.1)
            if not any(low <= a / b <= high for a in values for b in values):
                wrong.append(m.group())
    return wrong
