"""Scoring: ANLS, exact match, output-script composition, bootstrap CIs.

No torch dependency, so analysis runs on a CPU-only machine.
"""
import re
from collections import Counter

import numpy as np


# ----------------------------------------------------------------------------
# ANLS (paper Sec. 3): 1 if the normalized prediction contains the normalized
# gold; otherwise 1 - normalized edit distance, set to 0 below 0.5.
# Normalization: lowercase, remove all spaces and newlines.
# ----------------------------------------------------------------------------
def _levenshtein(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = list(range(len(s1) + 1))
    for i2, c2 in enumerate(s2):
        new = [i2 + 1]
        for i1, c1 in enumerate(s1):
            new.append(distances[i1] if c1 == c2
                       else 1 + min(distances[i1], distances[i1 + 1], new[-1]))
        distances = new
    return distances[-1]


try:  # same result, much faster
    from Levenshtein import distance as _lev
except ImportError:  # pragma: no cover
    _lev = _levenshtein


def compute_anls(prediction, answer):
    pred = (prediction or "").lower().strip().replace("\n", " ").replace(" ", "")
    ans = (answer or "").lower().strip().replace("\n", " ").replace(" ", "")
    if ans in pred:
        return 1.0
    length = max(len(pred), len(ans))
    if length == 0:
        return 1.0
    score = 1.0 - _lev(pred, ans) / length
    return score if score >= 0.5 else 0.0


# ----------------------------------------------------------------------------
# Exact match: equal after lowercasing and removing whitespace and common
# punctuation (hyphens are kept).
# ----------------------------------------------------------------------------
_EXACT_STRIP = re.compile(r"[\s\.\,\"\'“”‘’。:;!?()]+")


def exact_norm(s):
    return _EXACT_STRIP.sub("", (s or "").lower())


def exact_match(prediction, answer):
    return exact_norm(prediction) == exact_norm(answer)


# ----------------------------------------------------------------------------
# Unicode scripts
# ----------------------------------------------------------------------------
SCRIPT_RANGES = [
    ("thai", [(0x0E00, 0x0E7F)]),
    ("devanagari", [(0x0900, 0x097F)]),
    ("cjk", [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF)]),
    ("arabic", [(0x0600, 0x06FF), (0x0750, 0x077F)]),
    ("latin", [(0x0041, 0x005A), (0x0061, 0x007A),
               (0x00C0, 0x00FF), (0x0100, 0x017F), (0x1E00, 0x1EFF)]),
    ("digit", [(0x0030, 0x0039)]),
]
TARGET_SCRIPT = {"th": "thai", "hi": "devanagari", "zh": "cjk", "en": "latin", "vi": "latin"}
LETTER_SCRIPTS = {"thai", "devanagari", "cjk", "arabic", "latin"}


def classify_char(c):
    if c.isspace():
        return "whitespace"
    cp = ord(c)
    for name, ranges in SCRIPT_RANGES:
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return name
    return "other"


def script_fraction(text, script):
    """Script composition used in the intervention tables: the fraction of an
    output's non-whitespace characters that belong to `script`
    (0 for an empty output)."""
    chars = [classify_char(c) for c in (text or "")]
    chars = [s for s in chars if s != "whitespace"]
    if not chars:
        return 0.0
    return sum(s == script for s in chars) / len(chars)


def letter_profile(text):
    """Counts over letters only (digits, punctuation and spaces excluded).
    Returns (n_letters, {script: fraction})."""
    counts = Counter()
    for c in text or "":
        s = classify_char(c)
        if s in LETTER_SCRIPTS:
            counts[s] += 1
    n = sum(counts.values())
    return n, {s: (counts[s] / n if n else 0.0) for s in LETTER_SCRIPTS}


def is_wrong_script(prediction, gold, lang):
    """Wrong-script failure (Table 1): the gold is written mainly in the target
    script, the prediction has letters, and most of them are in another
    script. Empty outputs, outputs without letters, and items whose gold is not
    mainly target-script are not classified (they stay in the denominator)."""
    tgt = TARGET_SCRIPT[lang]
    if not (prediction or "").strip():
        return False
    g_n, g_f = letter_profile(gold)
    if g_n == 0 or g_f[tgt] < 0.5:
        return False
    p_n, p_f = letter_profile(prediction)
    return p_n > 0 and p_f[tgt] < 0.5


# ----------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------
def bootstrap_ci(values, n_boot=10_000, seed=42, alpha=0.05):
    """Mean and percentile CI over items. For paired comparisons pass the
    per-item differences."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
