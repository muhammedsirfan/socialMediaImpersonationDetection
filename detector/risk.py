"""Transparent, rule-based impersonation risk score (0-100).

There is no labelled dataset of impersonation accounts to train a model on, so the
score is a weighted sum of explainable signals. Each signal adds a reason that is
shown to the user next to the score.

    Same face as your photo ........ +50   (distance below the model's threshold)
    Similar face ................... +25   (below the distance where 1% of strangers pass;
                                            on LFW the 0.79-0.84 ArcFace band holds ~1% of strangers)
    Found by reverse image search .. +25   (Google Lens found an exact copy of your photo)
    Name looks like your name ...... +25 / +15  (username or display name, fuzzy >= 85 / >= 70)
    One of your own accounts ....... score 0, labelled "Your account"
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
# Filler words impersonators add, removed only when they are a separate part of the
# handle (the.virat, kohli_fan) so real names like "stefan" or "theodore" survive.
FILLER = {"the", "real", "official", "its", "iam", "im", "fan", "fans", "fanpage", "page",
          "account", "backup", "private", "x"}
GLUED_SUFFIX = re.compile(r"(official|fanpage)$")  # unambiguous even without a separator


def normalise(text: str) -> str:
    """'_v1rat.kohli_official_18' -> 'viratkohli'"""
    tokens = [t for t in re.split(r"[\W_]+", text.lower()) if t]
    tokens = [t for t in tokens if t not in FILLER and not t.isdigit()]
    t = re.sub(r"\d+$", "", "".join(tokens))  # trailing numbers: kohli18
    t = GLUED_SUFFIX.sub("", t.translate(LEET))  # v1rat -> virat, kohliofficial -> kohli
    return re.sub(r"[^a-z]", "", t)


def name_similarity(handle: str, name: str) -> int:
    """0-100: how much a username looks like the person's name (handles leetspeak, dots, 'official')."""
    h, parts = normalise(handle), [normalise(p) for p in name.split() if p]
    if not h or not parts:
        return 0
    candidates = {"".join(parts), "".join(reversed(parts))}
    return int(max(fuzz.ratio(h, c) for c in candidates))


def score(*, distance, threshold, similar_limit=None, handle, name, found_by_image, is_own,
          display_name=None) -> tuple[int, str, list[str]]:
    if is_own:
        return 0, "own", ["One of your own accounts"]

    points, reasons = 0, []
    if distance is not None:
        if distance < threshold:
            points += 50
            reasons.append(f"Same face as your photo (distance {distance:.2f})")
        elif distance < (similar_limit if similar_limit is not None else threshold + 0.05):
            points += 25
            reasons.append(f"Similar face (distance {distance:.2f})")
        else:
            reasons.append(f"Different face (distance {distance:.2f})")
    if found_by_image:
        points += 25
        reasons.append("Uses an exact copy of your photo (reverse image search)")
    sim, what = name_similarity(handle, name), "Username"
    shown = name_similarity(display_name, name) if display_name else 0
    if shown > sim:
        sim, what = shown, "Profile name"
    if sim >= 85:
        points += 25
        reasons.append(f"{what} closely matches your name ({sim}%)")
    elif sim >= 70:
        points += 15
        reasons.append(f"{what} resembles your name ({sim}%)")

    points = min(points, 100)
    level = "high" if points >= 70 else "medium" if points >= 40 else "low"
    return points, level, reasons
