import pytest

from detector import risk


@pytest.mark.parametrize("handle,expected", [
    ("virat.kohli", "viratkohli"),
    ("_v1rat.kohli_official_18", "viratkohli"),
    ("the.virat.kohli", "viratkohli"),
    ("viratkohli.fanpage", "viratkohli"),
    ("stefan", "stefan"),          # 'fan' inside a real name is kept
    ("theodore", "theodore"),      # 'the' prefix kept when it's part of the name
])
def test_normalise(handle, expected):
    assert risk.normalise(handle) == expected


def test_name_similarity():
    assert risk.name_similarity("v1rat_kohli.official", "Virat Kohli") == 100
    assert risk.name_similarity("kohli.virat", "Virat Kohli") == 100
    assert risk.name_similarity("cristiano", "Virat Kohli") < 50


def score(**kw):
    base = dict(distance=None, threshold=0.6, handle="someone", name="Virat Kohli",
                found_by_image=False, is_own=False)
    return risk.score(**{**base, **kw})


def test_face_match_plus_lookalike_name_is_high():
    points, level, reasons = score(distance=0.3, handle="virat.kohli_0fficial")
    assert (points, level) == (75, "high")
    assert any("Same face" in r for r in reasons)


def test_all_signals_capped_at_100():
    assert score(distance=0.3, handle="viratkohli", found_by_image=True)[0] == 100


def test_similar_face_band_uses_limit():
    assert score(distance=0.65, similar_limit=0.7)[:2] == (25, "low")
    assert score(distance=0.75, similar_limit=0.7)[:2] == (0, "low")      # beyond the band


def test_arcface_limits_from_benchmark():
    from detector import faces
    assert faces.DEFAULT_THRESHOLDS["arcface"] < faces.SIMILAR_LIMITS["arcface"]


def test_different_face_and_name_is_zero():
    assert score(distance=1.2, handle="randomuser")[:2] == (0, "low")


def test_own_account_never_flagged():
    assert score(distance=0.1, handle="viratkohli", found_by_image=True, is_own=True)[:2] == (0, "own")
