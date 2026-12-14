from detector import probe, risk


def test_candidate_handles():
    handles = probe.candidate_handles("Jane Doe", limit=6)
    assert handles == ["janedoe", "janedoe_", "jane.doe", "jane_doe", "_janedoe", "doejane"]
    assert probe.candidate_handles("Madonna", limit=6) == []      # one word is too generic


def test_trailing_underscore_handle_matches_name():
    assert risk.name_similarity("janedoe_", "Jane Doe") >= 85


def test_read_page():
    exists = probe.read_page("JANE DOE (@janedoe_) • Instagram photos and videos",
                             "https://www.instagram.com/janedoe_/")
    assert exists == {"state": "exists", "display_name": "JANE DOE"}
    assert probe.read_page("Profile isn't available • Instagram",
                           "https://www.instagram.com/x/")["state"] == "missing"
    assert probe.read_page("Instagram", "https://www.instagram.com/accounts/login/?next=x")["state"] == "unknown"
    assert probe.read_page("Instagram", "https://www.instagram.com/janedoe/")["state"] == "unknown"


def test_display_name_counts_as_name_signal():
    pts, _, reasons = risk.score(distance=None, threshold=0.79, handle="xyz123", name="Jane Doe",
                                 found_by_image=False, is_own=False, display_name="Jane Doe")
    assert pts == 25 and reasons == ["Profile name closely matches your name (100%)"]
