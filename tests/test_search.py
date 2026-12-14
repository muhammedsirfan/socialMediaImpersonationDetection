from detector import search

LINKS = [
    "https://www.instagram.com/virat.kohli/",
    "https://www.instagram.com/p/ABC123/",
    "https://www.instagram.com/virat.kohli/reels/",
    "https://www.facebook.com/virat.kohli",
    "https://www.facebook.com/groups/12345",
    "https://in.linkedin.com/in/virat-kohli-123?trk=abc",
    "https://www.linkedin.com/company/foo",
    "https://twitter.com/imVkohli",
    "https://x.com/imVkohli/status/1",
    "https://en.wikipedia.org/wiki/Virat_Kohli",
]


def test_instagram():
    assert search.filter_instagram(LINKS) == ["https://www.instagram.com/virat.kohli/"]


def test_facebook():
    assert search.filter_facebook(LINKS) == ["https://www.facebook.com/virat.kohli/"]


def test_linkedin():
    assert search.filter_linkedin(LINKS) == ["https://www.linkedin.com/in/virat-kohli-123/"]


def test_twitter_normalised_to_x_lowercase():
    assert search.filter_twitter(LINKS) == ["https://x.com/imvkohli"]


def test_other_links():
    assert search.other_links(LINKS) == ["https://en.wikipedia.org/wiki/Virat_Kohli"]


def test_canonical_profile_matches_different_spellings():
    assert search.canonical_profile("https://instagram.com/Virat.Kohli") == \
        ("Instagram", "https://www.instagram.com/virat.kohli/")
    assert search.canonical_profile("https://twitter.com/imVkohli/") == ("X", "https://x.com/imvkohli")
    assert search.canonical_profile("https://example.com/me") is None


def test_one_simple_query_per_platform():
    assert search.build_query("Jane Doe", "LinkedIn") == '"Jane Doe" site:linkedin.com/in'
    assert search.build_query(" Jane Doe ", "X") == '"Jane Doe" site:x.com'


def _fake_google(monkeypatch, state, links):
    asked, saved = [], []
    monkeypatch.setattr(search.cache, "get", lambda *a: None)
    monkeypatch.setattr(search.cache, "put", lambda *a: saved.append(a))
    monkeypatch.setattr(search, "_get", lambda params: asked.append(params["q"]) or {
        "search_information": {"organic_results_state": state},
        "organic_results": [{"link": u} for u in links]})
    return asked, saved


def test_searches_only_chosen_platforms(monkeypatch):
    asked, _ = _fake_google(monkeypatch, "Results for exact spelling", ["https://x.com/janedoe"])
    assert search.search_social_links("Jane Doe", ["LinkedIn", "X"]) == ["https://x.com/janedoe"]
    assert asked == ['"Jane Doe" site:linkedin.com/in', '"Jane Doe" site:x.com']


def test_autocorrected_results_are_dropped_and_not_cached(monkeypatch):
    _, saved = _fake_google(monkeypatch, "Empty showing fixed spelling results", ["https://x.com/jane_dee"])
    assert search.search_social_links("Jane Doe", ["X"]) == []
    assert saved == []


def test_lens_upload_is_jpeg_under_500kb(tmp_path):
    import numpy as np
    from PIL import Image

    big = tmp_path / "big.png"
    Image.fromarray(np.random.randint(0, 255, (3000, 3000, 3), dtype=np.uint8)).save(big)
    data = search._jpeg_under_500kb(big)
    assert data[:2] == b"\xff\xd8" and len(data) < 500_000


def test_linkedin_photos_keeps_only_profile_avatars(monkeypatch):
    results = [
        {"link": "https://in.linkedin.com/in/jane-doe", "original": "https://media.example/profile-displayphoto-x",
         "thumbnail": "https://thumb.example/1"},
        {"link": "https://in.linkedin.com/in/jane-doe-2", "original": "https://media.example/company-banner"},
        {"link": "https://www.linkedin.com/posts/jane", "original": "https://media.example/profile-displayphoto-y"},
    ]
    monkeypatch.setattr(search.cache, "get", lambda *a: None)
    monkeypatch.setattr(search.cache, "put", lambda *a: None)
    monkeypatch.setattr(search, "_get", lambda params: {"images_results": results})
    assert search.linkedin_photos("Jane Doe") == {"https://www.linkedin.com/in/jane-doe/": [
        "https://media.example/profile-displayphoto-x", "https://thumb.example/1"]}
