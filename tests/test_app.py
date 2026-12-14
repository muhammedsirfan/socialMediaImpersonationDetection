"""End-to-end scan flow with the network (search + scrapers) and face model faked."""
import io
import shutil
import time

import numpy as np
import pytest
from PIL import Image

import app as appmod
from detector import config, faces, probe, scanner, search


def _jpeg_bytes():
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch, tmp_path):
    # Private folders, so a scan running in the real app can't affect these tests (or vice versa).
    for attr in ("UPLOAD_DIR", "SCRAPED_DIR"):
        d = tmp_path / attr.lower()
        d.mkdir()
        monkeypatch.setattr(config, attr, d)
    # Fake search results: one Instagram profile from name search + one from image search.
    monkeypatch.setattr(search, "search_social_links", lambda name, platforms=None: [
        "https://www.instagram.com/virat.kohli/", "https://x.com/v1rat_kohli",
        "https://en.wikipedia.org/wiki/Virat_Kohli"])
    monkeypatch.setattr(search, "reverse_image_search", lambda path, h: [
        {"link": "https://www.instagram.com/vk.fanpage.18/", "title": "x", "source": "Instagram", "thumbnail": None},
        {"link": "https://news.example.com/article", "title": "News", "source": "news", "thumbnail": None}])

    monkeypatch.setattr(search, "linkedin_photos", lambda name: {})

    # Fake username probe: one private Instagram account with no visible picture.
    monkeypatch.setattr(probe, "find_instagram", lambda name, skip=frozenset(): (
        [{"url": "https://www.instagram.com/viratkohli_/", "handle": "viratkohli_",
          "display_name": "Virat Kohli"}], None))

    # Fake avatar download: copy a small image (none for the private account).
    sample = tmp_path / "avatar.jpg"
    sample.write_bytes(_jpeg_bytes())

    def fake_fetch(platform, url, photo_urls=()):
        if "viratkohli_" in url:
            return None
        dst = config.SCRAPED_DIR / f"test_{abs(hash(url))}.jpg"
        shutil.copy(sample, dst)
        return dst
    monkeypatch.setattr(scanner, "_fetch_avatar", fake_fetch)

    # Fake face model: the uploaded photo has one face; avatars are 'same face' except X.
    monkeypatch.setattr(faces, "embed", lambda path: [np.ones(4)])
    monkeypatch.setattr(faces, "threshold", lambda name=None: 0.6)
    monkeypatch.setattr(faces, "best_distance", lambda ref, path: 0.2)

    appmod._recent_scans.clear()
    yield appmod.app.test_client()
    # Let background scans finish while the fakes are still installed,
    # otherwise a leftover thread would hit the real network after teardown.
    for job in list(scanner._jobs.values()):
        _wait(job.id)


def _post(client, **extra):
    data = {"name": "Virat Kohli", "consent": "1", "platforms": ["Instagram", "Facebook", "LinkedIn", "X"],
            "image": (io.BytesIO(_jpeg_bytes()), "../../evil name.jpg"), **extra}
    return client.post("/scan", data=data, content_type="multipart/form-data")


def _wait(job_id):
    for _ in range(100):
        job = scanner.get_job(job_id)
        if job.status != "running":
            return job
        time.sleep(0.05)
    raise TimeoutError


def test_home(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Start a scan" in r.data and b"Scan now" in r.data


def test_full_scan_flow(client):
    r = _post(client, lens="1", own_accounts="https://instagram.com/Virat.Kohli")
    assert r.status_code == 302
    job_id = r.headers["Location"].rsplit("/", 1)[-1]
    job = _wait(job_id)
    assert job.status == "done", job.error

    by_handle = {x["handle"]: x for x in job.results}
    assert by_handle["virat.kohli"]["level"] == "own"            # user's own account
    assert by_handle["vk.fanpage.18"]["found_by_image"] is True
    assert by_handle["vk.fanpage.18"]["level"] == "high"          # same face + image hit
    assert by_handle["v1rat_kohli"]["score"] == 75                # face + look-alike name
    assert [p["link"] for p in job.image_pages] == ["https://news.example.com/article"]
    private = by_handle["viratkohli_"]                            # found only by the username probe
    assert private["distance"] is None and private["level"] == "low"
    assert "Found by checking likely usernames on Instagram" in private["reasons"]

    assert client.get(f"/scan/{job_id}/status").get_json()["status"] == "done"
    html = client.get(f"/scan/{job_id}").get_data(as_text=True)
    assert "Same name, but no face to compare" in html and "viratkohli_" in html
    assert "High risk" in html and "look like possible impersonation" in html and "Report impersonation to Instagram" in html
    # privacy: no photos left on disk
    assert not [f for f in config.UPLOAD_DIR.iterdir() ]
    assert not [f for f in config.SCRAPED_DIR.iterdir() ]


def test_consent_required(client):
    r = client.post("/scan", data={"name": "x", "image": (io.BytesIO(_jpeg_bytes()), "a.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 400 and b"confirm" in r.data


def test_bad_extension_rejected(client):
    r = client.post("/scan", data={"name": "x", "consent": "1", "image": (io.BytesIO(b"x"), "a.exe")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(config, "SCANS_PER_HOUR", 1)
    assert _post(client).status_code == 302
    r = _post(client)
    assert r.status_code == 400 and b"Limit" in r.data


def test_unknown_job_404(client):
    assert client.get("/scan/doesnotexist").status_code == 404


def test_no_face_in_upload(client, monkeypatch):
    monkeypatch.setattr(faces, "embed", lambda path: [])
    job = _wait(_post(client).headers["Location"].rsplit("/", 1)[-1])
    assert job.status == "error" and "No face" in job.error


def test_only_chosen_platforms_are_checked(client):
    job = _wait(_post(client, platforms=["X"]).headers["Location"].rsplit("/", 1)[-1])
    assert job.status == "done", job.error
    assert {r["platform"] for r in job.results} == {"X"}


def test_at_least_one_platform_required(client):
    r = _post(client, platforms=[])
    assert r.status_code == 400 and b"at least one platform" in r.data


def test_platform_with_nothing_found_says_so(client):
    job = _wait(_post(client, platforms=["Facebook"]).headers["Location"].rsplit("/", 1)[-1])
    assert job.status == "done", job.error
    assert "No Facebook profiles found for this name." in job.warnings
