"""Runs a scan as a background job and reports progress.

Pipeline:  name search (+ optional reverse image search of exact photo copies)
        -> likely Instagram usernames opened directly (Google misses many profiles)
        -> candidate profiles per platform
        -> profile picture: quick HTTP og:image, else Selenium scraper   (parallel)
        -> face distance to your photo -> risk score
"""
from __future__ import annotations

import base64
import hashlib
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import requests

from . import config, faces, probe, risk, search
from .scrapers import (
    download_facebook_profile_pic,
    download_instagram_profile_pic,
    download_linkedin_profile_pic,
    download_twitter_profile_pic,
)
from .scrapers.browser import download_image, quick_avatar

SCRAPERS = {
    "Instagram": download_instagram_profile_pic,
    "Facebook": download_facebook_profile_pic,
    "LinkedIn": download_linkedin_profile_pic,
    "X": download_twitter_profile_pic,
}


NO_PICTURE = {
    "LinkedIn": "LinkedIn hides profile photos from logged-out visitors, so the face was not compared",
    "Instagram": "No profile picture visible (private account, no photo, or login wall)",
}


def available_platforms() -> list[str]:
    """Platforms switched on in ENABLED_PLATFORMS, in display order."""
    on = set(config.ENABLED_PLATFORMS)
    return [p for p in search.PLATFORM_SITES if p.lower() in on or (p == "X" and "twitter" in on)]


@dataclass
class Job:
    id: str
    name: str
    status: str = "running"            # running | done | error
    stage: str = "Starting…"
    step: str = "face"                 # face | name | image | profiles | done
    use_lens: bool = False
    platforms: list = field(default_factory=list)
    done: int = 0
    total: int = 0
    error: str | None = None
    warnings: list = field(default_factory=list)
    results: list = field(default_factory=list)
    image_pages: list = field(default_factory=list)   # non-profile pages using the photo
    photo_copies: int | None = None                   # exact copies found; None = not searched
    other_links: list = field(default_factory=list)
    upload_b64: str | None = None
    threshold: float = 0.0
    similar_limit: float = 0.0
    model: str = ""
    seconds: float = 0.0
    created: float = field(default_factory=time.time)

    def public(self) -> dict:
        return {"status": self.status, "stage": self.stage, "done": self.done,
                "total": self.total, "error": self.error,
                "step": self.step, "use_lens": self.use_lens}


_jobs: dict[str, Job] = {}
_jobs_lock = threading.Lock()


def get_job(job_id: str) -> Job | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def start_scan(name: str, upload_path: Path, own_accounts: list[str], use_lens: bool,
               platforms: list[str]) -> Job:
    job = Job(id=uuid.uuid4().hex, name=name, use_lens=use_lens, platforms=platforms)
    with _jobs_lock:
        cutoff = time.time() - 3600  # forget jobs older than an hour
        for k in [k for k, j in _jobs.items() if j.created < cutoff]:
            del _jobs[k]
        _jobs[job.id] = job
    threading.Thread(target=_run, args=(job, upload_path, own_accounts, use_lens), daemon=True).start()
    return job


def _fetch_avatar(platform: str, url: str, photo_urls: list[str] = ()) -> Path | None:
    dest = config.SCRAPED_DIR / f"{platform.lower()}_{uuid.uuid4().hex}.jpg"
    for photo in photo_urls:  # already known from Google Images: no browser needed
        if download_image(photo, dest):
            return dest
    return quick_avatar(url, dest) or SCRAPERS[platform](url)


def _check(job: Job, cand: dict, ref_embeddings, own: set[str]) -> dict:
    url, platform = cand["url"], cand["platform"]
    item = {**{k: v for k, v in cand.items() if k != "photo_urls"}, "handle": search.handle_of(url), "image_b64": None, "distance": None,
            "note": None}
    img = None
    try:
        img = _fetch_avatar(platform, url, cand.get("photo_urls", []))
        if img and img.exists():
            item["image_b64"] = base64.b64encode(img.read_bytes()).decode()
            item["distance"] = faces.best_distance(ref_embeddings, img)
            if item["distance"] is None:
                item["note"] = "No face in this profile picture"
        else:
            item["note"] = NO_PICTURE.get(platform, "Could not fetch the profile picture (site blocked or login wall)")
    except Exception as e:  # one broken profile must not kill the scan
        item["note"] = f"Error: {e.__class__.__name__}"
    finally:
        if img:
            Path(img).unlink(missing_ok=True)

    item["score"], item["level"], item["reasons"] = risk.score(
        distance=item["distance"], threshold=job.threshold, similar_limit=job.similar_limit, handle=item["handle"], name=job.name,
        found_by_image=cand["found_by_image"], is_own=url in own,
        display_name=cand.get("display_name"))
    if cand.get("found_by_probe"):
        item["reasons"].append("Found by checking likely usernames on Instagram")
    return item


def _run(job: Job, upload_path: Path, own_accounts: list[str], use_lens: bool):
    t0 = time.time()
    try:
        job.upload_b64 = base64.b64encode(upload_path.read_bytes()).decode()
        job.model, job.threshold = config.FACE_MODEL, faces.threshold()
        job.similar_limit = faces.similar_limit()

        job.stage = "Reading the face in your photo…"
        ref = faces.embed(upload_path)
        if not ref:
            raise ValueError("No face found in your photo. Use a clear, front-facing picture.")

        job.step, job.stage = "name", "Searching Google for profiles with your name…"
        found: dict[str, None] = {}
        for platform in job.platforms:
            try:
                found.update(dict.fromkeys(search.search_social_links(job.name, [platform])))
            except (search.SearchError, requests.RequestException) as e:
                job.warnings.append(f"{platform} search failed: {e}")
        links = list(found)

        probed = []
        if "Instagram" in job.platforms and config.PROBE_HANDLES > 0:
            job.stage = "Checking likely Instagram usernames…"
            probed, warning = probe.find_instagram(job.name, skip=set(search.filter_instagram(links)))
            if warning:
                job.warnings.append(warning)

        lens_links = []
        if use_lens:
            job.step, job.stage = "image", "Reverse image search (Google Lens)…"
            try:
                image_hash = hashlib.sha256(upload_path.read_bytes()).hexdigest()
                matches = search.reverse_image_search(upload_path, image_hash)
                lens_links = [m["link"] for m in matches]
                job.photo_copies = len(matches)
                job.image_pages = [m for m in matches if not search.canonical_profile(m["link"])][:10]
            except search.SearchError as e:
                job.warnings.append(str(e))

        own = {c[1] for c in (search.canonical_profile(u) for u in own_accounts) if c}
        candidates: dict[str, dict] = {}
        cap = config.MAX_PROFILES_PER_PLATFORM
        for platform, fn in search.FILTERS.items():
            if platform not in job.platforms:
                continue
            by_image = fn(lens_links)[:cap]
            by_probe = [p for p in probed if platform == "Instagram"]
            # Name matches get their own cap, so image matches never push them out.
            by_name = list(dict.fromkeys([p["url"] for p in by_probe] + fn(links)))[:cap]
            for url in by_image + by_name:
                c = candidates.setdefault(url, {"url": url, "platform": platform,
                                                "found_by_name": False, "found_by_image": False})
                c["found_by_name"] |= url in by_name
                c["found_by_image"] |= url in by_image
            for p in by_probe:
                if p["url"] in candidates:
                    candidates[p["url"]].update(found_by_probe=True, display_name=p["display_name"])
        if "LinkedIn" in job.platforms:
            job.stage = "Looking up LinkedIn photos…"
            try:
                photos = search.linkedin_photos(job.name)
            except (search.SearchError, requests.RequestException) as e:
                photos = {}
                job.warnings.append(f"LinkedIn photo search failed ({e.__class__.__name__}).")
            for url, urls in photos.items():
                # Google Images can know profiles the web search missed.
                if url not in candidates and risk.name_similarity(search.handle_of(url), job.name) >= 70:
                    candidates[url] = {"url": url, "platform": "LinkedIn",
                                       "found_by_name": True, "found_by_image": False}
                if url in candidates:
                    candidates[url]["photo_urls"] = urls
        todo = list(candidates.values())
        for platform in job.platforms:  # say so, or a missing platform looks like a bug
            if not any(c["platform"] == platform for c in todo):
                job.warnings.append(f"No {platform} profiles found for this name.")

        job.other_links = search.other_links(links)[:10]
        job.total = len(todo)
        job.step, job.stage = "profiles", f"Checking {job.total} profiles…"
        with ThreadPoolExecutor(max_workers=config.MAX_BROWSERS) as pool:
            futures = [pool.submit(_check, job, c, ref, own) for c in todo]
            for f in as_completed(futures):
                job.results.append(f.result())
                job.done += 1
                job.stage = f"Checked {job.done} of {job.total} profiles…"

        job.results.sort(key=lambda r: (-r["score"], r["platform"]))
        status = "done"
    except Exception as e:
        status, job.error = "error", str(e)
    # Delete the photo BEFORE publishing the final status, so "done" means "nothing left on disk".
    upload_path.unlink(missing_ok=True)
    job.seconds = round(time.time() - t0, 1)
    job.stage = "Done" if status == "done" else "Failed"
    job.step = "done"
    job.status = status
