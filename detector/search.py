"""Find candidate social media profiles via SerpAPI.

- Name search: one plain Google query per platform ('"Full Name" site:...'). A single
  combined query with many ORs often came back completely empty.
- Reverse image search: Google Lens "exact matches" via SerpAPI's Image API (upload
  is free, the Lens query costs one search). Finds pages that reuse your actual photo
  under any name. Lens "visual matches" are only look-alike people, so they are not used.
Results are cached on disk for 24 h to save the free 250-searches/month quota.
"""
from __future__ import annotations

import io
from urllib.parse import urlparse

import requests
from PIL import Image, ImageOps

from . import cache, config

PLATFORM_SITES = {
    "Instagram": "instagram.com",
    "Facebook": "facebook.com",
    "LinkedIn": "linkedin.com/in",
    "X": "x.com",
}
SOCIAL_DOMAINS = ("instagram.com", "facebook.com", "linkedin.com", "twitter.com", "x.com")
SERPAPI = "https://serpapi.com"


class SearchError(Exception):
    pass


def _key():
    if not config.SERPAPI_KEY:
        raise SearchError("SERPAPI_KEY is not set in .env")
    return config.SERPAPI_KEY


def _get(params: dict) -> dict:
    resp = requests.get(f"{SERPAPI}/search.json", params={**params, "api_key": _key()}, timeout=60)
    data = resp.json()
    if "error" in data and "hasn't returned any results" not in data["error"]:
        raise SearchError(f"SerpAPI: {data['error']}")
    return data


# --------------------------------------------------------------------------- name search
def build_query(name: str, platform: str) -> str:
    return f'"{name.strip()}" site:{PLATFORM_SITES[platform]}'


def search_social_links(name: str, platforms: list[str] | None = None) -> list[str]:
    """Profile and page links for the name. Costs one search per platform."""
    links: dict[str, None] = {}
    for platform in platforms or PLATFORM_SITES:
        query = build_query(name, platform)
        hit = cache.get("google", query)
        if hit is None:
            data = _get({"engine": "google", "q": query})
            state = data.get("search_information", {}).get("organic_results_state", "")
            # Google may "correct" the name and return a different person's accounts.
            corrected = state.lower().startswith("empty showing fixed spelling")
            hit = [] if corrected else [r["link"] for r in data.get("organic_results", []) if r.get("link")]
            if hit:  # an empty answer may be a hiccup, so ask again next time
                cache.put("google", query, hit)
        links.update(dict.fromkeys(hit))
    return list(links)


def linkedin_photos(name: str) -> dict[str, list[str]]:
    """{profile_url: [image_url, ...]} from Google Images. Costs one search.

    LinkedIn hides photos from logged-out visitors, but Google Images has the public ones.
    """
    query = f'"{name.strip()}" site:linkedin.com/in'
    hit = cache.get("li_photos", query)
    if hit is not None:
        return hit
    photos: dict[str, list[str]] = {}
    for r in _get({"engine": "google_images", "q": query}).get("images_results", []):
        profile = filter_linkedin([r.get("link", "")])
        # "profile-displayphoto" is the avatar; other images on a profile page are banners, posts etc.
        if profile and "profile-displayphoto" in r.get("original", ""):
            urls = [u for u in (r["original"], r.get("thumbnail")) if u]
            photos.setdefault(profile[0], urls)
    if photos:
        cache.put("li_photos", query, photos)
    return photos


# --------------------------------------------------------------------------- reverse image search
def _jpeg_under_500kb(path) -> bytes:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1024, 1024))
        for quality in (90, 80, 70, 60, 50):
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=quality)
            if buf.tell() < 490_000:
                return buf.getvalue()
        im.thumbnail((512, 512))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
        return buf.getvalue()


def reverse_image_search(image_path, image_hash: str) -> list[dict]:
    """Return pages with an exact copy of the photo: [{title, link, source, thumbnail}]."""
    hit = cache.get("lens_exact", image_hash)
    if hit is not None:
        return hit
    up = requests.post(f"{SERPAPI}/image", data={"api_key": _key()},
                       files={"image": ("photo.jpg", _jpeg_under_500kb(image_path), "image/jpeg")},
                       timeout=60).json()
    if "image_id" not in up:
        raise SearchError(f"SerpAPI image upload: {up.get('error', up)}")
    data = _get({"engine": "google_lens", "image_id": up["image_id"], "type": "exact_matches"})
    matches = [{k: m.get(k) for k in ("title", "link", "source", "thumbnail")}
               for m in data.get("exact_matches", []) if m.get("link")]
    cache.put("lens_exact", image_hash, matches)
    return matches


def account_info() -> dict:
    """Free call (does not use quota): plan and searches left."""
    return requests.get(f"{SERPAPI}/account.json", params={"api_key": _key()}, timeout=20).json()


# --------------------------------------------------------------------------- URL filters
def _host(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.").removeprefix("m.")


def _parts(url: str) -> list[str]:
    return [p for p in urlparse(url).path.split("/") if p]


def filter_instagram(urls):
    out = {}
    for u in urls:
        if _host(u).endswith("instagram.com"):
            parts = _parts(u)
            if len(parts) == 1 and parts[0] not in {"p", "reel", "reels", "tv", "stories", "explore"}:
                out.setdefault(f"https://www.instagram.com/{parts[0].lower()}/", None)
    return list(out)


def filter_facebook(urls):
    skip = {"groups", "events", "watch", "pages", "marketplace", "reel", "story", "photo",
            "posts", "videos", "public", "people", "profile.php"}
    out = {}
    for u in urls:
        if _host(u).endswith("facebook.com"):
            parts = _parts(u)
            if len(parts) == 1 and parts[0] not in skip:
                out.setdefault(f"https://www.facebook.com/{parts[0].lower()}/", None)
    return list(out)


def filter_linkedin(urls):
    out = {}
    for u in urls:
        if _host(u).endswith("linkedin.com"):
            parts = _parts(u)
            if len(parts) >= 2 and parts[0] == "in":
                out.setdefault(f"https://www.linkedin.com/in/{parts[1].lower()}/", None)
    return list(out)


def filter_twitter(urls):
    skip = {"status", "i", "home", "search", "intent", "hashtag", "explore"}
    out = {}
    for u in urls:
        if _host(u) in ("twitter.com", "x.com"):
            parts = _parts(u)
            if len(parts) == 1 and parts[0].lower() not in skip:
                out.setdefault(f"https://x.com/{parts[0].lower()}", None)
    return list(out)


FILTERS = {
    "Instagram": filter_instagram,
    "Facebook": filter_facebook,
    "LinkedIn": filter_linkedin,
    "X": filter_twitter,
}


def canonical_profile(url: str) -> tuple[str, str] | None:
    """Return (platform, canonical_url) if url is a profile on a supported platform."""
    for platform, fn in FILTERS.items():
        found = fn([url.strip()])
        if found:
            return platform, found[0]
    return None


def handle_of(profile_url: str) -> str:
    parts = _parts(profile_url)
    return parts[-1] if parts else ""


def other_links(urls):
    return [u for u in urls if not any(_host(u).endswith(d) for d in SOCIAL_DOMAINS)]
