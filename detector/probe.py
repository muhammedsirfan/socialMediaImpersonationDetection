"""Check likely Instagram usernames directly, without using any search quota.

Google does not index every Instagram profile, so a name search can miss an account
called e.g. "janedoe_". This module builds the handful of usernames a person (or an
impersonator) would most likely pick and opens each public profile page once, logged
out, in a normal browser. The page title says whether the profile exists and gives
its display name.

Rules this module keeps:
- No login, and no tricks to get past Instagram's login wall. If Instagram asks to
  log in, the result is "unknown" and probing stops for this scan.
- One browser, one page at a time, a small fixed number of pages per scan.
- Answers are cached for 24 h like search results.
"""
from __future__ import annotations

import re

from . import cache, config

HANDLE_OK = re.compile(r"^[a-z0-9._]{1,30}$")
TITLE_RE = re.compile(r"^(?P<display>.*?)\s*\(@(?P<handle>[\w.]+)\)")
NOT_FOUND_HINTS = ("isn't available", "page not found")


def candidate_handles(name: str, limit: int | None = None) -> list[str]:
    """'Jane Doe' -> ['janedoe', 'janedoe_', 'jane.doe', 'jane_doe', '_janedoe', 'doejane', ...]"""
    limit = config.PROBE_HANDLES if limit is None else limit
    parts = [p for p in re.split(r"[^a-z0-9]+", name.lower()) if p]
    if len(parts) < 2:  # a single word is too generic to guess usernames from
        return []
    joined, rev = "".join(parts), "".join(reversed(parts))
    handles = [joined, joined + "_", ".".join(parts), "_".join(parts), "_" + joined, rev,
               rev + "_", joined + "__", "_".join(parts) + "_", "_" + joined + "_"]
    handles = [h for h in dict.fromkeys(handles) if HANDLE_OK.match(h)]
    return handles[:limit]


def read_page(title: str, url: str) -> dict:
    """Classify a loaded profile page: exists (with display name), missing, or unknown."""
    if "/accounts/login" in url or "/challenge" in url:
        return {"state": "unknown"}
    if any(h in title.lower() for h in NOT_FOUND_HINTS):
        return {"state": "missing"}
    m = TITLE_RE.match(title)
    if m:
        return {"state": "exists", "display_name": m["display"].strip()}
    return {"state": "unknown"}


def _page_ready(driver) -> bool:
    t = (driver.title or "").lower()
    return "(@" in t or any(h in t for h in NOT_FOUND_HINTS) or "/accounts/login" in driver.current_url


def find_instagram(name: str, skip: set[str] = frozenset()) -> tuple[list[dict], str | None]:
    """Return ([{url, handle, display_name}], warning) for likely handles that exist.

    `skip` holds profile URLs already known (from the name search), which are not reopened.
    """
    found, todo = [], []
    for h in candidate_handles(name):
        url = f"https://www.instagram.com/{h}/"
        if url in skip:
            continue
        hit = cache.get("igprobe", h)
        if hit is None:
            todo.append((h, url))
        elif hit["state"] == "exists":
            found.append({"url": url, "handle": h, "display_name": hit.get("display_name", "")})
    if not todo:
        return found, None

    from selenium.webdriver.support.ui import WebDriverWait

    from .scrapers.browser import make_driver

    warning = None
    driver = make_driver()
    try:
        for h, url in todo:
            driver.get(url)
            try:
                WebDriverWait(driver, 12).until(_page_ready)
            except Exception:
                pass
            page = read_page(driver.title or "", driver.current_url)
            if page["state"] == "unknown":
                warning = ("Instagram asked to log in, so some likely usernames were not checked. "
                           "Try again later.")
                break
            cache.put("igprobe", h, page)
            if page["state"] == "exists":
                found.append({"url": url, "handle": h, "display_name": page["display_name"]})
    except Exception as e:  # a browser problem must not fail the scan
        warning = f"Could not check likely Instagram usernames ({e.__class__.__name__})."
    finally:
        driver.quit()
    return found, warning
