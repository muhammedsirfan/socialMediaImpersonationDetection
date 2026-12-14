"""Instagram profile picture scraper.

Tries the public page first. If Instagram hides the avatar behind a login wall, logs
in with IG_USER / IG_PASS and saves the session so later profiles reuse it. After one
failed login no further attempts are made until the app restarts.
"""
import random
import threading
import time
import uuid

from .. import config
from .browser import (
    download_image,
    first_img_src,
    make_driver,
    og_image,
    restore_session,
    save_cookies,
    submit_login,
)

COOKIE_FILE = config.COOKIE_DIR / "instagram.json"
HOME = "https://www.instagram.com/"
LOGIN_URL = "https://www.instagram.com/accounts/login/"
SESSION = "sessionid"
AVATAR_XPATHS = [
    "//header//img[contains(@alt, 'profile picture')]",
    "//img[contains(@alt, 'profile picture')]",
    "//header//img[contains(@src, 'cdninstagram') or contains(@src, 'fbcdn')]",
]

_login_failed = False
# Scans run scrapers in parallel; only one thread may log in / write cookies at a time.
_login_lock = threading.Lock()


def _login(driver) -> bool:
    """True if this browser has just gained a session, so the page is worth reloading."""
    global _login_failed
    with _login_lock:
        if _login_failed or not (config.IG_USER and config.IG_PASS):
            return False
        if driver.get_cookie(SESSION):  # already logged in: there is just no photo to see
            return False
        if restore_session(driver, COOKIE_FILE, HOME, SESSION):  # another thread logged in
            return True
        if submit_login(driver, LOGIN_URL, "input[name='email'], input[name='username']",
                        "input[name='pass'], input[name='password']",
                        config.IG_USER, config.IG_PASS, SESSION):
            save_cookies(driver, COOKIE_FILE)
            return True
        _login_failed = True
        print("[instagram] login failed or security check required; not retrying until restart "
              "(set HEADLESS=0 to watch it)")
        return False


def download_instagram_profile_pic(profile_url: str):
    driver = make_driver()
    try:
        restore_session(driver, COOKIE_FILE, HOME, SESSION)
        driver.get(profile_url)
        time.sleep(random.uniform(3, 5))

        img_url = first_img_src(driver, AVATAR_XPATHS) or og_image(driver)
        if not img_url and _login(driver):
            driver.get(profile_url)
            time.sleep(random.uniform(3, 5))
            img_url = first_img_src(driver, AVATAR_XPATHS) or og_image(driver)

        if not img_url:
            print(f"[instagram] no avatar found for {profile_url}")
            return None
        return download_image(img_url, config.SCRAPED_DIR / f"ig_{uuid.uuid4().hex}.jpg")
    except Exception as e:
        print(f"[instagram] {profile_url}: {e}")
        return None
    finally:
        driver.quit()
