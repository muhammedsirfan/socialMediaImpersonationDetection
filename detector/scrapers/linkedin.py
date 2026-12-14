"""LinkedIn profile picture scraper.

Logs in with LINKEDIN_USERNAME / LINKEDIN_PASSWORD if set, once, and saves the session
so later profiles reuse it. To avoid account locks, login attempts are serialised and
after one failed login no further attempts are made until the app restarts.
"""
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

COOKIE_FILE = config.COOKIE_DIR / "linkedin.json"
HOME = "https://www.linkedin.com/"
LOGIN_URL = "https://www.linkedin.com/login"
SESSION = "li_at"
AVATAR_XPATHS = [
    "//img[contains(@class, 'pv-top-card-profile-picture__image')]",
    "//img[contains(@class, 'profile-photo-edit__preview')]",
    "//main//img[contains(@src, 'profile-displayphoto')]",
]

_login_failed = False
_login_lock = threading.Lock()


def _login(driver) -> bool:
    """Log this browser in. Returns False (without trying) after any earlier failure."""
    global _login_failed
    with _login_lock:
        if _login_failed or not (config.LINKEDIN_USERNAME and config.LINKEDIN_PASSWORD):
            return False
        if restore_session(driver, COOKIE_FILE, HOME, SESSION):  # another thread logged in
            return True
        if submit_login(driver, LOGIN_URL, "input#username, input[type='email']",
                        "input#password, input[type='password']",
                        config.LINKEDIN_USERNAME, config.LINKEDIN_PASSWORD, SESSION):
            save_cookies(driver, COOKIE_FILE)
            return True
        _login_failed = True
        print("[linkedin] login failed or security check required; not retrying until restart "
              "(set HEADLESS=0 to solve it by hand)")
        return False


def download_linkedin_profile_pic(profile_url: str):
    driver = make_driver()
    try:
        # Best effort; public profiles sometimes show the photo without a login.
        if not restore_session(driver, COOKIE_FILE, HOME, SESSION):
            _login(driver)
        driver.get(profile_url)
        time.sleep(5)
        img_url = first_img_src(driver, AVATAR_XPATHS) or og_image(driver)
        if not img_url:
            print(f"[linkedin] no avatar found for {profile_url}")
            return None
        return download_image(img_url, config.SCRAPED_DIR / f"li_{uuid.uuid4().hex}.jpg")
    except Exception as e:
        print(f"[linkedin] {profile_url}: {e}")
        return None
    finally:
        driver.quit()
