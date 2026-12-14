"""Shared Selenium helpers used by every scraper."""
import json
import os
import time
from pathlib import Path

import requests
from selenium import webdriver
from selenium.common.exceptions import NoSuchDriverException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys

from .. import config

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/{version} Safari/537.36")


def make_driver() -> webdriver.Chrome:
    """Start Chrome. Selenium 4.6+ downloads a matching chromedriver by itself."""
    opts = Options()
    if config.HEADLESS:
        opts.add_argument("--headless=new")
    for arg in ("--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                "--window-size=1280,900", "--lang=en-US",
                "--disable-blink-features=AutomationControlled", "--log-level=3"):
        opts.add_argument(arg)
    opts.add_experimental_option("excludeSwitches", ["enable-logging", "enable-automation"])
    if os.getenv("CHROME_BIN"):           # e.g. Docker: /usr/bin/chromium
        opts.binary_location = os.environ["CHROME_BIN"]
    try:
        if os.getenv("CHROMEDRIVER"):     # e.g. Docker: /usr/bin/chromedriver
            driver = webdriver.Chrome(service=Service(os.environ["CHROMEDRIVER"]), options=opts)
        else:
            driver = webdriver.Chrome(options=opts)
    except NoSuchDriverException:
        # Selenium Manager can be blocked (e.g. Windows Smart App Control blocks the unsigned
        # selenium-manager.exe). webdriver_manager downloads the Google-signed chromedriver instead.
        from webdriver_manager.chrome import ChromeDriverManager
        driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=opts)
    driver.set_page_load_timeout(30)
    # Headless Chrome announces itself as "HeadlessChrome"; use the normal UA of the real version.
    version = driver.capabilities.get("browserVersion", "130.0.0.0")
    driver.execute_cdp_cmd("Network.setUserAgentOverride",
                           {"userAgent": USER_AGENT.format(version=version)})
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"})
    return driver


def save_cookies(driver, path: Path):
    path.write_text(json.dumps(driver.get_cookies()), encoding="utf-8")


def restore_session(driver, path: Path, home_url: str, session_cookie: str) -> bool:
    """Load a saved login into this browser. True if it now holds the session cookie."""
    if not path.exists():
        return False
    driver.get(home_url)  # cookies can only be set on the site's own domain
    for cookie in json.loads(path.read_text(encoding="utf-8")):
        cookie.pop("sameSite", None)
        try:
            driver.add_cookie(cookie)
        except Exception:
            pass
    return bool(driver.get_cookie(session_cookie))


def _wait_visible(driver, css: str, timeout: float):
    end = time.time() + timeout
    while True:
        for el in driver.find_elements(By.CSS_SELECTOR, css):
            if el.is_displayed():
                return el
        if time.time() > end:
            raise TimeoutError(f"login field not found: {css}")
        time.sleep(0.5)


def submit_login(driver, login_url: str, user_css: str, password_css: str, user: str,
                 password: str, session_cookie: str, timeout: float = 20) -> bool:
    """Fill a login form and press Enter. True once the site sets its session cookie."""
    try:
        driver.get(login_url)
        _wait_visible(driver, user_css, 15).send_keys(user)
        box = _wait_visible(driver, password_css, 5)
        box.send_keys(password)
        box.send_keys(Keys.RETURN)
        # With a visible window, leave time to solve a security check by hand.
        end = time.time() + (timeout if config.HEADLESS else 180)
        while time.time() < end:
            if driver.get_cookie(session_cookie):
                return True
            time.sleep(1)
        return False
    except Exception as e:
        # Only the class and first line: full Selenium errors are pages of stack trace.
        print(f"[login] {e.__class__.__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        return False


def og_image(driver) -> str | None:
    """Most profile pages expose the avatar as <meta property="og:image">."""
    for el in driver.find_elements(By.CSS_SELECTOR, 'meta[property="og:image"]'):
        url = el.get_attribute("content")
        if url and url.startswith("http") and not any(h in url for h in PLACEHOLDER_HINTS):
            return url
    return None


def first_img_src(driver, xpaths) -> str | None:
    for xp in xpaths:
        for el in driver.find_elements(By.XPATH, xp):
            src = el.get_attribute("src") or el.get_attribute("href") or el.get_attribute("xlink:href")
            if isinstance(src, str) and src.startswith("http") \
                    and not any(h in src for h in PLACEHOLDER_HINTS):
                return src
    return None


# og:image URLs that are site logos / default avatars, not a person's photo.
PLACEHOLDER_HINTS = ("static.xx.fbcdn.net/rsrc.php", "static.cdninstagram.com/rsrc.php",
                     "static.licdn.com", "abs.twimg.com", "default_profile", "/rsrc.php/")


def quick_avatar(profile_url: str, dest: Path) -> Path | None:
    """Fast path without a browser: fetch the HTML and read <meta property="og:image">."""
    import re
    from html import unescape

    try:
        resp = requests.get(profile_url, timeout=15, allow_redirects=True, headers={
            "User-Agent": USER_AGENT.format(version="130.0.0.0"),
            "Accept-Language": "en-US,en;q=0.9"})
    except requests.RequestException:
        return None
    if resp.status_code != 200 or "login" in resp.url:
        return None
    m = (re.search(r'<meta[^>]+property="og:image"[^>]+content="([^"]+)"', resp.text)
         or re.search(r'<meta[^>]+content="([^"]+)"[^>]+property="og:image"', resp.text))
    if not m:
        return None
    url = unescape(m.group(1))
    if not url.startswith("http") or any(h in url for h in PLACEHOLDER_HINTS):
        return None
    return download_image(url, dest)


def download_image(url: str, dest: Path) -> Path | None:
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT.format(version="130.0.0.0")},
                            timeout=20)
        if resp.status_code != 200 or not resp.headers.get("Content-Type", "").startswith("image"):
            print(f"[download] {url} -> HTTP {resp.status_code}")
            return None
        dest.write_bytes(resp.content)
        return dest
    except requests.RequestException as e:
        print(f"[download] {url} failed: {e}")
        return None
