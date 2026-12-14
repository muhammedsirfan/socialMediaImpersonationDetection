"""Sign in once by hand and save the session for later scans.

    .\\.venv\\Scripts\\python.exe scripts\\login.py

Opens a visible Chrome window for LinkedIn, then Instagram, fills in the account from
.env, and waits up to 3 minutes for you to finish any security check or CAPTCHA (or to
correct the details yourself). Sessions are saved in .cookies/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector import config  # noqa: E402
from detector.scrapers import instagram, linkedin  # noqa: E402
from detector.scrapers.browser import make_driver  # noqa: E402

config.HEADLESS = False

for name, site in (("LinkedIn", linkedin), ("Instagram", instagram)):
    site.COOKIE_FILE.unlink(missing_ok=True)  # start fresh
    driver = make_driver()
    try:
        print(f"{name}: finish signing in in the Chrome window…")
        ok = site._login(driver)
        print(f"{name}: {'session saved' if ok else 'not signed in'}")
    finally:
        driver.quit()
