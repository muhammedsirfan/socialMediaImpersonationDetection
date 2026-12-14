"""Facebook profile picture scraper (public pages, no login)."""
import time
import uuid

from .. import config
from .browser import download_image, first_img_src, make_driver, og_image

AVATAR_XPATHS = [
    # Profile avatar is an SVG <image>; its URL is in xlink:href, not src.
    "//*[name()='svg']//*[name()='image'][contains(@*[local-name()='href'], 'fbcdn')]",
    "//img[contains(@src, 'fbcdn') and contains(@alt, 'profile')]",
]


def download_facebook_profile_pic(profile_url: str):
    driver = make_driver()
    try:
        driver.get(profile_url)
        time.sleep(5)
        img_url = og_image(driver) or first_img_src(driver, AVATAR_XPATHS)
        if not img_url:
            print(f"[facebook] no avatar found for {profile_url}")
            return None
        return download_image(img_url, config.SCRAPED_DIR / f"fb_{uuid.uuid4().hex}.jpg")
    except Exception as e:
        print(f"[facebook] {profile_url}: {e}")
        return None
    finally:
        driver.quit()
