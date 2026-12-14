"""X / Twitter profile picture scraper (public page, no login)."""
import time
import uuid

from .. import config
from .browser import download_image, first_img_src, make_driver, og_image

AVATAR_XPATHS = ["//img[contains(@src, 'profile_images')]"]


def download_twitter_profile_pic(profile_url: str):
    driver = make_driver()
    try:
        driver.get(profile_url)
        time.sleep(6)
        img_url = first_img_src(driver, AVATAR_XPATHS) or og_image(driver)
        if not img_url or "profile_images" not in img_url:
            print(f"[twitter] no avatar found for {profile_url} (X may require login)")
            return None
        img_url = img_url.replace("_normal.", "_400x400.").replace("_bigger.", "_400x400.")
        return download_image(img_url, config.SCRAPED_DIR / f"x_{uuid.uuid4().hex}.jpg")
    except Exception as e:
        print(f"[twitter] {profile_url}: {e}")
        return None
    finally:
        driver.quit()
