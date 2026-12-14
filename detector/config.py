"""Settings loaded from the .env file in the project root."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

UPLOAD_DIR = PROJECT_ROOT / "static" / "uploads"
SCRAPED_DIR = PROJECT_ROOT / "static" / "scraped"
COOKIE_DIR = PROJECT_ROOT / ".cookies"

for _d in (UPLOAD_DIR, SCRAPED_DIR, COOKIE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")

IG_USER = os.getenv("IG_USER", "")
IG_PASS = os.getenv("IG_PASS", "")
LINKEDIN_USERNAME = os.getenv("LINKEDIN_USERNAME", "")
LINKEDIN_PASSWORD = os.getenv("LINKEDIN_PASSWORD", "")

# Set HEADLESS=0 in .env to watch the browser (useful for solving login checks by hand).
HEADLESS = os.getenv("HEADLESS", "1") != "0"

CACHE_HOURS = float(os.getenv("CACHE_HOURS", "24"))          # reuse search results to save quota
MAX_BROWSERS = int(os.getenv("MAX_BROWSERS", "3"))          # Chrome instances running in parallel
MAX_PROFILES_PER_PLATFORM = int(os.getenv("MAX_PROFILES_PER_PLATFORM", "5"))
PROBE_HANDLES = int(os.getenv("PROBE_HANDLES", "6"))         # likely Instagram usernames to open (0 = off)
SCANS_PER_HOUR = int(os.getenv("SCANS_PER_HOUR", "10"))     # per visitor IP
ENABLED_PLATFORMS = {p.strip().lower() for p in
                     os.getenv("ENABLED_PLATFORMS", "instagram,facebook,linkedin,x").split(",")}

# Face model: "arcface" (default, more accurate) or "dlib" (original face_recognition).
FACE_MODEL = os.getenv("FACE_MODEL", "arcface").lower()
# Distance below which two faces count as the same person. Empty = the model's
# benchmark-derived default (see detector/faces.py DEFAULT_THRESHOLDS).
FACE_TOLERANCE = float(os.environ["FACE_TOLERANCE"]) if os.getenv("FACE_TOLERANCE") else None
