# Social Media Impersonation Detector

**Find fake social media accounts that use your face or your name.** Upload a photo and your name; the app searches Instagram, Facebook, LinkedIn and X, compares every profile picture to your face with an ArcFace model (**99.3% accuracy on the LFW benchmark**), and gives each account a 0–100 impersonation risk score with the reasons behind it.

![Home page](docs/screenshots/home.png)

## Why

Impersonation accounts copy a real person's photos and a look-alike username to scam their friends and followers. Victims usually find out late, and searching every platform by hand misses fakes that changed the name (`v1rat.kohli_0fficial`) or kept the photo under a different name.

## What it does

| Step | How |
|---|---|
| **Find candidates by name** | One Google query per chosen platform (SerpAPI), public Instagram pages for likely usernames, and Google Images for LinkedIn photos |
| **Find candidates by face** | Optional reverse image search with Google Lens (SerpAPI Image API), which catches fakes that use a different name |
| **Get each profile picture** | Fast HTTP `og:image` fetch first; headless Chrome (Selenium) only when needed; up to 3 in parallel |
| **Compare faces** | SCRFD face detector + ArcFace (MobileFaceNet) embeddings via ONNX Runtime, cosine distance, threshold chosen from the benchmark |
| **Score risk** | Same face +50 · similar face +25 · found by image search +25 · username looks like your name +15/+25 (fuzzy match, handles leetspeak and "official"/"fan" affixes) · your own accounts excluded |
| **Act** | Results sorted by risk, with reasons and a link to each platform's impersonation report form |

## Face-matching accuracy

Measured on [LFW](http://vis-www.cs.umass.edu/lfw/) (6,000 pairs, standard 10-fold protocol) with `eval/benchmark.py`. Full table and ROC curve: [docs/BENCHMARK.md](docs/BENCHMARK.md).

| Model | Accuracy | Time / image (CPU) |
|---|---|---|
| ArcFace (this app's default) | **99.32% ± 0.50** | ~41 ms |
| dlib ResNet (`face_recognition`) | 98.57% ± 0.64 | ~251 ms |

Both models are scored with a threshold chosen from data. ArcFace is more accurate on every measure (AUC 0.992 vs 0.990, 98.9% vs 98.1% true matches at 1% false matches) and about 6× faster on CPU.

## Architecture

```
Browser ── POST /scan ──► Flask ──► background job (thread)
   ▲                                   │
   └── polls /scan/<id>/status ◄───────┤ 1. face embedding of your photo (ArcFace)
                                       │ 2. SerpAPI: name search per platform + Google Lens (cached 24 h)
                                       │ 3. per profile, in parallel (max 3):
                                       │      og:image via HTTP ──fallback──► Selenium/Chrome
                                       │      face distance → risk score
                                       └ 4. results page; uploaded photo deleted
```

```
app.py                  routes, validation, rate limiting
detector/
  scanner.py            background scan pipeline, progress, parallel checks
  search.py             SerpAPI name and photo search, Google Lens, profile URL parsing
  faces.py              ArcFace (ONNX) and dlib backends
  risk.py               risk score + username similarity
  cache.py              24 h search cache
  scrapers/             Instagram, Facebook, LinkedIn, X + shared Chrome helper
eval/                   LFW download + benchmark
tests/                  pytest: search, risk, full scan flow (network faked)
```

## Privacy and responsible use

- The uploaded photo is deleted as soon as the scan finishes; profile pictures are never written to disk beyond the comparison.
- The scan requires confirming the photo is of you (or you have permission).
- Reverse image search is opt-in, because it sends the photo to SerpAPI (which keeps uploads for up to 30 days).
- Per-IP rate limit (default 10 scans/hour).
- Scraping social networks is against their terms of service. This is a research project; a production service would need official platform APIs.

## Optional: sign in for more profile pictures

LinkedIn and some Instagram profiles only show pictures to signed-in visitors. Put a spare account in `.env`, then run `.\.venv\Scripts\python.exe scripts\login.py` once and complete any security check in the window. Automated sign-ins are against both sites' terms and can get an account locked, so never use your main one.

## Run it (Windows)

Requirements: Python 3.12, Google Chrome, a free [SerpAPI key](https://serpapi.com/manage-api-key) (250 searches/month; a scan uses 1 per platform, plus 1 for LinkedIn photos and 1 for image search, so up to 6).

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1   # venv, packages, ArcFace models (~120 MB download)
notepad .env                                         # set SERPAPI_KEY
.\.venv\Scripts\python.exe app.py                    # open http://127.0.0.1:8000
```

Tests and lint: `.\.venv\Scripts\python.exe -m pytest` and `.\.venv\Scripts\python.exe -m ruff check .`

Reproduce the benchmark (optional, ~240 MB of data, ~45 min on CPU):
```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1 -Dlib   # adds the dlib backend for comparison
.\.venv\Scripts\python.exe eval\download_lfw.py
.\.venv\Scripts\python.exe eval\benchmark.py arcface dlib
```

Docker (Linux deployment): `docker build -t impersonation-detector .` then `docker run -p 8000:8000 --env-file .env impersonation-detector`.

### Settings (`.env`)

| Key | Default | Purpose |
|---|---|---|
| `SERPAPI_KEY` | required | Google + Lens search |
| `FACE_MODEL` | `arcface` | or `dlib` (needs `setup.ps1 -Dlib`) |
| `FACE_TOLERANCE` | from benchmark | override the match threshold |
| `ENABLED_PLATFORMS` | `instagram,facebook,linkedin,x` | skip slow or blocked sites |
| `MAX_PROFILES_PER_PLATFORM` | `5` | |
| `MAX_BROWSERS` | `3` | parallel Chrome instances |
| `PROBE_HANDLES` | `6` | likely Instagram usernames opened directly, logged out (0 = off) |
| `CACHE_HOURS` | `24` | reuse search results |
| `SCANS_PER_HOUR` | `10` | per-IP limit |
| `PORT` | `8000` | 5000 is reserved on many Windows PCs |
| `HEADLESS` | `1` | `0` shows Chrome (to solve a login check by hand) |
| `IG_USER`, `IG_PASS`, `LINKEDIN_USERNAME`, `LINKEDIN_PASSWORD` | empty | optional scraper logins; use throwaway accounts |

## Limitations

- Scrapers depend on each site's current HTML and logged-out access; LinkedIn and Instagram often show login walls, in which case the profile is listed without a picture.
- LFW is mostly clear, front-facing photos; real profile pictures (small, filtered, side-on) will match less reliably than the benchmark suggests.
- A high score is a lead, not proof: fan pages and old accounts of your own can score high too.
- Scan jobs are kept in memory, so the app runs as a single process.

## Third-party models and data

Face models: [InsightFace](https://github.com/deepinsight/insightface) `buffalo_s` (SCRFD + MobileFaceNet), **non-commercial research use only**. Benchmark data: Labeled Faces in the Wild.
