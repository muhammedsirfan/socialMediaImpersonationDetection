"""Social Media Impersonation Detector - Flask entry point.

Run:  .\\.venv\\Scripts\\python.exe app.py   then open http://127.0.0.1:8000
(Port 5000 is reserved on many Windows PCs; set PORT in .env to change.)
"""
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from detector import config, scanner

sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow unicode in logs

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads

_recent_scans: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


def _rate_limited(ip: str) -> bool:
    now = time.time()
    with _rate_lock:
        q = _recent_scans[ip]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= config.SCANS_PER_HOUR:
            return True
        q.append(now)
        return False


def _cleanup_old_files(max_age_s=3600):
    """Remove photos left behind by crashed runs (normal scans delete their own files)."""
    cutoff = time.time() - max_age_s
    for d in (config.UPLOAD_DIR, config.SCRAPED_DIR):
        for f in d.iterdir():
            if f.is_file() and f.name != ".gitkeep" and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)


@app.context_processor
def _platform_choices():
    return {"platforms": scanner.available_platforms()}


def _form_error(msg: str):
    return render_template("index.html", error=msg, form=request.form), 400


@app.get("/")
def home():
    return render_template("index.html", form={})


@app.post("/scan")
def scan():
    name = request.form.get("name", "").strip()
    image = request.files.get("image")
    if not name or not image or not image.filename:
        return _form_error("Please enter a name and choose a photo.")
    if len(name) > 80:
        return _form_error("That name is too long.")
    if not request.form.get("consent"):
        return _form_error("Please confirm the photo is of you (or you have permission to use it).")
    chosen = [p for p in scanner.available_platforms() if p in request.form.getlist("platforms")]
    if not chosen:
        return _form_error("Choose at least one platform to search.")
    ext = Path(secure_filename(image.filename)).suffix.lower()
    if ext not in ALLOWED_EXT:
        return _form_error("Upload a JPG, PNG, WEBP or BMP image.")
    if _rate_limited(request.remote_addr or "?"):
        return _form_error(f"Limit of {config.SCANS_PER_HOUR} scans per hour reached. Try again later.")

    _cleanup_old_files()
    upload_path = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    image.save(upload_path)

    own = [u for u in request.form.get("own_accounts", "").split() if u.startswith("http")]
    job = scanner.start_scan(name, upload_path, own, use_lens=bool(request.form.get("lens")),
                             platforms=chosen)
    return redirect(url_for("scan_page", job_id=job.id))


@app.get("/scan/<job_id>")
def scan_page(job_id):
    job = scanner.get_job(job_id) or abort(404)
    if job.status == "running":
        return render_template("progress.html", job=job)
    return render_template("results.html", job=job)


@app.get("/scan/<job_id>/status")
def scan_status(job_id):
    job = scanner.get_job(job_id) or abort(404)
    return jsonify(job.public())


@app.errorhandler(404)
def not_found(_):
    return render_template("index.html", error="That scan has expired. Please run a new one.",
                           form={}), 404


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", error="Photo is larger than 10 MB.", form={}), 413


if __name__ == "__main__":
    import os
    port = int(os.getenv("PORT", "8000"))
    print(f"Open http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
