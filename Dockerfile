# Linux image for deployment (e.g. Oracle Cloud Always Free VM).
#   docker build -t impersonation-detector .
#   docker run -p 8000:8000 --env-file .env impersonation-detector
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends chromium chromium-driver fonts-liberation \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    CHROME_BIN=/usr/bin/chromium \
    CHROMEDRIVER=/usr/bin/chromedriver

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY scripts/ scripts/
RUN python scripts/download_models.py

COPY . .
RUN useradd -m app && chown -R app /app
USER app

EXPOSE 8000
# Scan jobs live in memory, so run ONE worker process with threads.
CMD ["gunicorn", "-w", "1", "--threads", "8", "--timeout", "120", "-b", "0.0.0.0:8000", "app:app"]
