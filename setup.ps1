# One-time setup on Windows. Run from this folder:
#   powershell -ExecutionPolicy Bypass -File setup.ps1          (app + tests)
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Dlib    (also the optional dlib backend)
param([switch]$Dlib)
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $py)) { py -3.12 -m venv .venv }
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt -r requirements-dev.txt
if ($Dlib) {
    & $py -m pip install -r requirements-dlib.txt
    & $py -m pip install face_recognition==1.3.0 --no-deps
}
& $py scripts\download_models.py

if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env - add your SERPAPI_KEY." }

& $py -c "import onnxruntime, cv2, selenium, flask; from detector.faces import get_backend; get_backend('arcface'); print('Setup OK')"
