"""Download the ArcFace models (InsightFace buffalo_s pack) into models/buffalo_s/.

Only the detector (det_500m.onnx) and recogniser (w600k_mbf.onnx) are kept: ~16 MB.
License: InsightFace pretrained models are for non-commercial research use only.
"""
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import requests

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
DEST = Path(__file__).resolve().parent.parent / "models" / "buffalo_s"
FILES = {
    "det_500m.onnx": "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a",
    "w600k_mbf.onnx": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
}


def ok(path: Path, sha: str) -> bool:
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def main():
    if all(ok(DEST / f, s) for f, s in FILES.items()):
        print("Models already present.")
        return
    print(f"Downloading {URL} (~120 MB) ...")
    resp = requests.get(URL, timeout=300)
    resp.raise_for_status()
    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        for name in z.namelist():
            fname = Path(name).name
            if fname in FILES:
                (DEST / fname).write_bytes(z.read(name))
    bad = [f for f, s in FILES.items() if not ok(DEST / f, s)]
    if bad:
        sys.exit(f"Checksum mismatch for {bad}; delete {DEST} and retry.")
    print("Models ready in", DEST)


if __name__ == "__main__":
    main()
