"""Download the LFW (funneled) dataset + 10-fold pairs list into eval/data/ (~240 MB)."""
import tarfile
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent / "data"
FILES = {  # figshare mirrors used by scikit-learn's fetch_lfw_pairs
    "pairs.txt": "https://ndownloader.figshare.com/files/5976006",
    "lfw-funneled.tgz": "https://ndownloader.figshare.com/files/5976015",
}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = DATA / name
        if dest.exists() or (name.endswith(".tgz") and (DATA / "lfw_funneled").exists()):
            continue
        print(f"Downloading {name} ...")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    tgz = DATA / "lfw-funneled.tgz"
    if tgz.exists():
        print("Extracting ...")
        with tarfile.open(tgz) as t:
            t.extractall(DATA, filter="data")
        tgz.unlink()
    print("LFW ready in", DATA)


if __name__ == "__main__":
    main()
