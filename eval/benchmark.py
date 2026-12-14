"""Benchmark face-matching backends on LFW (6,000 pairs, standard 10-fold protocol).

Usage:
    python eval/download_lfw.py           # once, ~240 MB into eval/data/
    python eval/benchmark.py arcface dlib # embeds every image once, cached in eval/data/
    python eval/benchmark.py --report     # rebuild docs/BENCHMARK.md + ROC plot from caches

A pair where either image has no detected face counts as "different person"
(that is what the app would do), so accuracy is end-to-end, including detector misses.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detector.faces import ArcFaceBackend, DlibBackend, load_rgb  # noqa: E402

DATA = ROOT / "eval" / "data"
LFW = DATA / "lfw_funneled"
DOCS = ROOT / "docs"
FAIL = 9.0  # distance assigned to pairs with a missing face


def read_pairs():
    lines = (DATA / "pairs.txt").read_text().split("\n")
    n_folds, n = map(int, lines[0].split())
    pairs = []
    for i, line in enumerate(lines[1:1 + n_folds * 2 * n]):
        p = line.split("\t")
        fold = i // (2 * n)
        if len(p) == 3:
            pairs.append((f"{p[0]}/{p[0]}_{int(p[1]):04d}.jpg", f"{p[0]}/{p[0]}_{int(p[2]):04d}.jpg", 1, fold))
        else:
            pairs.append((f"{p[0]}/{p[0]}_{int(p[1]):04d}.jpg", f"{p[2]}/{p[2]}_{int(p[3]):04d}.jpg", 0, fold))
    return pairs


def central_embedding(backend, rgb):
    """Embedding of the face nearest the image centre (LFW photos contain bystanders)."""
    h, w = rgb.shape[:2]
    cx, cy = w / 2, h / 2
    if isinstance(backend, ArcFaceBackend):
        faces = backend.detect(rgb)
        if not faces:
            return None
        _, _, kps = min(faces, key=lambda f: ((f[1][0] + f[1][2]) / 2 - cx) ** 2 + ((f[1][1] + f[1][3]) / 2 - cy) ** 2)
        return backend._embed_face(rgb, kps)
    locs = backend.fr.face_locations(rgb)
    if not locs:
        return None
    top, right, bottom, left = min(locs, key=lambda f: ((f[1] + f[3]) / 2 - cx) ** 2 + ((f[0] + f[2]) / 2 - cy) ** 2)
    return backend.fr.face_encodings(rgb, known_face_locations=[(top, right, bottom, left)])[0]


def embed_all(name, images):
    cache = DATA / f"emb_{name}.npz"
    if cache.exists():
        print(f"[{name}] using cached embeddings {cache.name}")
        return dict(np.load(cache, allow_pickle=True))["emb"].item()
    backend = ArcFaceBackend() if name == "arcface" else DlibBackend()
    emb, t0 = {}, time.time()
    for i, rel in enumerate(images, 1):
        emb[rel] = central_embedding(backend, load_rgb(LFW / rel))
        if i % 500 == 0:
            print(f"[{name}] {i}/{len(images)}  {(time.time() - t0) / i * 1000:.0f} ms/img", flush=True)
    emb["__ms_per_image__"] = (time.time() - t0) / len(images) * 1000
    np.savez(cache, emb=np.array(emb, dtype=object))
    return emb


def distances(name, emb, pairs):
    backend_cls = ArcFaceBackend if name == "arcface" else DlibBackend
    d = np.array([FAIL if emb[a] is None or emb[b] is None else backend_cls.distance(emb[a], emb[b])
                  for a, b, _, _ in pairs])
    return d


def best_threshold(d, y):
    cands = np.unique(d[d < FAIL])
    cands = np.concatenate([[0], (cands[:-1] + cands[1:]) / 2, [cands[-1] + 1e-6]])
    accs = [((d < t) == y).mean() for t in cands]
    return float(cands[int(np.argmax(accs))])


def auc(d, y):
    """ROC AUC via the rank-sum formula (score = -distance)."""
    s = -d
    order = s.argsort()
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    npos, nneg = y.sum(), (1 - y).sum()
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def roc(d, y):
    ts = np.unique(np.concatenate([d, [-1, FAIL + 1]]))
    tpr = np.array([((d < t) & (y == 1)).sum() / (y == 1).sum() for t in ts])
    fpr = np.array([((d < t) & (y == 0)).sum() / (y == 0).sum() for t in ts])
    return fpr, tpr


def evaluate(name, emb, pairs):
    y = np.array([p[2] for p in pairs])
    folds = np.array([p[3] for p in pairs])
    d = distances(name, emb, pairs)
    accs = []
    for k in range(10):
        t = best_threshold(d[folds != k], y[folds != k])
        accs.append(((d[folds == k] < t) == y[folds == k]).mean())
    fpr, tpr = roc(d, y)
    tar_at_far1 = float(tpr[fpr <= 0.01].max())
    images = {a for a, *_ in pairs} | {b for _, b, *_ in pairs}
    return {
        "name": name, "acc": float(np.mean(accs)), "std": float(np.std(accs)),
        "auc": auc(d, y), "tar_far1": tar_at_far1, "threshold": best_threshold(d, y),
        "no_face": sum(emb[i] is None for i in images) / len(images),
        "ms": float(emb.get("__ms_per_image__", float("nan"))), "fpr": fpr, "tpr": tpr,
    }


def write_report(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"arcface": "ArcFace (SCRFD + MobileFaceNet, ONNX)", "dlib": "dlib ResNet (face_recognition)"}
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=120)
    for r in results:
        ax.plot(r["fpr"], r["tpr"], label=f"{labels[r['name']]} (AUC {r['auc']:.4f})", linewidth=1.8)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("False match rate (log scale)")
    ax.set_ylabel("True match rate")
    ax.set_title("LFW face verification, 6,000 pairs")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "benchmark_roc.png")

    rows = "\n".join(
        f"| {labels[r['name']]} | **{r['acc'] * 100:.2f}%** ± {r['std'] * 100:.2f} | {r['auc']:.4f} | "
        f"{r['tar_far1'] * 100:.1f}% | {r['threshold']:.3f} | {r['no_face'] * 100:.2f}% | {r['ms']:.0f} ms |"
        for r in results)
    (DOCS / "BENCHMARK.md").write_text(f"""# Face-matching benchmark (LFW)

Generated by `python eval/benchmark.py --report`. Dataset: [Labeled Faces in the Wild](http://vis-www.cs.umass.edu/lfw/)
(funneled), standard 10-fold protocol on 6,000 pairs (3,000 same person, 3,000 different).

| Model | Accuracy (10-fold) | ROC AUC | True matches at 1% false matches | Best threshold | Images with no face found | Time / image (CPU) |
|---|---|---|---|---|---|---|
{rows}

- **Accuracy** is end-to-end: if the detector finds no face, the pair counts as "different person",
  exactly as the app behaves. For each fold the threshold is picked on the other 9 folds.
- **Best threshold** is chosen on all 6,000 pairs; the app uses it as its default match threshold.
- Times are single-threaded on the development laptop and include face detection.

![ROC curve](benchmark_roc.png)

Caveat: LFW photos are mostly front-facing celebrity photos. Real profile pictures are often
smaller, filtered or at an angle, so real-world accuracy will be lower than these numbers.
""", encoding="utf-8")
    print((DOCS / "BENCHMARK.md").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("backends", nargs="*", default=["arcface", "dlib"])
    ap.add_argument("--report", action="store_true", help="only rebuild report from cached embeddings")
    args = ap.parse_args()
    pairs = read_pairs()
    images = sorted({a for a, *_ in pairs} | {b for _, b, *_ in pairs})
    names = [n for n in ("arcface", "dlib") if (DATA / f"emb_{n}.npz").exists()] if args.report else args.backends
    results = []
    for name in names:
        emb = embed_all(name, images)
        r = evaluate(name, emb, pairs)
        print(f"[{name}] acc {r['acc']:.4f} ± {r['std']:.4f}  auc {r['auc']:.4f}  thr {r['threshold']:.3f}  no-face {r['no_face']:.4f}")
        results.append(r)
    write_report(results)


if __name__ == "__main__":
    main()
