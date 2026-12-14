"""Face detection + embedding with two interchangeable backends.

- "arcface" (default): SCRFD detector + ArcFace (MobileFaceNet, w600k_mbf) from
  InsightFace's buffalo_s pack, run with onnxruntime. Models: models/buffalo_s/.
  NOTE: InsightFace's pretrained weights are licensed for non-commercial use only.
- "dlib": the face_recognition (dlib ResNet) pipeline.

Both expose: embed(path) -> list of L2-normalised vectors (one per face),
and distance(a, b) -> float (lower = more similar). Thresholds come from
the LFW benchmark in eval/benchmark.py (see docs/BENCHMARK.md).
"""
from __future__ import annotations

import threading
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import config

MODEL_DIR = config.PROJECT_ROOT / "models" / "buffalo_s"

# Default match thresholds, chosen from the LFW benchmark (docs/BENCHMARK.md).
# Both come from the LFW benchmark (eval/benchmark.py, docs/BENCHMARK.md):
#   threshold      - distance that maximises same/different accuracy -> "same face"
#   similar limit  - distance at which 1% of different-person pairs would pass -> "similar face"
# From eval/benchmark.py on LFW: best-accuracy threshold, and the distance below which
# 1% of stranger pairs fall (upper edge of the "similar face" band).
DEFAULT_THRESHOLDS = {"arcface": 0.79, "dlib": 0.62}
SIMILAR_LIMITS = {"arcface": 0.84, "dlib": 0.63}


def load_rgb(path) -> np.ndarray:
    """Load any image as RGB uint8, honouring EXIF rotation (phone photos)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


# --------------------------------------------------------------------------- ArcFace
_ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class ArcFaceBackend:
    name = "arcface"

    def __init__(self, det_size=640, det_thresh=0.5):
        import onnxruntime as ort

        det_path, rec_path = MODEL_DIR / "det_500m.onnx", MODEL_DIR / "w600k_mbf.onnx"
        if not det_path.exists() or not rec_path.exists():
            raise FileNotFoundError(
                f"ArcFace models missing in {MODEL_DIR}. Run: python scripts/download_models.py")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.det = ort.InferenceSession(str(det_path), opts, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(str(rec_path), opts, providers=["CPUExecutionProvider"])
        self.det_size, self.det_thresh = det_size, det_thresh
        self._anchor_cache: dict = {}
        self._lock = threading.Lock()  # onnxruntime sessions are thread-safe, cache is not

    # --- SCRFD detection (port of insightface/model_zoo/scrfd.py) ---
    def _anchors(self, h, w, stride):
        key = (h, w, stride)
        with self._lock:
            if key not in self._anchor_cache:
                centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
                centers = (centers * stride).reshape(-1, 2)
                self._anchor_cache[key] = np.repeat(centers, 2, axis=0)  # 2 anchors / location
            return self._anchor_cache[key]

    def detect(self, rgb: np.ndarray):
        """Return list of (score, bbox[4], kps[5,2]) in original image coordinates."""
        import cv2

        size = self.det_size
        h, w = rgb.shape[:2]
        scale = size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (size, size), (127.5, 127.5, 127.5),
                                     swapRB=False)
        outs = self.det.run(None, {self.det.get_inputs()[0].name: blob})
        if outs[0].ndim == 3:
            outs = [o[0] for o in outs]

        scores_all, boxes_all, kps_all = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            scores = outs[i].reshape(-1)
            boxes = outs[i + 3] * stride
            kps = outs[i + 6] * stride
            centers = self._anchors(size // stride, size // stride, stride)
            keep = np.where(scores >= self.det_thresh)[0]
            if not len(keep):
                continue
            c = centers[keep]
            b = boxes[keep]
            scores_all.append(scores[keep])
            boxes_all.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1],
                                       c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=-1))
            k = kps[keep].reshape(-1, 5, 2)
            kps_all.append(c[:, None, :] + k)

        if not scores_all:
            return []
        scores = np.concatenate(scores_all)
        boxes = np.concatenate(boxes_all) / scale
        kps = np.concatenate(kps_all) / scale
        keep = _nms(boxes, scores, 0.4)
        return [(float(scores[i]), boxes[i], kps[i]) for i in keep]

    def _embed_face(self, rgb, kps):
        import cv2

        m, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), _ARCFACE_DST, method=cv2.LMEDS)
        crop = cv2.warpAffine(rgb, m, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5),
                                     swapRB=False)
        v = self.rec.run(None, {self.rec.get_inputs()[0].name: blob})[0][0]
        return v / np.linalg.norm(v)

    def embed_array(self, rgb: np.ndarray, max_faces=5):
        faces = sorted(self.detect(rgb), key=lambda f: -f[0])[:max_faces]
        return [self._embed_face(rgb, kps) for _, _, kps in faces]

    @staticmethod
    def distance(a, b) -> float:
        return float(1.0 - np.dot(a, b))  # cosine distance, 0 = identical


def _nms(boxes, scores, thresh):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= thresh]
    return keep


# --------------------------------------------------------------------------- dlib
class DlibBackend:
    name = "dlib"

    def __init__(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pkg_resources deprecation in face_recognition_models
            import face_recognition
        self.fr = face_recognition

    def embed_array(self, rgb: np.ndarray, max_faces=5):
        return list(self.fr.face_encodings(rgb))[:max_faces]

    @staticmethod
    def distance(a, b) -> float:
        return float(np.linalg.norm(a - b))


# --------------------------------------------------------------------------- public API
@cache
def get_backend(name: str | None = None):
    name = (name or config.FACE_MODEL).lower()
    return ArcFaceBackend() if name == "arcface" else DlibBackend()


def threshold(name: str | None = None) -> float:
    name = (name or config.FACE_MODEL).lower()
    return config.FACE_TOLERANCE if config.FACE_TOLERANCE is not None else DEFAULT_THRESHOLDS[name]


def similar_limit(name: str | None = None) -> float:
    """Upper distance for a "similar face" (weaker signal than a match)."""
    name = (name or config.FACE_MODEL).lower()
    return max(SIMILAR_LIMITS[name], threshold(name))


def embed(path) -> list:
    try:
        return get_backend().embed_array(load_rgb(path))
    except Exception as e:
        print(f"[faces] could not process {Path(path).name}: {e}")
        return []


def best_distance(ref_embeddings, path) -> float | None:
    """Smallest distance between any reference face and any face in `path`."""
    cand = embed(path)
    if not ref_embeddings or not cand:
        return None
    backend = get_backend()
    return round(min(backend.distance(a, b) for a in ref_embeddings for b in cand), 4)


def compare_faces(img1_path, img2_path):
    """Return (is_match, distance) or (None, None) if a face is missing."""
    d = best_distance(embed(img1_path), img2_path)
    return (None, None) if d is None else (d < threshold(), d)
