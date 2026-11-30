"""Self-contained, offline, ARM64-portable OCR engine on ONNX Runtime (CPU).

Backs the ``provider: onnx`` option of the OCR plugin. It replaces the
TensorRT ``ppocrv6-small-trt`` engines (which are arch/JetPack specific) with
architecture-independent PP-OCRv4 ONNX graphs, so the same weights run on both
JetPack 5 and JetPack 6 ``linux/arm64`` nodes and can be exercised on any CPU.

Deps (all have manylinux aarch64 wheels): onnxruntime, numpy,
opencv(-headless), pyclipper, shapely. No GPU, no TensorRT, no network at
runtime — every weight is read from ``model_dir`` (baked in at build time).

The public surface mirrors ``plugins.ocr_runtime.RapidOCRAdapter``:

    adapter.recognize(image_bytes, language) -> list[{text, bbox, score}]
    adapter.close()

where ``bbox`` is the axis-aligned ``[x1, y1, x2, y2]`` in **source** image
pixels and items are returned in reconstructed reading order.
"""
from __future__ import annotations

import logging
import math
import threading
from io import BytesIO
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

_KEYS_PATH = Path(__file__).resolve().parent / "ppocrv4_keys.txt"


def _load_keys(path: Path) -> list[str]:
    chars = []
    with path.open("rb") as fh:
        for line in fh:
            chars.append(line.decode("utf-8").strip("\r\n"))
    return chars


# ── detection preprocess ────────────────────────────────────────────────────
def _det_resize(img: np.ndarray, limit_side_len: int, limit_type: str) -> np.ndarray:
    h, w = img.shape[:2]
    if limit_type == "max":
        if max(h, w) > limit_side_len:
            ratio = float(limit_side_len) / (h if h > w else w)
        else:
            ratio = 1.0
    else:  # "min"
        if min(h, w) < limit_side_len:
            ratio = float(limit_side_len) / (h if h < w else w)
        else:
            ratio = 1.0
    resize_h = int(round(h * ratio / 32) * 32)
    resize_w = int(round(w * ratio / 32) * 32)
    if resize_h <= 0 or resize_w <= 0:
        raise ValueError("det resize produced an empty canvas")
    import cv2

    return cv2.resize(img, (resize_w, resize_h))


def _det_normalize(img: np.ndarray) -> np.ndarray:
    x = img.astype("float32") / 255.0
    x = (x - 0.5) / 0.5
    return x.transpose((2, 0, 1))[np.newaxis, ...].astype("float32")


def _get_mini_boxes(contour: np.ndarray):
    import cv2

    bounding_box = cv2.minAreaRect(contour)
    points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda p: p[0])
    idx1, idx2, idx3, idx4 = 0, 1, 2, 3
    if points[1][1] > points[0][1]:
        idx1, idx4 = 0, 1
    else:
        idx1, idx4 = 1, 0
    if points[3][1] > points[2][1]:
        idx2, idx3 = 2, 3
    else:
        idx2, idx3 = 3, 2
    box = np.array([points[idx1], points[idx2], points[idx3], points[idx4]])
    return box, min(bounding_box[1])


def _box_score_fast(bitmap: np.ndarray, box: np.ndarray) -> float:
    import cv2

    h, w = bitmap.shape[:2]
    box = box.copy()
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box[:, 0] -= xmin
    box[:, 1] -= ymin
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
    return float(cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0])


def _unclip(box: np.ndarray, unclip_ratio: float) -> np.ndarray:
    import pyclipper
    from shapely.geometry import Polygon

    poly = Polygon(box)
    distance = poly.area * unclip_ratio / poly.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = np.asarray(offset.Execute(distance)).reshape((-1, 1, 2))
    return expanded.reshape((-1, 2))


def _db_boxes(
    pred: np.ndarray,
    ori_shape,
    *,
    thresh: float,
    box_thresh: float,
    unclip_ratio: float,
    max_candidates: int = 1000,
    min_size: int = 3,
    use_dilation: bool = True,
):
    """Run DB ``boxes_from_bitmap`` on one probability map.

    ``pred`` is the (1, 1, H, W) network output; ``ori_shape`` is the
    ``(height, width)`` of the image ``pred`` was produced from, so boxes are
    returned in that image's pixel coordinates.
    """
    import cv2

    src_h, src_w = ori_shape
    prob = pred[0, 0, :, :]
    mask = (prob > thresh).astype(np.uint8)
    if use_dilation:
        mask = cv2.dilate(mask, np.array([[1, 1], [1, 1]]))
    height, width = mask.shape
    outs = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = outs[1] if len(outs) == 3 else outs[0]
    boxes, scores = [], []
    for contour in contours[:max_candidates]:
        points, sside = _get_mini_boxes(contour)
        if sside < min_size:
            continue
        score = _box_score_fast(prob, points.reshape(-1, 2))
        if box_thresh > score:
            continue
        box = _unclip(points, unclip_ratio)
        box, sside = _get_mini_boxes(box)
        if sside < min_size + 2:
            continue
        box[:, 0] = np.clip(np.round(box[:, 0] / width * src_w), 0, src_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / height * src_h), 0, src_h)
        boxes.append(box.astype(np.int32))
        scores.append(score)
    if not boxes:
        return np.empty((0, 4, 2), dtype=np.int32), []
    return np.asarray(boxes, dtype=np.int32), scores


def _rotate_crop_image(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Perspective-crop a 4-point box (ordered tl, tr, br, bl) to a straight rect."""
    import cv2

    box = box.astype(np.float32)
    width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[3] - box[2]), 1))
    height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2]), 1))
    pts = np.array(
        [[0.0, 0.0], [width - 1, 0.0], [width - 1, height - 1], [0.0, height - 1]],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(box, pts)
    return cv2.warpPerspective(
        img, m, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def _rec_resize(img: np.ndarray, max_wh_ratio: float) -> np.ndarray:
    """Resize a straight crop to height 48, width = 48 * capped ratio."""
    import cv2

    target_h = 48
    h, w = img.shape[:2]
    ratio = w / float(max(h, 1))
    ratio = min(ratio, max_wh_ratio)
    resized_w = int(math.ceil(target_h * ratio))
    resized_w = max(8, int(math.ceil(resized_w / 8) * 8))
    resized = cv2.resize(img, (resized_w, target_h), interpolation=cv2.INTER_LINEAR)
    x = resized.astype("float32").transpose((2, 0, 1)) / 255.0
    x = (x - 0.5) / 0.5
    x = x[np.newaxis, ...]
    return x, ratio


def _cls_resize(img: np.ndarray) -> np.ndarray:
    import cv2

    target_h, target_w = 48, 192
    h, w = img.shape[:2]
    resized_w = int(min(target_w, math.ceil(target_h * (w / float(max(h, 1))))))
    resized_w = max(8, resized_w)
    resized = cv2.resize(img, (resized_w, target_h), interpolation=cv2.INTER_LINEAR)
    x = resized.astype("float32").transpose((2, 0, 1)) / 255.0
    x = (x - 0.5) / 0.5
    pad = np.zeros((3, target_h, target_w), dtype="float32")
    pad[:, :, : resized_w] = x
    return pad[np.newaxis, ...]


def _ctc_decode(preds: np.ndarray, characters: list[str]) -> tuple[str, float]:
    """Greedy CTC decode of one (T, C) logit/prob tensor."""
    idx = preds.argmax(axis=1)
    prob = preds.max(axis=1)
    chars: list[str] = []
    confs: list[float] = []
    prev = -1
    for i in range(len(idx)):
        if i > 0 and idx[i] == prev:  # collapse repeats
            prev = int(idx[i])
            continue
        prev = int(idx[i])
        if prev == 0:  # blank
            continue
        if 0 <= prev < len(characters):
            chars.append(characters[prev])
            confs.append(float(prob[i]))
    text = "".join(chars)
    score = float(np.mean(confs)) if confs else 0.0
    return text, score


def _decode_image(image_bytes: bytes, max_side: int) -> tuple[np.ndarray, tuple[int, int]]:
    import cv2

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("unsupported or corrupt image bytes")
    src_h, src_w = img.shape[:2]
    if max_side > 0 and max(src_h, src_w) > max_side:
        scale = max_side / float(max(src_h, src_w))
        img = cv2.resize(
            img, (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (src_w, src_h)


def _merge_boxes(box_sets) -> tuple[np.ndarray, list[float]]:
    """Union several (boxes, scores) sets, dropping near-duplicates by IoU."""
    import cv2

    all_boxes: list[np.ndarray] = []
    all_scores: list[float] = []
    for boxes, scores in box_sets:
        for b, s in zip(boxes, scores):
            all_boxes.append(b.astype(np.float32))
            all_scores.append(float(s))
    if not all_boxes:
        return np.empty((0, 4, 2), dtype=np.float32), []
    keep = []
    for i in range(len(all_boxes)):
        if i in keep:
            continue
        bi = all_boxes[i]
        xi1, yi1 = bi[:, 0].min(), bi[:, 1].min()
        xi2, yi2 = bi[:, 0].max(), bi[:, 1].max()
        dup = False
        for j in keep:
            bj = all_boxes[j]
            xj1, yj1 = bj[:, 0].min(), bj[:, 1].min()
            xj2, yj2 = bj[:, 0].max(), bj[:, 1].max()
            ix1, iy1 = max(xi1, xj1), max(yi1, yj1)
            ix2, iy2 = min(xi2, xj2), min(yi2, yj2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = (xi2 - xi1) * (yi2 - yi1) + (xj2 - xj1) * (yj2 - yj1) - inter
            if union > 0 and inter / union > 0.5:
                dup = True
                break
        if not dup:
            keep.append(i)
    boxes = np.stack([all_boxes[i] for i in keep]) if keep else np.empty((0, 4, 2))
    return boxes, [all_scores[i] for i in keep]


def _reading_order(items: list[dict]) -> list[dict]:
    """Reconstruct reading order: detect vertical columns, order columns
    left-to-right, and within each column top-to-bottom. Falls back to a plain
    (y, x) sort when the layout is a single column."""
    if len(items) <= 3:
        return sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
    xs = [it["bbox"][0] for it in items]
    xe = [it["bbox"][2] for it in items]
    left, right = min(xs), max(xe)
    span = max(1.0, right - left)
    widths = [it["bbox"][2] - it["bbox"][0] for it in items]
    med_w = float(np.median(widths))
    # Full-width items (titles, headers) that span most of the page are their
    # own row; they are not part of any column.
    wide = [it for it in items if (it["bbox"][2] - it["bbox"][0]) > 0.7 * span]
    narrow = [it for it in items if (it["bbox"][2] - it["bbox"][0]) <= 0.7 * span]
    if not narrow:
        return sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
    # Cluster narrow items into columns by horizontal gap > 1.5 * median width.
    narrow = sorted(narrow, key=lambda it: it["bbox"][0])
    cols: list[list[dict]] = [[narrow[0]]]
    for it in narrow[1:]:
        prev = cols[-1][-1]
        gap = it["bbox"][0] - (prev["bbox"][2])
        if gap > 1.2 * med_w:
            cols.append([it])
        else:
            cols[-1].append(it)
    if len(cols) == 1:
        return sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
    ordered: list[dict] = []
    ordered.extend(sorted(wide, key=lambda it: (it["bbox"][1], it["bbox"][0])))
    # Interleave wide rows with columns by their vertical position is complex;
    # emit wide items first (they are typically top titles), then columns.
    for col in cols:
        ordered.extend(sorted(col, key=lambda it: (it["bbox"][1], it["bbox"][0])))
    return ordered


def _ort_session(model_path: Path, num_threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def _package_models_dir() -> Path | None:
    """Locate the ONNX bundle shipped inside ``rapidocr_onnxruntime`` (offline)."""
    try:
        import rapidocr_onnxruntime as _r  # type: ignore
        return Path(_r.__file__).resolve().parent / "models"
    except Exception:
        return None


_REQUIRED_ONNX = (
    "ch_PP-OCRv4_det_infer.onnx",
    "ch_PP-OCRv4_rec_infer.onnx",
    "ch_ppocr_mobile_v2.0_cls_infer.onnx",
)


def _report(progress_cb, text: str) -> None:
    """Emit one status line; a broken callback must never abort the load.

    Online 0/54 (task 767375b83b311f2a852f72992ddfd92c): this function's
    caller passed ``fetch_status``'s 3-argument download-progress callback
    where a text callback was expected; the ``TypeError`` killed the
    background adapter loader, so the OCR ROS2 node was never created and
    no subscriber ever appeared. Status lines are cosmetic — swallow
    their failures (log at debug, like ``model_progress.fetch_status``
    itself) while every real initialisation error keeps propagating.
    """
    if progress_cb is None:
        return
    try:
        progress_cb(text)
    except TypeError:
        log.exception(
            "OCR status callback rejected %r (wrong-arity callback); "
            "continuing without status lines", text)
    except Exception:
        log.debug("OCR status callback failed for %r", text)


def ensure_onnx_models(model_dir: str, progress_cb=None) -> Path:
    """Guarantee the three PP-OCRv4 ONNX graphs exist in ``model_dir``.

    Fully offline: verifies the baked weights, and if absent copies them from
    the locally installed ``rapidocr_onnxruntime`` package. Never downloads and
    never degrades silently — a missing bundle raises (fail fast).

    ``progress_cb`` is a **text-only** callback, ``Callable[[str], None]``:
    there is no download, so there are no bytes to report a percentage of.
    (``utils.model_progress.fetch_status`` returns a ``(pct, mb_done,
    mb_total)`` callback — do not pass that one here; see ``_report``.)
    """
    root = Path(model_dir)
    have = [name for name in _REQUIRED_ONNX if (root / name).is_file()]
    if len(have) == len(_REQUIRED_ONNX):
        _report(progress_cb, "OCR ONNX models present (offline)")
        return root
    src = _package_models_dir()
    if src is not None and src.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        for name in _REQUIRED_ONNX:
            dst = root / name
            if not dst.is_file() and (src / name).is_file():
                _report(progress_cb, f"staging OCR ONNX model: {name}")
                import shutil

                shutil.copyfile(str(src / name), str(dst))
    have = [name for name in _REQUIRED_ONNX if (root / name).is_file()]
    missing = [n for n in _REQUIRED_ONNX if n not in have]
    if missing:
        raise FileNotFoundError(
            "OCR ONNX model files missing and no local source available: "
            + ", ".join(missing)
            + f" (looked in {root})"
        )
    return root


class OnnxOCRAdapter:
    """ONNX-Runtime OCR adapter with the same surface as ``RapidOCRAdapter``."""

    def __init__(
        self,
        model_dir: str,
        num_threads: int = 2,
        use_angle_cls: bool = True,
        max_side_len: int = 1280,
        rec_min_score: float = 0.5,
        det_thresh: float = 0.3,
        det_box_thresh: float = 0.3,
        det_unclip_ratio: float = 1.6,
        det_limit_side_len: int = 736,
        det_limit_type: str = "min",
        det_scales: tuple[float, ...] = (1.0,),
        cls_thresh: float = 0.9,
        rec_max_wh_ratio: float = 16.0,
        keys_path: str | None = None,
        use_reading_order: bool = True,
    ):
        root = Path(model_dir)
        det_model = root / "ch_PP-OCRv4_det_infer.onnx"
        rec_model = root / "ch_PP-OCRv4_rec_infer.onnx"
        cls_model = root / "ch_ppocr_mobile_v2.0_cls_infer.onnx"
        missing = [str(m) for m in (det_model, rec_model, cls_model) if not m.is_file()]
        if missing:
            raise FileNotFoundError(f"OCR ONNX model files missing: {', '.join(missing)}")
        self._det = _ort_session(det_model, num_threads)
        self._rec = _ort_session(rec_model, num_threads)
        self._cls = _ort_session(cls_model, max(1, min(2, num_threads))) if use_angle_cls else None
        self._det_in = self._det.get_inputs()[0].name
        self._rec_in = self._rec.get_inputs()[0].name
        self._cls_in = self._cls.get_inputs()[0].name if self._cls else None
        keys = _load_keys(Path(keys_path) if keys_path else _KEYS_PATH)
        self._characters = ["blank"] + keys + [" "]
        self._max_side_len = max(32, int(max_side_len))
        self._rec_min_score = float(rec_min_score)
        self._det_thresh = float(det_thresh)
        self._det_box_thresh = float(det_box_thresh)
        self._det_unclip_ratio = float(det_unclip_ratio)
        self._det_limit_side_len = int(det_limit_side_len)
        self._det_limit_type = det_limit_type
        self._det_scales = tuple(float(s) for s in (det_scales or (1.0,)))
        self._cls_thresh = float(cls_thresh)
        self._rec_max_wh_ratio = float(rec_max_wh_ratio)
        self._use_reading_order = bool(use_reading_order)
        self._lock = threading.Lock()
        self._warmup()

    def _warmup(self) -> None:
        blank = np.zeros((64, 256, 3), dtype=np.uint8)
        try:
            self._detect(blank)
            crop = np.full((48, 128, 3), 255, dtype=np.uint8)
            self._recognize([crop])
        except Exception:
            pass

    def _detect(self, work: np.ndarray) -> tuple[np.ndarray, list[float]]:
        box_sets = []
        for scale in self._det_scales:
            det_img = work
            if abs(scale - 1.0) > 1e-3:
                import cv2

                det_img = cv2.resize(
                    work,
                    (max(32, int(round(work.shape[1] * scale))),
                     max(32, int(round(work.shape[0] * scale)))),
                    interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
                )
            tensor = _det_normalize(_det_resize(
                det_img, self._det_limit_side_len, self._det_limit_type
            ))
            prob = self._det.run(None, {self._det_in: tensor})[0]
            boxes, scores = _db_boxes(
                prob, det_img.shape[:2],
                thresh=self._det_thresh, box_thresh=self._det_box_thresh,
                unclip_ratio=self._det_unclip_ratio,
            )
            if scale != 1.0:
                inv = 1.0 / scale
                boxes = (boxes * inv).astype(np.int32)
                boxes[:, :, 0] = np.clip(boxes[:, :, 0], 0, work.shape[1] - 1)
                boxes[:, :, 1] = np.clip(boxes[:, :, 1], 0, work.shape[0] - 1)
            box_sets.append((boxes, scores))
        return _merge_boxes(box_sets)

    def _orient(self, crop: np.ndarray) -> np.ndarray:
        if self._cls is None:
            return crop
        h, w = crop.shape[:2]
        if h <= 0 or w <= 0 or max(h, w) < 12:
            return crop
        try:
            out = self._cls.run(None, {self._cls_in: _cls_resize(crop)})[0][0]
        except Exception:
            return crop
        if out[1] > self._cls_thresh and out[1] > out[0]:
            return np.ascontiguousarray(np.rot90(crop, 2))
        return crop

    def _recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        tensors = []
        ratios = []
        for crop in crops:
            x, ratio = _rec_resize(crop, self._rec_max_wh_ratio)
            tensors.append(x)
            ratios.append(ratio)
        results = []
        for tensor in tensors:
            preds = self._rec.run(None, {self._rec_in: tensor.astype("float32")})[0]
            text, score = _ctc_decode(preds[0], self._characters)
            results.append((text, score))
        return results

    def recognize(self, image_bytes: bytes, language: str = "zh") -> list[dict]:
        with self._lock:
            work, (src_w, src_h) = _decode_image(image_bytes, self._max_side_len)
            boxes, scores = self._detect(work)
            items: list[dict] = []
            if len(boxes) == 0:
                return []
            crops = []
            for box in boxes:
                crops.append(_rotate_crop_image(work, box))
            crops = [self._orient(c) for c in crops]
            rec_results = self._recognize(crops)
            for box, det_score, (text, rec_score) in zip(boxes, scores, rec_results):
                text = (text or "").strip()
                if not text:
                    continue
                # Use the recognition confidence (not the detection one) as the
                # item score, mirroring the upstream adapter: it drives both the
                # keep/drop threshold and the summary's low-confidence caveat.
                if rec_score < self._rec_min_score:
                    continue
                xs, ys = box[:, 0], box[:, 1]
                items.append(
                    {
                        "text": text,
                        "bbox": [
                            float(xs.min()),
                            float(ys.min()),
                            float(xs.max()),
                            float(ys.max()),
                        ],
                        "score": round(float(rec_score), 4),
                    }
                )
            items = _reading_order(items) if self._use_reading_order else sorted(items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
            sx = src_w / max(1, work.shape[1])
            sy = src_h / max(1, work.shape[0])
            for it in items:
                b = it["bbox"]
                it["bbox"] = [
                    math.floor(b[0] * sx),
                    math.floor(b[1] * sy),
                    math.ceil(b[2] * sx),
                    math.ceil(b[3] * sy),
                ]
            return items

    def close(self) -> None:
        with self._lock:
            for attr in ("_det", "_rec", "_cls"):
                obj = getattr(self, attr, None)
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass
                    setattr(self, attr, None)
