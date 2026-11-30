"""Regression coverage for the conditional SCRFD-10G recall path."""

from __future__ import annotations

import numpy as np

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (installs stubs, sys.path)

import plugins.face_runtime as face_runtime  # noqa: E402
from plugins.face_runtime import DetectedFace, FaceAnalyzer  # noqa: E402
from utils.cv2_compat import load_cv2  # noqa: E402


ANNA_KPS = np.array([
    [106.65, 118.01], [163.87, 127.85], [131.98, 160.63],
    [102.09, 186.03], [144.42, 194.51],
], dtype=np.float32)


def _face(score=0.6, bbox=(65.55, 47.07, 193.30, 230.16), kps=ANNA_KPS):
    return DetectedFace(bbox=bbox, det_score=score, kps=np.asarray(kps))


def _bare_analyzer():
    analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
    analyzer._cv2 = load_cv2()
    analyzer._det = object()
    analyzer._fallback_det = object()
    analyzer._det_input = "det-input"
    analyzer._fallback_det_input = "fallback-input"
    analyzer._det_outputs = ["score", "bbox", "kps"]
    analyzer._fallback_det_outputs = ["score", "bbox", "kps"]
    analyzer._det_size = (640, 640)
    analyzer._det_thresh = 0.5
    analyzer._fallback_det_thresh = 0.35
    analyzer._fallback_highres_thresh = 0.30
    analyzer._fallback_pad_fraction = 0.25
    analyzer._fallback_blur_min = 60.0
    return analyzer


def test_primary_detection_never_touches_the_fallback_detector():
    analyzer = _bare_analyzer()
    seen = []
    primary = _face(0.91)

    def fake_view(_bgr, session, *_args, **_kwargs):
        seen.append(session)
        return [primary] if session is analyzer._det else []

    analyzer._detect_view = fake_view
    faces = analyzer.detect(np.zeros((250, 250, 3), dtype=np.uint8))

    assert faces == [primary]
    assert seen == [analyzer._det]


def test_empty_primary_triggers_the_fallback_and_respects_max_faces():
    analyzer = _bare_analyzer()
    analyzer.align = lambda _bgr, _kps: np.zeros((112, 112, 3), dtype=np.uint8)
    analyzer.sharpness = lambda _crop: 100.0
    analyzer._fallback_geometry_ok = lambda *_args: True
    recovered = _face(0.62)
    seen = []

    def fake_view(_bgr, session, *_args, **_kwargs):
        seen.append(session)
        return [] if session is analyzer._det else [recovered]

    analyzer._detect_view = fake_view
    faces = analyzer.detect(np.zeros((250, 250, 3), dtype=np.uint8), max_faces=1)

    assert faces == [recovered]
    assert seen == [analyzer._det, analyzer._fallback_det, analyzer._fallback_det]


def test_highres_view_runs_only_until_a_candidate_clears_the_quality_gate():
    analyzer = _bare_analyzer()
    analyzer.align = lambda _bgr, _kps: np.zeros((112, 112, 3), dtype=np.uint8)
    analyzer.sharpness = lambda _crop: 100.0
    analyzer._fallback_geometry_ok = lambda *_args: True
    calls = []

    def fake_view(_bgr, _session, _input, _outputs, size, _thresh, **kwargs):
        calls.append((size, kwargs))
        return [_face(0.61)]

    analyzer._detect_view = fake_view
    faces = analyzer._fallback_faces(
        np.zeros((250, 250, 3), dtype=np.uint8), max_faces=0
    )

    assert [face.det_score for face in faces] == [0.61]
    assert [call[0] for call in calls] == [(640, 640), (640, 640)]
    assert calls[1][1]["pad_fraction"] == 0.25
    assert calls[1][1]["clahe"] is True


def test_highres_view_recovers_a_sub_threshold_640_candidate():
    analyzer = _bare_analyzer()
    analyzer.align = lambda _bgr, _kps: np.zeros((112, 112, 3), dtype=np.uint8)
    analyzer.sharpness = lambda _crop: 100.0
    analyzer._fallback_geometry_ok = lambda *_args: True
    calls = []

    def fake_view(_bgr, _session, _input, _outputs, size, _thresh, **kwargs):
        calls.append((size, kwargs))
        if size == (960, 960):
            return [_face(0.5327)]
        return [_face(0.4846)]

    analyzer._detect_view = fake_view
    faces = analyzer._fallback_faces(
        np.zeros((250, 250, 3), dtype=np.uint8), max_faces=0
    )

    assert [face.det_score for face in faces] == [0.5327]
    assert [call[0] for call in calls] == [(640, 640), (640, 640), (960, 960)]


def test_low_sharpness_candidate_is_not_returned_by_the_recall_path():
    analyzer = _bare_analyzer()
    analyzer.align = lambda _bgr, _kps: np.zeros((112, 112, 3), dtype=np.uint8)
    analyzer.sharpness = lambda _crop: 1.2
    analyzer._fallback_geometry_ok = lambda *_args: True
    calls = []

    def fake_view(_bgr, _session, _input, _outputs, size, _thresh, **_kwargs):
        calls.append(size)
        return [_face(0.8)] if size == (640, 640) else []

    analyzer._detect_view = fake_view
    faces = analyzer._fallback_faces(
        np.zeros((640, 640, 3), dtype=np.uint8), max_faces=0
    )

    assert faces == []
    assert calls == [(640, 640), (640, 640), (960, 960)]


def test_padding_and_clahe_coordinates_are_mapped_back_to_the_source():
    analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
    analyzer._cv2 = load_cv2()
    analyzer._nms_thresh = 0.4
    boxes = np.array([[100.0, 110.0, 300.0, 330.0]], dtype=np.float32)
    keypoints = np.array(
        [[[100.0, 110.0]] * 5], dtype=np.float32
    )
    seen = {}

    class _Session:
        def run(self, outputs, feed):
            seen["outputs"] = outputs
            seen["blob"] = next(iter(feed.values()))
            return [np.zeros((1, 1), dtype=np.float32)]

    def fake_decode(_outputs, _input_h, _input_w, _scale, _thresh, _nms):
        return boxes, keypoints, np.array([0.7], dtype=np.float32)

    original_decode = face_runtime.scrfd_decode.decode
    face_runtime.scrfd_decode.decode = fake_decode
    try:
        faces = analyzer._detect_view(
            np.zeros((250, 250, 3), dtype=np.uint8), _Session(),
            "input", ["output"], (640, 640), 0.35,
            pad_fraction=0.25, clahe=True,
        )
    finally:
        face_runtime.scrfd_decode.decode = original_decode

    assert seen["outputs"] == ["output"]
    assert seen["blob"].shape == (1, 3, 640, 640)
    assert faces[0].bbox == (38.0, 48.0, 238.0, 250.0)
    assert faces[0].kps.tolist() == [[38.0, 48.0]] * 5


def test_geometry_filter_pins_real_recalls_and_rejects_background_candidate():
    analyzer = _bare_analyzer()
    assert analyzer._fallback_geometry_ok(
        _face(0.8638, (66.61, 49.0, 197.11, 231.82)), 250, 250
    )
    assert analyzer._fallback_geometry_ok(
        _face(0.5327, (80.13, 62.03, 170.87, 191.25), np.array([
            [102.73, 115.01], [141.72, 120.12], [116.63, 141.32],
            [102.32, 158.23], [135.46, 162.24],
        ], dtype=np.float32)), 250, 250
    )
    background = _face(
        0.4749, (425.35, 0.0, 640.0, 331.83), np.array([
            [513.04, -54.30], [722.32, -46.44], [594.60, 67.07],
            [522.25, 167.98], [696.08, 173.52],
        ], dtype=np.float32),
    )
    assert not analyzer._fallback_geometry_ok(background, 640, 640)
