"""Image preprocessing + MediaPipe pose landmark detection.

Pipeline for every frame:
    BGR frame -> (optional) denoise / CLAHE / gamma -> RGB -> PoseLandmarker
    -> 33 landmarks in pixel coordinates (+ visibility score per landmark)
"""
import os
import sys

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions


def resource_path(relative):
    """Path that works both from source and from the PyInstaller EXE."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative)


MODEL_PATH = resource_path(os.path.join("models", "pose_landmarker_full.task"))

# Landmark indices (MediaPipe BlazePose topology, 33 points)
LM = {name: idx.value for name, idx in vision.PoseLandmark.__members__.items()}

# Bones drawn on the skeleton overlay (body only, face points skipped)
SKELETON = [
    ("LEFT_SHOULDER", "RIGHT_SHOULDER"), ("LEFT_HIP", "RIGHT_HIP"),
    ("LEFT_SHOULDER", "LEFT_HIP"), ("RIGHT_SHOULDER", "RIGHT_HIP"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"), ("LEFT_ELBOW", "LEFT_WRIST"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"), ("RIGHT_ELBOW", "RIGHT_WRIST"),
    ("LEFT_HIP", "LEFT_KNEE"), ("LEFT_KNEE", "LEFT_ANKLE"),
    ("RIGHT_HIP", "RIGHT_KNEE"), ("RIGHT_KNEE", "RIGHT_ANKLE"),
    ("LEFT_ANKLE", "LEFT_FOOT_INDEX"), ("RIGHT_ANKLE", "RIGHT_FOOT_INDEX"),
]


# ---------------------------------------------------------------- preprocessing
def apply_clahe(bgr, clip_limit=2.0, tile=8):
    """Contrast Limited Adaptive Histogram Equalization on the L channel (LAB),
    so contrast improves without shifting colours."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def apply_gamma(bgr, gamma):
    """Power-law transform s = 255 * (r/255)^(1/gamma) via a lookup table.
    gamma > 1 brightens dark images, gamma < 1 darkens bright ones."""
    table = (np.linspace(0, 1, 256) ** (1.0 / gamma) * 255).astype(np.uint8)
    return cv2.LUT(bgr, table)


def preprocess(bgr, denoise=False, clahe=False, gamma=1.0):
    out = bgr
    if denoise:
        out = cv2.GaussianBlur(out, (5, 5), 0)
    if clahe:
        out = apply_clahe(out)
    if abs(gamma - 1.0) > 1e-3:
        out = apply_gamma(out, gamma)
    return out


def resize_max(bgr, max_side=960):
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return bgr
    return cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- detection
class PoseDetector:
    """Wraps two PoseLandmarkers: IMAGE mode for photos, VIDEO mode for
    webcam/video (VIDEO mode tracks between frames, so it is faster and steadier)."""

    def __init__(self, model_path=MODEL_PATH):
        # Pass the model as bytes, not a path: the C library receives paths as
        # byte strings, which breaks on Windows usernames with e.g. Turkish letters.
        with open(model_path, "rb") as f:
            self.model_bytes = f.read()
        self._image = self._make(vision.RunningMode.IMAGE)
        self._video = self._make(vision.RunningMode.VIDEO)
        self._last_ts = -1

    def _make(self, mode):
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=self.model_bytes),
            running_mode=mode,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return vision.PoseLandmarker.create_from_options(opts)

    def detect(self, bgr, timestamp_ms=None):
        """Returns (points, visibility) or (None, None) if no person found.
        points: (33, 2) float array in pixel coordinates."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if timestamp_ms is None:
            result = self._image.detect(image)
        else:
            # VIDEO mode requires strictly increasing timestamps
            timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = timestamp_ms
            result = self._video.detect_for_video(image, timestamp_ms)

        if not result.pose_landmarks:
            return None, None
        h, w = bgr.shape[:2]
        lms = result.pose_landmarks[0]
        points = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float32)
        vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in lms],
                       dtype=np.float32)
        return points, vis

    def reset_video(self):
        """Call when a new video/webcam stream starts."""
        self._video.close()
        self._video = self._make(vision.RunningMode.VIDEO)
        self._last_ts = -1

    def close(self):
        self._image.close()
        self._video.close()
