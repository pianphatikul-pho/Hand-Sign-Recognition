"""Shared helpers: hand tracking (MediaPipe), feature extraction and drawing."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"
CLASSIFIER_PATH = MODELS_DIR / "sign_classifier.pkl"
DATA_PATH = DATA_DIR / "my_signs.csv"  # samples you record with collect.py
# Every data/*.csv is used for training. Row format:
#   label, hand ("Left"/"Right"/"" if unknown), aspect (frame width/height, 0 if unknown), 63 raw x/y/z values
ROW_LEN = 3 + 63

LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Special labels that are not typed literally.
SPACE = "space"
DELETE = "del"

HAND_CONNECTIONS = [
    (c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS
]


def ensure_landmarker_model() -> Path:
    """Download MediaPipe's hand landmark model on first run."""
    if LANDMARKER_PATH.exists():
        return LANDMARKER_PATH
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand landmark model to {LANDMARKER_PATH} ...")
    tmp = LANDMARKER_PATH.with_suffix(".part")
    try:
        urllib.request.urlretrieve(LANDMARKER_URL, tmp)
    except Exception as exc:  # network / SSL problems
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Could not download the hand model ({exc}).\n"
            f"Download it manually from:\n  {LANDMARKER_URL}\n"
            f"and save it as:\n  {LANDMARKER_PATH}"
        )
    tmp.rename(LANDMARKER_PATH)
    return LANDMARKER_PATH


class HandTracker:
    """Wraps MediaPipe HandLandmarker in VIDEO mode (one call per frame)."""

    def __init__(self, num_hands: int = 1):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_landmarker_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray):
        """Return (landmarks, handedness) for the first hand, or (None, None).

        landmarks is a (21, 3) array of normalized x, y, z.
        handedness is "Left" or "Right" (assumes a mirrored, selfie-style frame).
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_ts:  # timestamps must strictly increase
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None, None
        lm = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
        handedness = result.handedness[0][0].category_name if result.handedness else "Right"
        return lm, handedness

    def close(self):
        self._landmarker.close()


def landmarks_to_features(
    lm: np.ndarray, handedness: str | None, aspect: float, mirror: bool = False
) -> np.ndarray:
    """Turn 21 landmarks into a position/scale-invariant 63-value feature vector.

    - x rescaled by the frame's width/height so the hand shape isn't stretched
    - wrist moved to the origin (position in the frame doesn't matter)
    - scaled by hand size (distance to the camera doesn't matter)
    - left hands mirrored so either hand can sign (`mirror` flips once more,
      used for training augmentation)
    """
    pts = np.asarray(lm, dtype=np.float32).reshape(21, 3).copy()
    pts[:, 0] *= aspect
    pts -= pts[0]
    if (handedness == "Left") != mirror:
        pts[:, 0] *= -1
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 0:
        pts /= scale
    return pts.flatten()


def draw_hand(img: np.ndarray, lm: np.ndarray, color=(0, 220, 120)) -> None:
    h, w = img.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 4, color, 1, cv2.LINE_AA)


def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thickness=2):
    """Text with a dark outline so it's readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def open_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera {index}. On macOS, allow camera access for your "
            "terminal app in System Settings > Privacy & Security > Camera, then retry."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    return cap
