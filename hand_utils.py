"""Shared helpers: webcam, hand detection, features, drawing, Bangla text."""
import functools
import json
import os
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
LABELS_FILE = ROOT / "labels.json"
SIGNS_DIR = ROOT / "assets" / "signs"   # sign_XX.png = example photo of sign XX
NUM_FEATURES = 63  # 21 hand points x (x, y, z)

# Lines between the 21 hand points (only for drawing)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),                    # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),                    # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),               # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),             # ring finger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),   # pinky + palm
]


HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")


def ensure_hand_model():
    """Download the MediaPipe hand model (7.8 MB) into models/ if it is missing."""
    if HAND_MODEL.exists():
        return
    import urllib.request
    print("Downloading the MediaPipe hand model (7.8 MB)...")
    HAND_MODEL.parent.mkdir(parents=True, exist_ok=True)
    tmp = HAND_MODEL.with_suffix(".part")
    with urllib.request.urlopen(HAND_MODEL_URL, timeout=120) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(HAND_MODEL)


def create_landmarker(video_mode=False):
    """Load MediaPipe Hand Landmarker (finds 21 points on one hand).

    video_mode=False (default): find the hand fresh in every frame. This is how the
    BdSL47 points were made, and it scored better (42/47 vs 39/47 example photos).
    video_mode=True: follow the hand from frame to frame. About 2x faster, but its
    points are a bit different from BdSL47's.
    """
    if not HAND_MODEL.exists():
        try:
            ensure_hand_model()
        except OSError as err:
            sys.exit(f"Model file not found: {HAND_MODEL} (download failed: {err})\n"
                     "Download hand_landmarker.task into the models/ folder (README, step 0.4).")
    # Pass the model as bytes, not as a path: MediaPipe cannot open paths with
    # non-English characters on Windows (this project folder has "—" in its name).
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=HAND_MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


class Clock:
    """Gives increasing timestamps in ms. VIDEO mode needs a new, bigger one every frame."""

    def __init__(self):
        self.last = -1

    def now_ms(self):
        self.last = max(int(time.monotonic() * 1000), self.last + 1)
        return self.last


def detect_hand(landmarker, frame_bgr, timestamp_ms=None):
    """Return the 21 points of the first hand, or None if no hand."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    if timestamp_ms is None:
        result = landmarker.detect(image)                         # IMAGE mode
    else:
        result = landmarker.detect_for_video(image, timestamp_ms)  # VIDEO mode
    return result.hand_landmarks[0] if result.hand_landmarks else None


def read_image(path):
    """cv2.imread that also works with non-English folder names (Windows). None if it fails."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def landmarks_to_array(hand):
    """21 MediaPipe points -> numpy array of shape (21, 3)."""
    return np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)


def to_features(points, width, height):
    """(21, 3) points -> 63 numbers.

    The result does not change when the hand moves around the screen
    or comes closer/farther. Only the hand SHAPE stays.
    """
    pts = np.asarray(points, dtype=np.float32).copy()
    pts[:, 0] *= width    # x: 0..1 -> pixels
    pts[:, 1] *= height   # y: 0..1 -> pixels
    pts[:, 2] *= width    # z uses about the same scale as x
    pts -= pts[0]         # wrist (point 0) becomes (0, 0, 0)
    scale = max(float(np.abs(pts[:, :2]).max()), 1e-6)
    return (pts / scale).flatten()   # x and y are now between -1 and 1


SHAPE_FEATURES_VERSION = "shape-v1"   # web/bdsl.js shapeFeatures() must give the same numbers
_FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
_TIPS = [4, 8, 12, 16, 20]
_THUMB_TO = [5, 6, 9, 10, 13, 17]


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def shape_features(features):
    """63 numbers -> 63 numbers + extra numbers that describe the hand shape.

    Extra: how much each finger joint bends, how far fingers spread, distances
    between finger tips (divided by palm size), and which way the hand points.
    These are the same for big and small hands, so the model works better for
    new people. They are computed from the 63 numbers, so the CSV files stay the same.
    """
    X = np.asarray(features, dtype=np.float64)
    single = X.ndim == 1
    X = X.reshape(-1, NUM_FEATURES)
    P = X.reshape(-1, 21, 3)
    cols = [X]
    for ch in _FINGERS:                                     # bend of each finger joint
        for a, b, c in zip(ch, ch[1:], ch[2:]):
            cols.append(np.sum(_unit(P[:, a] - P[:, b]) * _unit(P[:, c] - P[:, b]), axis=1, keepdims=True))
    for f1, f2 in zip(_FINGERS, _FINGERS[1:]):              # spread between neighbour fingers
        cols.append(np.sum(_unit(P[:, f1[2]] - P[:, f1[1]]) * _unit(P[:, f2[2]] - P[:, f2[1]]),
                           axis=1, keepdims=True))
    palm = np.linalg.norm(P[:, 9], axis=1, keepdims=True) + 1e-6   # wrist -> middle finger base
    for i, a in enumerate(_TIPS):
        for b in _TIPS[i + 1:]:
            cols.append(np.linalg.norm(P[:, a] - P[:, b], axis=1, keepdims=True) / palm)
    for t in _TIPS:
        cols.append(np.linalg.norm(P[:, t], axis=1, keepdims=True) / palm)
    for k in _THUMB_TO:
        cols.append(np.linalg.norm(P[:, 4] - P[:, k], axis=1, keepdims=True) / palm)
    cols.append(_unit(P[:, 9]))                              # direction the hand points
    cols.append(_unit(np.cross(P[:, 5], P[:, 17])))          # direction the palm faces
    out = np.hstack(cols)
    return out[0] if single else out


def mirror_features(features):
    """Left hand <-> right hand (flip x)."""
    pts = np.asarray(features, dtype=np.float32).reshape(-1, 21, 3).copy()
    pts[:, :, 0] *= -1
    return pts.reshape(np.shape(features))


def draw_hand(frame, hand):
    """Draw the 21 points and the lines between them."""
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in hand]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 140, 255), -1)


def find_font_file():
    """Path of a Bangla font: fonts/ folder first, then Windows fonts. None if not found."""
    font_dir = ROOT / "fonts"
    local = sorted(font_dir.glob("*.tt[fc]")) + sorted(font_dir.glob("*.otf"))
    windows = [Path("C:/Windows/Fonts") / n for n in ("Nirmala.ttc", "Nirmala.ttf", "vrinda.ttf")]
    for path in local + windows:
        if path.exists():
            return path
    return None


def load_font(size):
    """Find a Bangla font. OpenCV cannot draw Bangla, so we use Pillow + this font."""
    path = find_font_file()
    if path is not None:
        return ImageFont.truetype(str(path), size)
    print("WARNING: no Bangla font found. Put a Bangla .ttf file in the fonts/ folder.")
    return ImageFont.load_default(size=size)


# Pillow on Windows has no text shaping ("raqm"), so it cannot attach the dot (nukta)
# to য/ড/ঢ. These one-letter forms of য় ড় ঢ় look right without shaping.
_DISPLAY_FIX = {"য়": "য়", "ড়": "ড়", "ঢ়": "ঢ়"}


@functools.lru_cache(maxsize=None)
def _latin_font(size):
    """Bangla fonts often have no '/', ':' or 0-9. Pillow's own font has them."""
    return ImageFont.load_default(size=size)


def _text_runs(text, font):
    """Split text into [run, font] parts: Bangla letters -> Bangla font, the rest -> Latin font."""
    for decomposed, single in _DISPLAY_FIX.items():
        text = text.replace(decomposed, single)
    latin = _latin_font(int(getattr(font, "size", 20)))
    runs = []
    for ch in text:
        if ch == " " and runs:
            f = runs[-1][1]                                   # a space joins the current part
        else:
            f = font if ("ঀ" <= ch <= "৿" or ch in "‌‍ ") else latin
        if runs and runs[-1][1] is f:
            runs[-1][0] += ch
        else:
            runs.append([ch, f])
    return runs


def text_width(text, font):
    """Width in pixels of text drawn by draw_texts()."""
    return sum(f.getlength(run) for run, f in _text_runs(text, font))


def draw_texts(frame, items):
    """Draw Bangla (or any) text on a frame.

    items = [(text, (x, y), font, (B, G, R)), ...]
    """
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for text, (x, y), font, (b, g, r) in items:
        baseline = y + font.getmetrics()[0]                   # both fonts sit on the same line
        for run, f in _text_runs(text, font):
            draw.text((x, baseline), run, font=f, fill=(r, g, b), anchor="ls")
            x += f.getlength(run)
    frame[:] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def load_labels():
    """labels.json -> {37: '০', 38: '১', ...}"""
    with open(LABELS_FILE, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def typed_text(label_text):
    """What to type for a sign.

    Some BdSL signs stand for several letters, e.g. "অ/য়" or "শ/ষ/স".
    The screen shows all of them; we type the first one.
    """
    return label_text.split("/")[0] if label_text else label_text


def sign_photo(label, width=160):
    """Small example photo of a sign (from the BdSL47 paper), or None."""
    path = SIGNS_DIR / f"sign_{label:02d}.png"
    img = read_image(path) if path.exists() else None
    if img is None:
        return None
    return cv2.resize(img, (width, width * img.shape[0] // img.shape[1]))


def open_camera(index=0, width=640, height=480):
    """Open the laptop webcam (DirectShow on Windows opens faster)."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        sys.exit("Cannot open the webcam. Close Zoom/Meet/Camera app, or try --camera 1")
    return cap
