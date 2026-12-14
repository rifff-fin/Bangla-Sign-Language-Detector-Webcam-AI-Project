# 🤟 Bangla Sign Language Detector (BdSL) — Webcam AI Project

> 📋 **Build status:** see [PROJECT_STATUS.md](PROJECT_STATUS.md): what is done, results, and what is left for you.
> ▶️ **Quick start:** double-click `start.bat` (or run `python start.py`) to open the conversation app in your browser. **All commands:** [HOW_TO_RUN.md](HOW_TO_RUN.md).

Show a Bangla hand sign to your laptop webcam → the app shows the Bangla letter or number → hold it for 1 second to type it.

**Built with:** Python · MediaPipe (hand points) · scikit-learn (your own model) · OpenCV (webcam) · VS Code

---

## 0. Why this project? (final decision)

I compared the 3 ideas. **Sign language wins.**

| Idea | Verdict | Why |
|---|---|---|
| **Bangla sign language detector** | ✅ **Build this** | You train your OWN model, it works well on a normal webcam, and it is useful + rare in Bangladesh |
| Sleep (drowsiness) detector | 🟡 Backup | Easy and reliable, but the main logic is one formula (eye open/close ratio). Almost no model training. Very common project. |
| Emotion detector | ❌ Skip | Very common. Often wrong on a webcam (a normal face shows as "sad"). A face does not always show the real feeling. You mostly reuse a ready-made model. |

**5 reasons it is the best:**

1. **Full AI pipeline** — you collect data → train → test → run live. You learn real ML, not just call a library.
2. **Light and fast** — MediaPipe turns each frame into 21 hand points. Your model learns from only 63 numbers, so training takes seconds on a CPU. No GPU needed.
3. **Stands out** — most tutorials do American Sign Language. Bangla is rare.
4. **A real dataset exists** — BdSL47: 47 one-hand, still (static) signs = 37 letters + 10 digits, 47,000 images from 10 people, free to use (CC BY 4.0).
5. **Easy to grow** — digits → letters → words → speech → web app.

> **Honest limit:** this reads finger-spelled letters and numbers. Full sign language also uses moving signs and the face. That is a later level (Step 7).

---

## 1. What you will build

- [ ] **Level 1 (first win):** 5 digit signs (১ ২ ৩ ৪ ৫), your hand
- [ ] **Level 2:** all 10 digits (০–৯) + word builder
- [ ] **Level 3:** 37 letters + BdSL47 data (works for other people too)
- [ ] **Level 4:** pick one extra (web version / Bangla speech / word signs)

**Rough plan:** Day 1 → Steps 0–2 · Day 2 → Steps 3–4 (Level 1 done) · Week 1 → Level 2 + Step 5 · Week 2 → Level 3

---

## 2. How it works

```text
Webcam frame
   │  flip (mirror view, like a selfie)
   ▼
MediaPipe Hand Landmarker ──► 21 hand points (x, y, z)
   │  to_features(): wrist = (0,0,0), scale to -1..1
   ▼
63 numbers = hand SHAPE only (not position, not size)
   │  your model (Random Forest)
   ▼
sign id + confidence      e.g. 38, 93%
   │  smoother: 7 of the last 10 frames must agree
   ▼
show "১"  →  hold 1 second  →  typed into the text bar
```

**Key idea:** you do **not** train on images. MediaPipe already turns the image into points. You train a small model on the points. That is why you need little data and no GPU.

---

## 3. Tools

| Tool | Why |
|---|---|
| Python 3.12 (3.11–3.13 also OK) | main language |
| VS Code + Python extension | editor |
| `mediapipe` 1.4+ | finds 21 points on the hand |
| OpenCV | webcam + drawing (installed together with mediapipe) |
| scikit-learn | your classifier (Random Forest / MLP) |
| numpy, pandas | data |
| Pillow + a Bangla font | draws Bangla text (OpenCV cannot draw Bangla) |

> ⚠️ **New MediaPipe = new API.** `mediapipe` 1.x has **no** `mp.solutions` (the old `mp.solutions.hands`). Most YouTube tutorials use the old API and crash with `module 'mediapipe' has no attribute 'solutions'`. This guide uses the new **Tasks API** (`HandLandmarker`).

---

## 4. Folder structure

```text
bdsl-sign-detector/
├── .venv/                    ← virtual env (don't push)
├── data/
│   ├── my_samples.csv        ← made by collect_data.py
│   ├── bdsl47/               ← (optional) unzip BdSL47 here
│   └── bdsl47_features.csv   ← made by prepare_bdsl47.py
├── fonts/
│   └── NotoSansBengali-Regular.ttf   ← any Bangla .ttf works
├── models/
│   ├── hand_landmarker.task  ← download in Step 0
│   └── bdsl_model.joblib     ← made by train.py
├── hand_utils.py             ← shared helpers
├── collect_data.py           ← record your signs
├── train.py                  ← train + test
├── app.py                    ← live detector
├── prepare_bdsl47.py         ← (optional) use BdSL47
├── labels.json               ← sign id → Bangla letter
├── requirements.txt
├── .gitignore
└── README.md                 ← this file
```

---

## Step 0 — Setup in VS Code (~20 min)

**0.1 Open the folder.** Make a folder `bdsl-sign-detector`. In VS Code: **File → Open Folder**, then **Terminal → New Terminal**.

**0.2 Virtual environment**

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Mac / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then **Ctrl+Shift+P → "Python: Select Interpreter" → choose `.venv`**.
(No Python 3.12? Use the version you have, 3.11 or newer.)

**0.3 Install packages.** Make this file:

📄 **`requirements.txt`**

```text
mediapipe>=1.4
numpy
pandas
scikit-learn
joblib
pillow
```

```powershell
pip install -r requirements.txt
```

> Don't add `opencv-python`. MediaPipe already installs OpenCV. Two OpenCV packages = strange errors.

**0.4 Download the hand model** (link from the official MediaPipe Hand Landmarker page)

Windows:

```powershell
mkdir models, data, fonts
Invoke-WebRequest -Uri "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task" -OutFile "models/hand_landmarker.task"
```

Mac / Linux:

```bash
mkdir -p models data fonts
curl -L -o models/hand_landmarker.task "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task"
```

If the link ever stops working, take the newest link from the **Models** part of the MediaPipe Hand Landmarker page (link at the bottom).

**0.5 Bangla font.** Download **Noto Sans Bengali** (link at the bottom) and copy one `.ttf` file (for example `NotoSansBengali-Regular.ttf`) into `fonts/`.
Any Unicode Bangla `.ttf` works. On Windows the code also tries Nirmala UI by itself.

**0.6 `labels.json`** — sign id → Bangla text. Start with the 10 digits.
The ids 37–46 are the **same numbers BdSL47 uses**, so your data and BdSL47 data match later.

📄 **`labels.json`**

```json
{
  "37": "০",
  "38": "১",
  "39": "২",
  "40": "৩",
  "41": "৪",
  "42": "৫",
  "43": "৬",
  "44": "৭",
  "45": "৮",
  "46": "৯"
}
```

**0.7 `.gitignore`**

```text
.venv/
__pycache__/
data/
models/
```

✅ **Check:**

```powershell
python -c "import mediapipe, cv2, sklearn; print(mediapipe.__version__)"
```

It should print `1.4.0` or higher.

---

## Step 1 — Helper file: `hand_utils.py`

All other files use this one.

| Function | Job |
|---|---|
| `create_landmarker()` | loads the MediaPipe hand model |
| `detect_hand()` | gives the 21 points of your hand (or `None`) |
| `to_features()` | 21 points → 63 numbers that describe only the hand **shape** |
| `mirror_features()` | left hand ↔ right hand |
| `draw_hand()` / `draw_texts()` | draw the points + Bangla text |
| `open_camera()` | opens the webcam |

📄 **`hand_utils.py`**

```python
"""Shared helpers: webcam, hand detection, features, drawing, Bangla text."""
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
NUM_FEATURES = 63  # 21 hand points x (x, y, z)

# Lines between the 21 hand points (only for drawing)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),                    # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),                    # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),               # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),             # ring finger
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),   # pinky + palm
]


def create_landmarker(video_mode=True):
    """Load MediaPipe Hand Landmarker (finds 21 points on one hand)."""
    if not HAND_MODEL.exists():
        sys.exit(f"Model file not found: {HAND_MODEL}\n"
                 "Download hand_landmarker.task into the models/ folder (README, step 0.4).")
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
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


def load_font(size):
    """Find a Bangla font. OpenCV cannot draw Bangla, so we use Pillow + this font."""
    font_dir = ROOT / "fonts"
    local = sorted(font_dir.glob("*.tt[fc]")) + sorted(font_dir.glob("*.otf"))
    windows = [Path("C:/Windows/Fonts") / n for n in ("Nirmala.ttc", "Nirmala.ttf", "vrinda.ttf")]
    for path in local + windows:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    print("WARNING: no Bangla font found. Put a Bangla .ttf file in the fonts/ folder.")
    return ImageFont.load_default(size=size)


def draw_texts(frame, items):
    """Draw Bangla (or any) text on a frame.

    items = [(text, (x, y), font, (B, G, R)), ...]
    """
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for text, xy, font, (b, g, r) in items:
        draw.text(xy, text, font=font, fill=(r, g, b))
    frame[:] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def load_labels():
    """labels.json -> {37: '০', 38: '১', ...}"""
    with open(LABELS_FILE, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def open_camera(index=0, width=640, height=480):
    """Open the laptop webcam (DirectShow on Windows opens faster)."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        sys.exit("Cannot open the webcam. Close Zoom/Meet/Camera app, or try --camera 1")
    return cap
```

> **Why `to_features()` matters:** it moves the wrist to (0,0,0) and scales the hand to -1…1. So the model sees the same numbers when your hand is near or far, left or right on the screen. This one trick makes a small dataset work.

---

## Step 2 — Record your data: `collect_data.py`

**2.1 Learn the signs first.** Open **Table 2** in the BdSL47 paper (link at the bottom). It has a picture of every sign. Start with **১ ২ ৩ ৪ ৫** (ids 38–42).

**2.2 The script**

📄 **`collect_data.py`**

```python
"""Record samples of ONE sign from your webcam.

Example:  python collect_data.py --label 38 --samples 200 --session s1
Keys:     SPACE = start / pause recording,  Q = quit
"""
import argparse
import csv
import time

import cv2

import hand_utils as hu

OUT_CSV = hu.ROOT / "data" / "my_samples.csv"


def append_rows(rows, path=OUT_CSV):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label", "session"] + [f"f{i}" for i in range(hu.NUM_FEATURES)])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=int, required=True, help="sign id from labels.json")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--session", default="s1", help="s1, s2, ... use a new one each sitting")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    labels = hu.load_labels()
    if args.label not in labels:
        raise SystemExit(f"Label {args.label} is not in labels.json")

    landmarker = hu.create_landmarker()
    cap = hu.open_camera(args.camera)
    clock = hu.Clock()
    font = hu.load_font(70)

    rows, recording, last_save = [], False, 0.0
    print("SPACE = start/pause recording, Q = quit")
    while len(rows) < args.samples:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view, like a selfie camera
        hand = hu.detect_hand(landmarker, frame, clock.now_ms())

        if hand is not None:
            hu.draw_hand(frame, hand)
            # save max 20 samples per second, so samples are not all the same
            if recording and time.monotonic() - last_save >= 0.05:
                feats = hu.to_features(hu.landmarks_to_array(hand), frame.shape[1], frame.shape[0])
                rows.append([args.label, args.session] + [f"{v:.5f}" for v in feats])
                last_save = time.monotonic()

        color = (0, 0, 255) if recording else (200, 200, 200)
        status = "REC" if recording else "PAUSED (press SPACE)"
        cv2.putText(frame, f"{status}  {len(rows)}/{args.samples}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        if hand is None:
            cv2.putText(frame, "No hand", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        hu.draw_texts(frame, [(labels[args.label], (15, 0), font, (255, 255, 255))])
        cv2.imshow("Collect data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            recording = not recording
        elif key in (ord("q"), 27):  # 27 = ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    if rows:
        append_rows(rows)
    print(f"Saved {len(rows)} samples for sign {args.label} -> {OUT_CSV}")


if __name__ == "__main__":
    main()
```

**2.3 Run it — one sign at a time**

```powershell
python collect_data.py --label 38 --samples 200 --session s1
```

1. First just look: do you see orange points on your hand? → Step 1 works ✅
2. Make the sign → press **SPACE** → it records.
3. While it records, move a little: closer/farther, left/right, small turns. Keep the sign correct.
4. Do the same for 39, 40, 41, 42.

**2.4 Record a 2nd session later** — another time, other light, maybe another shirt:

```powershell
python collect_data.py --label 38 --samples 100 --session s2
```

`s2` becomes your **honest test set**.

> 💡 Ask 2–3 friends to record too (`--session f1`, `f2` …). More hands = it works for more people.

---

## Step 3 — Train: `train.py`

📄 **`train.py`**

```python
"""Train the sign classifier.

Examples:
  python train.py                 # Random Forest, your data (+ BdSL47 if prepared)
  python train.py --model mlp     # small neural network instead
  python train.py --only-mine     # ignore BdSL47
"""
import argparse
import sys
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hand_utils as hu

MY_CSV = hu.ROOT / "data" / "my_samples.csv"
BDSL_CSV = hu.ROOT / "data" / "bdsl47_features.csv"
MODEL_OUT = hu.ROOT / "models" / "bdsl_model.joblib"
FEATURES = [f"f{i}" for i in range(hu.NUM_FEATURES)]


def make_model(kind):
    if kind == "mlp":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                                           early_stopping=True, random_state=42))
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)


def to_xy(df, mirror=True):
    """DataFrame -> X, y. mirror=True also adds a left/right flipped copy of each sample."""
    X = df[FEATURES].to_numpy(np.float32)
    y = df["label"].to_numpy(int)
    if mirror:
        X, y = np.vstack([X, hu.mirror_features(X)]), np.concatenate([y, y])
    return X, y


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # print Bangla safely
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["rf", "mlp"], default="rf")
    parser.add_argument("--only-mine", action="store_true", help="do not use BdSL47 data")
    parser.add_argument("--test-session", help="session used only for testing (default: your last one)")
    args = parser.parse_args()

    if not MY_CSV.exists():
        raise SystemExit("No data yet. Run collect_data.py first.")
    mine = pd.read_csv(MY_CSV, dtype={"session": str})
    labels = hu.load_labels()

    extra = pd.DataFrame()
    if BDSL_CSV.exists() and not args.only_mine:
        extra = pd.read_csv(BDSL_CSV, dtype={"session": str})
        extra = extra[extra["label"].isin(mine["label"].unique())]  # only signs you recorded too
        print(f"Using {len(extra)} BdSL47 samples (other people's hands).")

    # 1) Honest test: test on a session the model never saw
    sessions = sorted(mine["session"].unique())
    test_session = args.test_session or (sessions[-1] if len(sessions) > 1 else None)
    if test_session:
        test_df = mine[mine["session"] == test_session]
        train_df = mine[mine["session"] != test_session]
        print(f"Train: sessions {sorted(train_df['session'].unique())} | Test: '{test_session}'")
    else:
        train_df, test_df = train_test_split(mine, test_size=0.2, stratify=mine["label"],
                                             random_state=42)
        print("Only 1 session -> random split. The score will look TOO good.")
        print("Tip: record a 2nd session (--session s2) at another time/light for an honest test.")

    X_train, y_train = to_xy(pd.concat([train_df, extra]))
    X_test, y_test = to_xy(test_df, mirror=False)
    model = make_model(args.model).fit(X_train, y_train)
    pred = model.predict(X_test)

    print(f"\nTest accuracy: {accuracy_score(y_test, pred):.1%}  ({len(y_test)} test samples)\n")
    shown = sorted(set(y_test))
    print(classification_report(y_test, pred, labels=shown, zero_division=0,
                                target_names=[f"{c} {labels.get(c, '?')}" for c in shown]))
    mixups = Counter((t, p) for t, p in zip(y_test, pred) if t != p)
    if mixups:
        print("Most common mix-ups (real -> predicted):")
        for (t, p), n in mixups.most_common(5):
            print(f"  {labels.get(t, t)} -> {labels.get(p, p)} : {n} times")

    # 2) Final model: learn from ALL data, then save it for app.py
    X_all, y_all = to_xy(pd.concat([mine, extra]))
    final = make_model(args.model).fit(X_all, y_all)
    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_OUT)
    print(f"\nSaved final model ({len(y_all)} samples, {len(set(y_all))} signs) -> {MODEL_OUT}")


if __name__ == "__main__":
    main()
```

Run:

```powershell
python train.py
```

How to read the result:

- **Test accuracy** = score on your session `s2`. Goal: **90%+**.
- **Most common mix-ups** = signs the model confuses → check you make them right, record more of them.
- Then try a small neural network and compare: `python train.py --model mlp`
- It tests on your last session by name (`s2`). Pick another one with `--test-session s3`.

> **Why test on a new session?** Frames recorded in one go look almost the same. A random split gives ~100%, but the live app can still fail. A new session shows the real score.

After the test, the script trains a **final model on all your data** and saves it to `models/bdsl_model.joblib`.

---

## Step 4 — Run it live: `app.py`

📄 **`app.py`**

```python
"""Live Bangla sign detector + word builder.

Run:   python app.py
Keys:  SPACE = add space,  BACKSPACE = delete,  C = clear,  Q = quit
Hold a sign still for 1 second to type it.
"""
import argparse
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

import hand_utils as hu

MODEL_FILE = hu.ROOT / "models" / "bdsl_model.joblib"


class SignSmoother:
    """Trust a sign only when it wins most of the last few frames (stops flicker)."""

    def __init__(self, window=10, min_votes=7, min_conf=0.6):
        self.history = deque(maxlen=window)
        self.min_votes, self.min_conf = min_votes, min_conf

    def update(self, label, conf):
        self.history.append((label, conf))
        top, votes = Counter(l for l, _ in self.history).most_common(1)[0]
        avg_conf = np.mean([c for l, c in self.history if l == top])
        if top is not None and votes >= self.min_votes and avg_conf >= self.min_conf:
            return top
        return None


class WordBuilder:
    """Adds a letter when the same sign is held for `hold` seconds."""

    def __init__(self, hold=1.0):
        self.hold, self.text = hold, ""
        self.current, self.since, self.added = None, 0.0, False

    def update(self, letter, now):
        if letter != self.current:
            self.current, self.since, self.added = letter, now, False
        elif letter is not None and not self.added and now - self.since >= self.hold:
            self.text += letter
            self.added = True  # to type the same letter again: drop the hand, then sign again

    def progress(self, now):
        if self.current is None or self.added:
            return 0.0
        return min((now - self.since) / self.hold, 1.0)


def draw_ui(frame, letter, conf, progress, text, fps, big_font, text_font):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (170, 150), (40, 40, 40), -1)       # sign box
    cv2.rectangle(frame, (0, h - 75), (w, h), (40, 40, 40), -1)      # text bar
    cv2.putText(frame, f"FPS {fps:.0f}", (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    items = [(text[-30:], (10, h - 72), text_font, (0, 255, 255))]
    if letter:
        cv2.putText(frame, f"{conf:.0%}", (110, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.rectangle(frame, (10, 135), (10 + int(150 * progress), 145), (0, 200, 0), -1)
        items.append((letter, (25, 0), big_font, (255, 255, 255)))
    hu.draw_texts(frame, items)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--min-conf", type=float, default=0.6, help="lower it if signs never show")
    args = parser.parse_args()

    if not MODEL_FILE.exists():
        raise SystemExit("No trained model yet. Run train.py first.")
    model = joblib.load(MODEL_FILE)
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1  # 1 frame at a time is ~3x faster without extra threads
    labels = hu.load_labels()
    landmarker = hu.create_landmarker()
    cap = hu.open_camera(args.camera)
    clock = hu.Clock()
    big_font, text_font = hu.load_font(100), hu.load_font(50)
    smoother, words = SignSmoother(min_conf=args.min_conf), WordBuilder(hold=1.0)
    fps, last = 0.0, time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        hand = hu.detect_hand(landmarker, frame, clock.now_ms())

        label, conf = None, 0.0
        if hand is not None:
            hu.draw_hand(frame, hand)
            feats = hu.to_features(hu.landmarks_to_array(hand), w, h)
            probs = model.predict_proba(feats.reshape(1, -1))[0]
            best = int(np.argmax(probs))
            label, conf = int(model.classes_[best]), float(probs[best])

        stable = smoother.update(label, conf)
        letter = labels.get(stable) if stable is not None else None
        now = time.monotonic()
        words.update(letter, now)
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now

        draw_ui(frame, letter, conf, words.progress(now), words.text, fps, big_font, text_font)
        cv2.imshow("BdSL Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            words.text += " "
        elif key in (8, 127):  # BACKSPACE (Windows / Mac)
            words.text = words.text[:-1]
        elif key == ord("c"):
            words.text = ""

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("You typed:", words.text)


if __name__ == "__main__":
    main()
```

Run:

```powershell
python app.py
```

- Show a sign → big letter (top-left) + confidence %.
- Hold still ~1 second → the green bar fills → the letter is typed at the bottom.
- **SPACE** = space · **BACKSPACE** = delete · **C** = clear · **Q** = quit
- Same letter twice? Drop your hand, then sign again.

🎉 **Level 1 done.** Record ০ ৬ ৭ ৮ ৯ the same way (Step 2) → train → **Level 2 done.**

---

## Step 5 — (Optional) Add the BdSL47 dataset: `prepare_bdsl47.py`

**Why:** right now the model knows only your hand. BdSL47 adds 10 more people.

1. Download it from Mendeley Data (link at the bottom, about 1 GB, "Download All"). Unzip into `data/bdsl47/`.
2. Make the script:

📄 **`prepare_bdsl47.py`**

```python
"""(Optional) Turn the BdSL47 dataset CSV files into our feature format.

Example:  python prepare_bdsl47.py --src data/bdsl47
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import hand_utils as hu

COORD_COLS = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]  # x00, y00, z00, x01 ...
OUT_CSV = hu.ROOT / "data" / "bdsl47_features.csv"


def convert_file(csv_path, width, height):
    df = pd.read_csv(csv_path)
    cols = {c.strip().lower(): c for c in df.columns}
    if not all(c in cols for c in COORD_COLS + ["label"]):
        return None  # not a BdSL47 landmark file
    df = df.dropna(subset=[cols[c] for c in COORD_COLS])
    labels = df[cols["label"]].astype(int).to_numpy()
    if "digit" in str(csv_path).lower() and labels.max() <= 9:
        labels = labels + 37  # BdSL47 uses 37-46 for the digits ০-৯
    points = df[[cols[c] for c in COORD_COLS]].to_numpy(np.float32).reshape(-1, 21, 3)
    feats = np.stack([hu.to_features(p, width, height) for p in points])
    out = pd.DataFrame(feats.round(5), columns=[f"f{i}" for i in range(hu.NUM_FEATURES)])
    out.insert(0, "session", "bdsl47_" + csv_path.parent.name.replace(" ", "_"))
    out.insert(0, "label", labels)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/bdsl47", help="folder where you unzipped BdSL47")
    parser.add_argument("--width", type=int, default=640)   # BdSL47 image size
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    parts = []
    for path in sorted(Path(args.src).rglob("*.csv")):
        part = convert_file(path, args.width, args.height)
        if part is not None:
            parts.append(part)
    if not parts:
        raise SystemExit(f"No BdSL47 CSV files found under {args.src}")

    data = pd.concat(parts, ignore_index=True)
    data.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(data)} samples from {len(parts)} files -> {OUT_CSV}")
    print("Samples per label:", data["label"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
```

3. Run:

```powershell
python prepare_bdsl47.py --src data/bdsl47
```

Check the printed **"Samples per label"**: digits should be 37–46, letters 0–36.

4. Train again: `python train.py`
   It uses BdSL47 samples **only for signs you also recorded**, and still tests on **your** session `s2`.

Notes:

- The BdSL47 CSV files already have the 21 MediaPipe points (63 numbers) + a `Label` column. The script converts them with the same `to_features()`. It assumes 640×480 images (the dataset's size).
- If labels look wrong (for example digits show as 0–9), open one CSV and check its `Label` column.
- The dataset is CC BY 4.0 → cite it in your README (citation at the bottom).

---

## Step 6 — Add the letters (Level 3)

1. Open **Table 2** of the BdSL47 paper. Labels **0–36** are the 37 letters (অ = 0 … ঁ = 36).
2. Add each letter to `labels.json` with the **same number**, for example `"0": "অ"`.
3. Record (Step 2) → train (Step 3) → run (Step 4).

> With many signs, confidence gets lower. If letters rarely show: `python app.py --min-conf 0.4`

---

## Step 7 — Level 4: pick ONE

- 🌐 **Web version (great for your portfolio).** MediaPipe has a JavaScript package, `@mediapipe/tasks-vision`, with the same `HandLandmarker`. It runs in the browser. Train the MLP in Python, export its weights to JSON, and write the small forward pass (matrix multiply + ReLU + softmax) in JS. Anyone can try it from a link.
- 🔊 **Speak the text.** Use `gTTS` (`lang="bn"`, needs internet) to read the typed Bangla word aloud.
- ✋ **Word-level signs (hard).** BdSLW60 has 60 Bangla sign words (9,307 videos, 18 signers). These signs move, so you need a sequence model (LSTM) on ~30 frames of points. The dataset authors' best model reached about 75% — this is research level, not a weekend task.

---

## Common problems

| Problem | Fix |
|---|---|
| `module 'mediapipe' has no attribute 'solutions'` | Old tutorial code. Use this guide's code (Tasks API). |
| `Activate.ps1 cannot be loaded … running scripts is disabled` | Run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `pip` cannot find `mediapipe` | Use 64-bit Python on Windows/Linux, or an Apple Silicon Mac (no Intel Mac support in 1.4). |
| `Model file not found` | Put `hand_landmarker.task` in `models/` (Step 0.4). |
| Webcam won't open | Close Zoom/Meet/Camera app, or try `--camera 1`. |
| "No hand" all the time | More light, plain background, keep the whole hand inside the frame. |
| Bangla shows as □□ | Put a Bangla `.ttf` in `fonts/`. |
| Joined letters / কার look broken | Pillow's simple text layout on Windows. Single letters are fine. Not a model problem. |
| High test score, but the live app is wrong | Record a new session in other light; add friends' data; add BdSL47. |
| Letter flickers or never shows | Hold still; try `--min-conf 0.4`. |
| Low FPS | Close heavy apps; keep the default 640×480 camera size. |

---

## Demo + CV tips

- Record a 30-second screen video: show ১ ২ ৩ → type a short number or word.
- README order: **problem → how it works (diagram above) → results (accuracy on an unseen session + mix-ups) → next steps.**
- Be honest in the README: "letters and digits (finger-spelling), not full sentences yet."

---

## Links

- MediaPipe Hand Landmarker (official docs): https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
- BdSL47 paper (Table 2 = pictures of all signs): https://pmc.ncbi.nlm.nih.gov/articles/PMC10700367
- BdSL47 dataset (Mendeley Data, CC BY 4.0): https://data.mendeley.com/datasets/pbb3w3f92y/3
- BdSL47 authors' code: https://github.com/SMRayeed/BdSL47-Recognition
- BdSLW60 word-level dataset: https://www.kaggle.com/datasets/hasaniut/bdslw60
- Noto Sans Bengali font: https://fonts.google.com/specimen/Noto+Sans+Bengali

**Dataset citation:** Mahmud, Hasan (2023). *BdSL47: A Complete Depth-based Bangla Sign Alphabet and Digit Dataset.* Mendeley Data. doi: 10.17632/pbb3w3f92y.3
