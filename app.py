"""Live Bangla sign detector + word builder.

Run:   python app.py                 (python app.py --digits-only  to type numbers)
Keys:  SPACE = add space,  BACKSPACE = delete,  C = clear,  Q = quit
Hold a sign still for 1 second to type it.
"""
import argparse
import sys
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
            self.text += hu.typed_text(letter)  # "শ/ষ/স" -> types "শ"
            self.added = True  # to type the same letter again: drop the hand, then sign again

    def progress(self, now):
        if self.current is None or self.added:
            return 0.0
        return min((now - self.since) / self.hold, 1.0)


def load_model(path=None):
    path = path or MODEL_FILE
    if not path.exists():
        raise SystemExit("No trained model yet. Run train.py first.")
    model = joblib.load(path)
    last = model[-1] if hasattr(model, "steps") else model
    if hasattr(last, "n_jobs"):
        last.n_jobs = 1  # 1 frame at a time is ~3x faster without extra threads
    return model


DIGITS = set(range(37, 47))


def predict(model, feats, allowed=None):
    """63 numbers -> (sign id, confidence 0..1). `allowed` = only pick from these sign ids."""
    probs = model.predict_proba(feats.reshape(1, -1))[0]
    if allowed is not None:
        mask = np.isin(model.classes_, list(allowed))
        if mask.any():
            total = probs[mask].sum()
            best = int(np.argmax(np.where(mask, probs, -1.0)))
            return int(model.classes_[best]), float(probs[best] / total) if total > 0 else 0.0
    best = int(np.argmax(probs))
    return int(model.classes_[best]), float(probs[best])


def draw_ui(frame, letter, conf, progress, text, fps, big_font, text_font):
    h, w = frame.shape[:2]
    box_w = 170
    if letter:  # wide labels like "র/ঋ/ড়/ঢ়" need a wider box
        box_w = max(box_w, int(hu.text_width(letter, big_font)) + 50)
    cv2.rectangle(frame, (0, 0), (min(box_w, w), 150), (40, 40, 40), -1)  # sign box
    cv2.rectangle(frame, (0, h - 75), (w, h), (40, 40, 40), -1)            # text bar
    cv2.putText(frame, f"FPS {fps:.0f}", (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    items = [(text[-30:], (10, h - 72), text_font, (0, 255, 255))]
    if letter:
        cv2.putText(frame, f"{conf:.0%}", (min(box_w, w) - 60, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (200, 200, 200), 1)
        cv2.rectangle(frame, (10, 135), (10 + int((min(box_w, w) - 20) * progress), 145), (0, 200, 0), -1)
        items.append((letter, (25, 0), big_font, (255, 255, 255)))
    hu.draw_texts(frame, items)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # print Bangla safely
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--min-conf", type=float, default=0.6, help="lower it if signs never show")
    parser.add_argument("--hold", type=float, default=1.0, help="seconds to hold a sign to type it")
    parser.add_argument("--digits-only", action="store_true", help="only detect ০-৯ (typing numbers)")
    parser.add_argument("--tracking", action="store_true",
                        help="follow the hand between frames: faster, a bit less accurate")
    args = parser.parse_args(argv)
    allowed = DIGITS if args.digits_only else None

    model = load_model()
    labels = hu.load_labels()
    landmarker = hu.create_landmarker(video_mode=args.tracking)
    cap = hu.open_camera(args.camera)
    clock = hu.Clock() if args.tracking else None
    big_font, text_font = hu.load_font(100), hu.load_font(50)
    smoother, words = SignSmoother(min_conf=args.min_conf), WordBuilder(hold=args.hold)
    fps, last = 0.0, time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        hand = hu.detect_hand(landmarker, frame, clock.now_ms() if clock else None)

        label, conf = None, 0.0
        if hand is not None:
            hu.draw_hand(frame, hand)
            label, conf = predict(model, hu.to_features(hu.landmarks_to_array(hand), w, h), allowed)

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
    return words.text


if __name__ == "__main__":
    main()
