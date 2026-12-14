"""Quick check without a webcam: run the 47 example sign photos through the whole
pipeline (MediaPipe -> features -> your trained model) and show what it predicts.

Run:  python check_photos.py
Photos: assets/signs/sign_XX.png (from the BdSL47 paper, Table 2). The photos are
probably from BdSL47 signers, so this is a pipeline check, not an honest accuracy test.
"""
import sys

import hand_utils as hu
from app import load_model, predict


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    model = load_model()
    labels = hu.load_labels()
    known = {int(c) for c in model.classes_}
    landmarker = hu.create_landmarker(video_mode=False)
    right, tried, no_hand = 0, 0, []
    for label in sorted(labels):
        if label not in known:
            continue
        frame = hu.read_image(hu.SIGNS_DIR / f"sign_{label:02d}.png")
        hand = hu.detect_hand(landmarker, frame) if frame is not None else None
        if hand is None:
            no_hand.append(label)
            continue
        got, conf = predict(model, hu.to_features(hu.landmarks_to_array(hand), frame.shape[1], frame.shape[0]))
        tried += 1
        right += got == label
        mark = "ok " if got == label else "BAD"
        print(f"{mark} sign {label:2d} {labels[label]:10s} -> {got:2d} {labels.get(got, '?'):10s} {conf:4.0%}")
    landmarker.close()
    print(f"\n{right}/{tried} photos predicted right." + (f"  No hand found in: {no_hand}" if no_hand else ""))
    return right, tried, no_hand


if __name__ == "__main__":
    main()
