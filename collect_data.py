"""Record samples of ONE sign from your webcam.

Example:  python collect_data.py --label 38 --samples 200 --session s1
Keys:     SPACE = start / pause recording,  Q = quit
The example photo in the top-right corner shows how the sign looks.
"""
import argparse
import csv
import time

import cv2

import hand_utils as hu

OUT_CSV = hu.ROOT / "data" / "my_samples.csv"


def append_rows(rows, path=None):
    path = path or OUT_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label", "session"] + [f"f{i}" for i in range(hu.NUM_FEATURES)])
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=int, required=True, help="sign id from labels.json")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--session", default="s1", help="s1, s2, ... use a new one each sitting")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args(argv)

    labels = hu.load_labels()
    if args.label not in labels:
        raise SystemExit(f"Label {args.label} is not in labels.json")

    landmarker = hu.create_landmarker()   # same mode as app.py and BdSL47: find the hand in every frame
    cap = hu.open_camera(args.camera)
    font = hu.load_font(70)
    example = hu.sign_photo(args.label)

    rows, recording, last_save = [], False, 0.0
    print("SPACE = start/pause recording, Q = quit")
    while len(rows) < args.samples:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view, like a selfie camera
        hand = hu.detect_hand(landmarker, frame)

        if hand is not None:
            hu.draw_hand(frame, hand)
            # save max 20 samples per second, so samples are not all the same
            if recording and time.monotonic() - last_save >= 0.05:
                feats = hu.to_features(hu.landmarks_to_array(hand), frame.shape[1], frame.shape[0])
                rows.append([args.label, args.session] + [f"{v:.5f}" for v in feats])
                last_save = time.monotonic()

        if example is not None:  # example photo of the sign, top-right corner
            eh, ew = example.shape[:2]
            frame[0:eh, frame.shape[1] - ew:] = example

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
    return len(rows)


if __name__ == "__main__":
    main()
