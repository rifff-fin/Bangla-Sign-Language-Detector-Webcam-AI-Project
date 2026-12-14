"""Step 4 checks: smoother, word builder, and the whole live app with a fake webcam."""
import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

import app
import fake_camera
import hand_utils as hu
from conftest import FIXTURES


def test_smoother_needs_7_of_10():
    s = app.SignSmoother(window=10, min_votes=7, min_conf=0.6)
    out = [s.update(38, 0.9) for _ in range(6)]
    assert out == [None] * 6                      # not enough votes yet
    assert s.update(38, 0.9) == 38                # 7th vote -> stable
    for _ in range(4):
        s.update(39, 0.9)
    assert s.update(39, 0.9) is None              # mixed history -> not stable


def test_smoother_low_confidence_and_no_hand():
    s = app.SignSmoother(min_conf=0.6)
    assert all(s.update(38, 0.3) is None for _ in range(10))
    assert all(s.update(None, 0.0) is None for _ in range(10))


def test_word_builder_hold_and_repeat():
    wb = app.WordBuilder(hold=1.0)
    wb.update("১", 0.0)
    wb.update("১", 0.5)
    assert wb.text == "" and wb.progress(0.5) == pytest.approx(0.5)
    wb.update("১", 1.0)
    assert wb.text == "১"
    wb.update("১", 3.0)
    assert wb.text == "১"                         # holding longer does not repeat
    wb.update(None, 3.1)                          # drop the hand
    wb.update("১", 3.2)
    wb.update("১", 4.3)
    assert wb.text == "১১"


def test_word_builder_types_first_of_shared_sign():
    wb = app.WordBuilder(hold=0.5)
    wb.update("শ/ষ/স", 0.0)
    wb.update("শ/ষ/স", 0.6)
    assert wb.text == "শ"


def test_draw_ui_handles_wide_labels():
    frame = np.zeros((480, 640, 3), np.uint8)
    big, small = hu.load_font(100), hu.load_font(50)
    app.draw_ui(frame, "র/ঋ/ড়/ঢ়", 0.87, 0.5, "আমি ১২৩", 30.0, big, small)
    app.draw_ui(frame, None, 0.0, 0.0, "", 30.0, big, small)
    assert frame.any()


def _photo_features(label):
    landmarker = hu.create_landmarker(video_mode=False)
    frame = hu.read_image(FIXTURES / f"sign_{label:02d}.png")   # what the app sees after its flip
    hand = hu.detect_hand(landmarker, frame)
    landmarker.close()
    assert hand is not None
    return hu.to_features(hu.landmarks_to_array(hand), frame.shape[1], frame.shape[0])


def test_live_app_types_a_sign(monkeypatch, tmp_path):
    """Fake webcam shows the photo of sign 38 (১) for a few seconds -> app types '১'."""
    rng = np.random.default_rng(0)
    X, y = [], []
    for label in (38, 39, 40):                     # a tiny 3-sign model built from the photos
        f = _photo_features(label)
        X += [f + rng.normal(0, 0.02, f.shape) for _ in range(60)]
        y += [label] * 60
    model_file = tmp_path / "model.joblib"
    joblib.dump(RandomForestClassifier(50, random_state=0).fit(np.array(X), y), model_file)
    monkeypatch.setattr(app, "MODEL_FILE", model_file)

    frames = fake_camera.sign_frames(38, 120)
    cam, shown = fake_camera.install(monkeypatch, frames)
    typed = app.main(["--hold", "0.3"])

    assert cam.released and len(shown) == 120
    assert typed.startswith("১") and set(typed) == {"১"}


def test_predict_digits_only():
    X = np.random.default_rng(2).normal(size=(30, 63))
    model = RandomForestClassifier(10, random_state=0).fit(X, [5] * 20 + [38] * 10)
    f = X[0]                                       # looks like sign 5 (a letter)
    assert app.predict(model, f)[0] == 5
    label, conf = app.predict(model, f, allowed=app.DIGITS)
    assert label == 38 and 0 <= conf <= 1


def test_live_app_keys(monkeypatch, tmp_path):
    model_file = tmp_path / "model.joblib"
    X = np.random.default_rng(1).normal(size=(20, 63))
    joblib.dump(RandomForestClassifier(5, random_state=0).fit(X, [38] * 10 + [39] * 10), model_file)
    monkeypatch.setattr(app, "MODEL_FILE", model_file)
    # SPACE, SPACE, BACKSPACE -> one space; then Q quits before the frames run out
    fake_camera.install(monkeypatch, fake_camera.sign_frames(0, 50),
                        keys=[ord(" "), ord(" "), 8, ord("q")])
    assert app.main([]) == " "
