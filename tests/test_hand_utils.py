"""Step 1 checks: features, mirror, labels, font, Bangla drawing, real hand detection.

The images in assets/signs/ are the 47 sign photos from Table 2 of the BdSL47
paper (CC BY 4.0), file sign_XX.png = sign id XX.
"""
import numpy as np
import pytest

import hand_utils as hu
from conftest import FIXTURES


def random_hand(seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.3, 0.7, size=(21, 3)).astype(np.float32)
    pts[:, 2] = rng.uniform(-0.1, 0.1, size=21)
    return pts


def test_features_shape_and_range():
    f = hu.to_features(random_hand(), 640, 480)
    assert f.shape == (hu.NUM_FEATURES,)
    assert np.allclose(f[:3], 0)                       # wrist is (0, 0, 0)
    assert np.abs(f.reshape(21, 3)[:, :2]).max() == pytest.approx(1.0)


def test_features_ignore_position_and_size():
    pts = random_hand(1)
    base = hu.to_features(pts, 640, 480)
    moved = pts.copy()
    moved[:, 0] += 0.1                                  # move right
    moved[:, 1] -= 0.05                                 # move up
    assert np.allclose(hu.to_features(moved, 640, 480), base, atol=1e-5)
    bigger = pts.copy()
    bigger -= bigger[0]
    bigger *= 1.5                                       # hand comes closer
    bigger += pts[0]
    assert np.allclose(hu.to_features(bigger, 640, 480), base, atol=1e-5)


def test_mirror_twice_is_identity():
    f = hu.to_features(random_hand(2), 640, 480)
    m = hu.mirror_features(f)
    assert not np.allclose(m, f)
    assert np.allclose(hu.mirror_features(m), f)
    batch = np.stack([f, f])
    assert hu.mirror_features(batch).shape == batch.shape


def test_labels():
    labels = hu.load_labels()
    assert sorted(labels) == list(range(47))
    assert labels[37] == "০" and labels[46] == "৯" and labels[26] == "দ"
    assert hu.typed_text(labels[0]) == "অ"
    assert hu.typed_text(labels[33]) == "শ"
    assert hu.typed_text("১") == "১"


def test_font_and_bangla_drawing():
    assert hu.find_font_file() is not None
    font = hu.load_font(60)
    frame = np.zeros((120, 200, 3), np.uint8)
    hu.draw_texts(frame, [("ক১", (10, 10), font, (255, 255, 255))])
    assert frame.sum() > 0                              # something was drawn


def test_text_runs_use_latin_font_for_slash_and_fix_nukta():
    font = hu.load_font(60)
    runs = hu._text_runs("অ/য়", font)                  # য় written as য + nukta
    assert [r for r, _ in runs] == ["অ", "/", "য়"]   # one-letter য় for display
    assert runs[0][1] is font and runs[1][1] is not font and runs[2][1] is font
    assert hu.text_width("অ/য়", font) > hu.text_width("অ", font)


def test_detect_hand_on_sign_photos():
    """MediaPipe must find a hand in (almost) all 47 sign photos."""
    landmarker = hu.create_landmarker(video_mode=False)
    found = 0
    for i in range(47):
        frame = hu.read_image(FIXTURES / f"sign_{i:02d}.png")
        hand = hu.detect_hand(landmarker, frame)
        if hand is not None:
            found += 1
            f = hu.to_features(hu.landmarks_to_array(hand), frame.shape[1], frame.shape[0])
            assert f.shape == (63,) and np.isfinite(f).all()
            hu.draw_hand(frame, hand)
    landmarker.close()
    assert found >= 40, f"hand found in only {found}/47 photos"


def test_video_mode_clock():
    clock = hu.Clock()
    stamps = [clock.now_ms() for _ in range(50)]
    assert all(b > a for a, b in zip(stamps, stamps[1:]))
