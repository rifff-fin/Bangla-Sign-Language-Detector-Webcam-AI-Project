"""A fake webcam + fake keyboard, so the webcam scripts can run in tests without a camera."""
import cv2

import hand_utils as hu


class FakeCamera:
    """Plays a list of frames like cv2.VideoCapture, then reports 'no more frames'."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.released = False

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0).copy()

    def release(self):
        self.released = True


def install(monkeypatch, frames, keys=()):
    """Replace webcam + window + keyboard. `keys` are pressed one per frame, then 'nothing'."""
    cam = FakeCamera(frames)
    keys = list(keys)
    shown = []
    monkeypatch.setattr(hu, "open_camera", lambda *a, **k: cam)
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: shown.append(frame.shape))
    monkeypatch.setattr(cv2, "waitKey", lambda ms=0: keys.pop(0) if keys else -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    return cam, shown


def sign_frames(label, count):
    """`count` copies of the example photo of a sign (640x480, like a webcam)."""
    frame = hu.read_image(hu.SIGNS_DIR / f"sign_{label:02d}.png")
    # The scripts mirror every webcam frame; flip here so they see the photo the right way round.
    return [cv2.flip(frame, 1)] * count
