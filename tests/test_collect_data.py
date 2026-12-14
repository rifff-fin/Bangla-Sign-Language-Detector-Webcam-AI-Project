"""Step 2 checks: collect_data.py records rows in the right CSV format."""
import pandas as pd

import collect_data
import fake_camera
import hand_utils as hu


def test_collect_records_samples(monkeypatch, tmp_path):
    out = tmp_path / "my_samples.csv"
    monkeypatch.setattr(collect_data, "OUT_CSV", out)
    # press SPACE on the first frame (start recording), then no keys
    cam, shown = fake_camera.install(monkeypatch, fake_camera.sign_frames(38, 300), keys=[ord(" ")])

    saved = collect_data.main(["--label", "38", "--samples", "8", "--session", "t1"])

    assert saved == 8 and cam.released and shown
    df = pd.read_csv(out, dtype={"session": str})
    assert list(df.columns) == ["label", "session"] + [f"f{i}" for i in range(hu.NUM_FEATURES)]
    assert len(df) == 8 and (df["label"] == 38).all() and (df["session"] == "t1").all()
    assert df[["f0", "f1", "f2"]].abs().max().max() < 1e-4      # wrist = (0, 0, 0)


def test_collect_appends_second_session(monkeypatch, tmp_path):
    out = tmp_path / "my_samples.csv"
    monkeypatch.setattr(collect_data, "OUT_CSV", out)
    for session in ("s1", "s2"):
        fake_camera.install(monkeypatch, fake_camera.sign_frames(39, 300), keys=[ord(" ")])
        collect_data.main(["--label", "39", "--samples", "5", "--session", session])
    df = pd.read_csv(out, dtype={"session": str})
    assert len(df) == 10 and sorted(df["session"].unique()) == ["s1", "s2"]


def test_collect_quit_without_recording(monkeypatch, tmp_path):
    out = tmp_path / "my_samples.csv"
    monkeypatch.setattr(collect_data, "OUT_CSV", out)
    fake_camera.install(monkeypatch, fake_camera.sign_frames(40, 50), keys=[-1, -1, ord("q")])
    assert collect_data.main(["--label", "40"]) == 0
    assert not out.exists()
