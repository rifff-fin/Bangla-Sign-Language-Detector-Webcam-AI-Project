"""Step 3 checks: train.py picks an honest test set, filters signs, saves model + report."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

import hand_utils as hu
import train


def _fake_rows(labels, sessions, n=40, seed=0):
    """Easy, separable fake samples: each sign is a cloud around its own hand shape."""
    rng = np.random.default_rng(seed)
    centers = {lab: hu.to_features(np.random.default_rng(lab).uniform(0.3, 0.7, (21, 3)), 640, 480)
               for lab in labels}
    rows = []
    for s in sessions:
        for lab in labels:
            for f in centers[lab] + rng.normal(0, 0.01, (n, hu.NUM_FEATURES)):
                rows.append([lab, s] + list(f))
    return pd.DataFrame(rows, columns=["label", "session"] + train.FEATURES)


@pytest.fixture
def paths(monkeypatch, tmp_path):
    p = {"mine": tmp_path / "my_samples.csv", "bdsl": tmp_path / "bdsl47_features.csv",
         "model": tmp_path / "model.joblib", "report": tmp_path / "report.json"}
    monkeypatch.setattr(train, "MY_CSV", p["mine"])
    monkeypatch.setattr(train, "BDSL_CSV", p["bdsl"])
    monkeypatch.setattr(train, "MODEL_OUT", p["model"])
    monkeypatch.setattr(train, "REPORT_OUT", p["report"])
    return p


def test_no_data_at_all(paths):
    with pytest.raises(SystemExit):
        train.main([])


def test_bdsl_only_tests_on_unseen_signers(paths):
    sessions = [f"bdsl47_alpha_s{i:02d}" for i in range(1, 11)]
    _fake_rows([0, 5, 26], sessions, n=10).to_csv(paths["bdsl"], index=False)
    report = train.main(["--model", "rf"])
    assert "BdSL47 signers never seen" in report["test"]
    assert report["test_samples"] == 2 * 3 * 10            # signers s09 + s10
    assert report["test_accuracy"] > 0.9
    model = joblib.load(paths["model"])
    assert sorted(int(c) for c in model.classes_) == [0, 5, 26]
    saved = json.loads(paths["report"].read_text(encoding="utf-8"))
    assert saved["final_model_signs"] == 3


def test_bdsl_only_without_test_signers_falls_back_to_random_split(paths):
    _fake_rows([0, 5], ["bdsl47_alpha_s01", "bdsl47_alpha_s02"], n=20).to_csv(paths["bdsl"], index=False)
    report = train.main(["--model", "rf"])
    assert "random 20%" in report["test"] and report["test_samples"] == 16


def test_own_sessions_keep_all_signs_by_default(paths):
    _fake_rows([38, 39], ["s1", "s2"], seed=1).to_csv(paths["mine"], index=False)
    _fake_rows([38, 39, 40, 0], ["bdsl47_digit_s01"], seed=2).to_csv(paths["bdsl"], index=False)
    report = train.main([])                                   # default model (neural network)
    assert report["test"].startswith("session 's2'")
    assert report["bdsl47_samples"] == 4 * 40 and report["final_model_signs"] == 4
    assert report["test_accuracy"] > 0.9
    report = train.main(["--just-my-signs", "--model", "rf"])
    assert report["bdsl47_samples"] == 2 * 40 and report["final_model_signs"] == 2   # only 38, 39
    report = train.main(["--all-signs", "--model", "rf"])     # old option still accepted
    assert report["final_model_signs"] == 4


def test_own_session_plus_unseen_bdsl_signers_gives_two_scores(paths):
    _fake_rows([38], ["s1", "s2"], seed=1).to_csv(paths["mine"], index=False)
    sessions = [f"bdsl47_digit_s{i:02d}" for i in range(1, 11)]
    _fake_rows([38, 39, 40], sessions, n=10, seed=2).to_csv(paths["bdsl"], index=False)
    report = train.main(["--model", "rf"])
    assert report["test"] == "session 's2' (never seen in training) + 2 BdSL47 signers never seen in training"
    assert report["test_samples"] == 40 + 2 * 3 * 10
    assert report["test_accuracy_my_hand"] > 0.9 and report["test_accuracy_new_people"] > 0.9
    assert report["final_model_signs"] == 3


def test_refuses_one_sign_model_and_keeps_old_model(paths):
    _fake_rows([38], ["s1", "s2"], seed=1).to_csv(paths["mine"], index=False)
    _fake_rows([38, 39], ["bdsl47_digit_s01"], seed=2).to_csv(paths["bdsl"], index=False)
    paths["model"].write_bytes(b"old model")
    for argv in (["--just-my-signs"], ["--only-mine"]):
        with pytest.raises(SystemExit, match="only 1 sign"):
            train.main(argv)
    assert paths["model"].read_bytes() == b"old model"


def test_single_session_random_split_and_sign_filter(paths, capsys):
    _fake_rows([0, 38, 39], ["s1"], seed=3).to_csv(paths["mine"], index=False)
    report = train.main(["--only-mine", "--signs", "digits", "--model", "rf"])
    assert "random 20%" in report["test"]
    assert "TOO good" in capsys.readouterr().out
    assert report["final_model_signs"] == 2                  # sign 0 (a letter) was filtered out


def test_shape_features_shapes():
    X = np.stack([hu.to_features(np.random.default_rng(i).uniform(0.3, 0.7, (21, 3)), 640, 480)
                  for i in range(4)])
    out = hu.shape_features(X)
    assert out.shape[0] == 4 and out.shape[1] > hu.NUM_FEATURES
    assert np.allclose(out[:, :hu.NUM_FEATURES], X)
    assert np.allclose(hu.shape_features(X[0]), out[0])
    assert np.isfinite(out).all()
