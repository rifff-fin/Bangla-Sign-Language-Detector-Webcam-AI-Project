"""Learning from picked words: personalize.py retrains with your samples, start.py serves the API."""
import functools
import http.server
import json
import threading
import urllib.error
import urllib.request

import joblib
import numpy as np
import pytest

import export_web
import hand_utils as hu
import personalize
import start
import train
from test_train import _fake_rows


def _row(label, value=0.1):
    return [label] + [value] * hu.NUM_FEATURES


@pytest.fixture
def out(monkeypatch, tmp_path):
    p = {"model": tmp_path / "personal.joblib", "web": tmp_path / "web" / "personal_model.json",
         "samples": tmp_path / "personal_samples.json"}
    monkeypatch.setattr(personalize, "MODEL_OUT", p["model"])
    monkeypatch.setattr(personalize, "WEB_OUT", p["web"])
    monkeypatch.setattr(personalize, "SAMPLES_OUT", p["samples"])
    monkeypatch.setattr(export_web, "REPORT_FILE", tmp_path / "train_report.json")
    return p


def test_parse_samples_accepts_only_clean_rows():
    X, y = personalize.parse_samples([_row(3), _row(46, -2.5)])
    assert X.shape == (2, hu.NUM_FEATURES) and y.tolist() == [3, 46]
    bad = [None, [], {"a": 1}, [[3, 1, 2]], [_row(47)], [_row(-1)], [_row(True)], [_row(2.0)],
           [_row(3, float("nan"))], [_row(3, 1e9)], [[3] + ["x"] * hu.NUM_FEATURES], [_row(1)] * 6]
    for raw in bad:
        with pytest.raises(ValueError):
            personalize.parse_samples(raw, max_samples=5)


def test_train_personal_exports_a_model_the_app_can_load(out, monkeypatch):
    base = _fake_rows([0, 5, 26], ["s1"], n=30)
    monkeypatch.setattr(personalize, "base_data",
                        lambda: (base[train.FEATURES].to_numpy(np.float32), base["label"].to_numpy(int)))
    out["model"].parent.joinpath("train_report.json").write_text(
        json.dumps({"look_alikes": {"26": {"27": 0.2}}}), encoding="utf-8")
    own = _fake_rows([26], ["me"], n=4, seed=3)
    info = personalize.train_personal(own[train.FEATURES].to_numpy(np.float32), own["label"].to_numpy(int))

    assert info["own_samples"] == 4 and info["weight"] == personalize.WEIGHT and info["signs"] == [26]
    data = json.loads(out["web"].read_text(encoding="utf-8"))
    assert data["format"] == "bdsl-mlp-v1" and data["classes"] == [0, 5, 26]
    assert data["personal"] == info and data["look_alikes"] == {"26": {"27": 0.2}}
    model = joblib.load(out["model"])
    assert (model.predict(base[train.FEATURES].to_numpy(np.float32)) == base["label"]).mean() > 0.9
    saved = json.loads(out["samples"].read_text(encoding="utf-8"))
    assert len(saved) == 4 and saved[0][0] == 26 and len(saved[0]) == 1 + hu.NUM_FEATURES

    personalize.forget()
    assert not any(p.exists() for p in out.values())


@pytest.fixture
def server(out, monkeypatch, tmp_path):
    """start.py's web server on a free port, with a fake trainer that waits until told to finish."""
    gate, calls = threading.Event(), []

    def fake_trainer(X, y):
        calls.append((X.shape, y.tolist()))
        gate.wait(10)
        if y.tolist() == [13]:
            raise SystemExit("No training data.")
        out["web"].parent.mkdir(parents=True, exist_ok=True)
        out["web"].write_text("{}", encoding="utf-8")
        return {"own_samples": len(y)}

    monkeypatch.setattr(start.Personal, "trainer", staticmethod(fake_trainer))
    start.Personal.load()
    (tmp_path / "index.html").write_text("<p>app</p>", encoding="utf-8")
    srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(start.Handler, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", gate, calls
    gate.set()
    srv.shutdown()
    srv.server_close()


def _call(url, method="GET", body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + "/api/personalize", data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def _wait_state(url, state):
    for _ in range(200):
        code, body = _call(url)
        if body["state"] == state:
            return body
        threading.Event().wait(0.05)
    raise AssertionError(f"state never became {state}: {body}")


def test_personalize_api(server):
    url, gate, calls = server
    port = url.rsplit(":", 1)[1]
    assert _call(url) == (200, {"state": "none", "info": None, "message": ""})
    with urllib.request.urlopen(url + "/index.html", timeout=10) as r:   # still serves the app
        assert r.read() == b"<p>app</p>"

    assert _call(url, "POST", {"samples": [[3, 1, 2]]})[0] == 400
    assert _call(url, "POST", {"nothing": 1})[0] == 400
    assert _call(url, "POST", {"samples": [_row(3)]}, {"Origin": "http://evil.example"})[0] == 403
    assert _call(url, "POST", {"samples": [_row(3)]}, {"Content-Type": "text/plain"})[0] == 403
    assert calls == []

    code, body = _call(url, "POST", {"samples": [_row(3), _row(4)]}, {"Origin": f"http://localhost:{port}"})
    assert code == 202 and body["state"] == "training"
    assert _call(url, "POST", {"samples": [_row(5)]})[0] == 409          # one training at a time
    assert _call(url, "DELETE")[0] == 409
    gate.set()
    assert _wait_state(url, "ready")["info"] == {"own_samples": 2}
    assert calls == [((2, hu.NUM_FEATURES), [3, 4])]

    assert _call(url, "DELETE", headers={"Origin": "http://evil.example"})[0] == 403
    assert _call(url, "DELETE") == (200, {"state": "none", "info": None, "message": ""})

    assert _call(url, "POST", {"samples": [_row(13)]})[0] == 202          # trainer fails
    assert "No training data" in _wait_state(url, "error")["message"]
