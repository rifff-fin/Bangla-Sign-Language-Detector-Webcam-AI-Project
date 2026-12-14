"""Step 7 checks: the browser code (web/bdsl.js, run in Node) gives the SAME numbers as Python."""
import json
import shutil
import subprocess

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import app
import export_web
import hand_utils as hu
from conftest import ROOT

NODE = shutil.which("node")


def _points(n, seed):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.2, 0.8, size=(n, 21, 3))
    pts[:, :, 2] = rng.uniform(-0.15, 0.15, size=(n, 21))
    return pts


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A small network trained on random data, exported like export_web.py does."""
    rng = np.random.default_rng(0)
    X = np.stack([hu.to_features(p, 640, 480) for p in _points(400, 1)])
    y = rng.choice([0, 5, 26, 38, 43], size=len(X))
    model = make_pipeline(FunctionTransformer(hu.shape_features), StandardScaler(),
                          MLPClassifier((32, 16), max_iter=300, random_state=0)).fit(X, y)
    data = export_web.export_model(model, hu.load_labels())
    path = tmp_path_factory.mktemp("web") / "model.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return model, data, path


def _run_node(model_path, cases, tmp_path):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    out = subprocess.run([NODE, str(ROOT / "tests" / "web_check.mjs"), str(model_path), str(cases_path)],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def test_export_format(exported):
    _, data, _ = exported
    assert data["format"] == "bdsl-mlp-v1"
    assert data["features"] == hu.SHAPE_FEATURES_VERSION
    assert data["classes"] == [0, 5, 26, 38, 43]
    assert data["labels"]["26"] == "দ"
    assert len(data["layers"]) == 3 and len(data["scaler"]["mean"]) == data["n_inputs"]


@pytest.mark.skipif(NODE is None, reason="Node.js not installed")
def test_js_matches_python(exported, tmp_path):
    model, _, model_path = exported
    pts = _points(25, 7)
    f63 = np.stack([hu.to_features(p, 640, 480) for p in pts])
    seq = [[38, 0.9, i * 0.1] for i in range(25)] + [[None, 0.0, 2.6 + i * 0.1] for i in range(5)] \
        + [[26, 0.8, 3.2 + i * 0.1] for i in range(25)]
    cases = {"points": pts.tolist(), "width": 640, "height": 480, "f63": f63.tolist(),
             "sequence": seq, "labels": {str(k): v for k, v in hu.load_labels().items()}}

    js = _run_node(model_path, cases, tmp_path)

    assert np.allclose(js["features"], f63, atol=1e-5)                        # toFeatures
    assert np.allclose(js["shape"], hu.shape_features(f63), atol=1e-5)       # shapeFeatures
    assert np.allclose(js["probs"], model.predict_proba(f63), atol=1e-4)     # network
    # smoother + word builder: replay the same script in Python
    sm, wb, stable = app.SignSmoother(), app.WordBuilder(hold=1.0), []
    labels = hu.load_labels()
    for label, conf, t in seq:
        s = sm.update(label, conf)
        stable.append(s)
        wb.update(labels.get(s) if s is not None else None, t)
    assert js["stable"] == stable
    assert js["typed"] == wb.text == "১দ"
