"""Step 7 (web version): export the trained network so the browser can run it.
(Easiest: just run `python start.py`, which does this for you and opens the app.)

Run after:  python train.py            (the default model is the small neural network)
Then:       python export_web.py
            python -m http.server 8000 --directory web
            open http://localhost:8000

Writes web/model.json (scaler + network weights + labels), copies the MediaPipe
hand model into web/, and makes small sign photos for the "Learn the signs" list.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import hand_utils as hu

MODEL_FILE = hu.ROOT / "models" / "bdsl_model.joblib"
REPORT_FILE = hu.ROOT / "models" / "train_report.json"
WEB_DIR = hu.ROOT / "web"


def _round(a, digits=6):
    return [float(f"{v:.{digits}g}") for v in np.asarray(a, dtype=np.float64).ravel()]


def export_model(model, labels):
    """sklearn pipeline (shape features -> scaler -> MLP) -> plain dict for JSON."""
    steps = [s for _, s in model.steps] if hasattr(model, "steps") else [model]
    if not steps or not isinstance(steps[-1], MLPClassifier):
        raise SystemExit("The saved model is not the neural network. Run: python train.py --model mlp")
    shape = next((s for s in steps if isinstance(s, FunctionTransformer)), None)
    scaler = next((s for s in steps if isinstance(s, StandardScaler)), None)
    mlp = steps[-1]
    if mlp.out_activation_ != "softmax" or mlp.activation != "relu":
        raise SystemExit(f"This model cannot be used in the web app (hidden={mlp.activation}, "
                         f"output={mlp.out_activation_}, {len(mlp.classes_)} sign(s)). It needs the "
                         "small neural network and at least 3 signs. Run: python train.py")
    n_in = mlp.coefs_[0].shape[0]
    classes = [int(c) for c in mlp.classes_]
    return {
        "format": "bdsl-mlp-v1",
        "features": hu.SHAPE_FEATURES_VERSION if shape is not None else "raw63",
        "n_inputs": int(n_in),
        "classes": classes,
        "labels": {str(c): labels.get(c, "?") for c in classes},
        "scaler": {"mean": _round(scaler.mean_ if scaler is not None else np.zeros(n_in)),
                   "scale": _round(scaler.scale_ if scaler is not None else np.ones(n_in))},
        "layers": [{"W": [_round(row) for row in W], "b": _round(b)}
                   for W, b in zip(mlp.coefs_, mlp.intercepts_)],
        "hidden_activation": "relu",
        "output_activation": "softmax",
    }


def make_thumbnails(out_dir, classes, width=200):
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in classes:
        img = hu.sign_photo(c, width=width)
        if img is not None:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                (out_dir / f"sign_{c:02d}.jpg").write_bytes(buf.tobytes())


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # print Bangla / "—" safely
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODEL_FILE))
    parser.add_argument("--out", default=str(WEB_DIR))
    args = parser.parse_args(argv)

    model_path, out = Path(args.model), Path(args.out)
    if not model_path.exists():
        raise SystemExit("No trained model yet. Run train.py first.")
    data = export_model(joblib.load(model_path), hu.load_labels())
    if REPORT_FILE.exists() and model_path == MODEL_FILE:
        report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
        data["trained"] = {k: report.get(k) for k in ("date", "test", "test_accuracy", "final_model_samples")}
        data["look_alikes"] = report.get("look_alikes", {})   # for the word guesser (words.js)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                                    encoding="utf-8")
    if hu.HAND_MODEL.exists():
        shutil.copyfile(hu.HAND_MODEL, out / "hand_landmarker.task")
    words_file = hu.ROOT / "assets" / "words_bn.txt"
    if words_file.exists():
        shutil.copyfile(words_file, out / "words_bn.txt")   # dictionary for word prediction
    make_thumbnails(out / "signs", data["classes"])
    size_kb = (out / "model.json").stat().st_size / 1024
    print(f"Exported {len(data['classes'])} signs, {data['n_inputs']} inputs -> {out / 'model.json'} "
          f"({size_kb:.0f} KB)")
    return data


if __name__ == "__main__":
    main()
    print("Try it:  python start.py   (opens the app in your browser)")
