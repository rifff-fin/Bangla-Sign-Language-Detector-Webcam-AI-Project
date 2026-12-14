"""E6 - Speed and size: can it run in real time on an ordinary laptop, even in a browser?

Measures on this machine (CPU only):
  - MediaPipe hand landmarker (IMAGE mode) per 640x480 frame, on the 47 example sign photos
  - features + classifier per frame in Python (scikit-learn) and in JavaScript (web/bdsl.js in Node)
  - model file sizes
Run:  python research/e6_speed.py
"""
import argparse
import json
import platform
import shutil
import subprocess
import time

import cv2
import joblib
import numpy as np

import common as c
import hand_utils as hu

MODEL = c.ROOT / "models" / "bdsl_model.joblib"
WEB_MODEL = c.ROOT / "web" / "model.json"


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=30)
        return out.stdout.strip() or platform.processor()
    except Exception:
        return platform.processor()


def mediapipe_times(repeats=5):
    landmarker = hu.create_landmarker()
    times, found = [], 0
    for path in sorted(hu.SIGNS_DIR.glob("sign_*.png")):
        frame = cv2.resize(hu.read_image(path), (c.WIDTH, c.HEIGHT))
        hu.detect_hand(landmarker, frame)                      # warm-up
        for _ in range(repeats):
            t0 = time.perf_counter()
            hand = hu.detect_hand(landmarker, frame)
            times.append(1000 * (time.perf_counter() - t0))
        found += hand is not None
    landmarker.close()
    return times, found


def python_classifier_times(n=2000):
    model = joblib.load(MODEL)
    d = c.load_bdsl47()
    X = c.matrix(d, "norm")[np.random.default_rng(0).integers(len(d), size=n)]
    model.predict_proba(X[:1])
    times = []
    for x in X:
        t0 = time.perf_counter()
        model.predict_proba(x[None])
        times.append(1000 * (time.perf_counter() - t0))
    return times


NODE_SCRIPT = """
import { readFileSync } from 'node:fs';
const m = await import(process.argv[2]);
const data = JSON.parse(readFileSync(process.argv[3], 'utf8'));
const clf = new m.Classifier(data);
const pts = Array.from({length: 21}, (_, i) => [0.4 + 0.01 * i, 0.5 - 0.005 * i, -0.01 * (i % 5)]);
for (let i = 0; i < 2000; i++) clf.probs(m.toFeatures(pts, 640, 480));   // warm-up (JIT)
const times = [];
for (let i = 0; i < 10000; i++) {
  const t0 = performance.now();
  clf.probs(m.toFeatures(pts, 640, 480));
  times.push(performance.now() - t0);
}
console.log(JSON.stringify({times, node: process.version}));
"""


def js_classifier_times():
    node = shutil.which("node")
    if not node:
        return None, None
    script = c.RESULTS / "cache" / "speed_check.mjs"
    script.write_text(NODE_SCRIPT, encoding="utf-8")
    out = subprocess.run([node, str(script), (c.ROOT / "web" / "bdsl.js").as_uri(), str(WEB_MODEL)],
                         capture_output=True, text=True, check=True, encoding="utf-8")
    r = json.loads(out.stdout)
    return r["times"], r["node"]


def stats(t):
    t = np.asarray(t, float)
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)), "n": int(len(t))}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e6_speed") and not args.force:
        c.log("e6: results exist (use --force to recompute)")
        return
    mp_t, found = mediapipe_times()
    py_t = python_classifier_times()
    js_t, node_version = js_classifier_times()
    model = joblib.load(MODEL)
    mlp = model.steps[-1][1]
    n_params = int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_))
    res = {
        "machine": {"cpu": cpu_name(), "python": platform.python_version(), "node": node_version,
                    "os": platform.platform()},
        "mediapipe": {**stats(mp_t), "photos_with_hand": found, "photos": 47},
        "python_classifier": stats(py_t),
        "js_classifier": stats(js_t) if js_t else None,
        "sizes_kb": {"joblib": MODEL.stat().st_size / 1024, "web_model_json": WEB_MODEL.stat().st_size / 1024,
                     "hand_landmarker_task": hu.HAND_MODEL.stat().st_size / 1024},
        "mlp_parameters": n_params,
    }
    c.save_json("e6_speed", res)
    c.log(f"e6: {json.dumps(res, indent=1)}")


if __name__ == "__main__":
    main()
