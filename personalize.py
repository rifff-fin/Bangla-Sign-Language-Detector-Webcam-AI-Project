"""Personal model: the sign model retrained with samples of YOUR hand.

The web app keeps the hand shapes of the letters of every word you pick from the suggestions:
once you pick a word, its signs are known, so each spelled sample gets its true label. With
"Update my model" (web app, needs `python start.py`), this module trains the same model as
train.py on BdSL47 + your recordings + these samples (counted 10 times, as in the research
paper, research/e11_picked_words.py) and exports it to web/personal_model.json.

    python personalize.py samples.json     # samples.json = [[label, f0, ..., f62], ...]
    python personalize.py --forget         # delete the personal model

Everything stays on this computer.
"""
import argparse
import json
import math
import sys
import time

import joblib
import numpy as np
import pandas as pd

import export_web
import hand_utils as hu
import train

WEIGHT = 10                                   # own samples counted 10 times (paper, E5 and E11)
MAX_SAMPLES = 5000
MODEL_OUT = hu.ROOT / "models" / "personal_model.joblib"
WEB_OUT = hu.ROOT / "web" / "personal_model.json"
SAMPLES_OUT = hu.ROOT / "models" / "personal_samples.json"


def parse_samples(raw, max_samples=MAX_SAMPLES):
    """[[label, 63 numbers], ...] -> X (n, 63), y (n,). Raises ValueError for anything else."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("no samples")
    if len(raw) > max_samples:
        raise ValueError(f"too many samples (at most {max_samples})")
    X, y = [], []
    for row in raw:
        if not isinstance(row, list) or len(row) != 1 + hu.NUM_FEATURES:
            raise ValueError(f"each sample must be [label, {hu.NUM_FEATURES} numbers]")
        label, feats = row[0], row[1:]
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label <= 46:
            raise ValueError("labels must be sign ids 0-46")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and abs(v) < 100
                   for v in feats):
            raise ValueError("features must be finite numbers")
        X.append(feats)
        y.append(label)
    return np.asarray(X, np.float32), np.asarray(y, int)


def base_data():
    """BdSL47 + your own recordings (data/my_samples.csv), like train.py."""
    frames = [d for d in (train.load_csv(train.BDSL_CSV), train.load_csv(train.MY_CSV)) if not d.empty]
    if not frames:
        raise SystemExit("No training data. Run: python prepare_bdsl47.py --download")
    df = pd.concat(frames, ignore_index=True)
    return df[train.FEATURES].to_numpy(np.float32), df["label"].to_numpy(int)


def train_personal(X_own, y_own, weight=WEIGHT, model_kind="mlp"):
    """Train on the base data + own samples (x weight), with mirrored copies; save + export."""
    X_base, y_base = base_data()
    X = np.vstack([X_base, np.repeat(X_own, weight, axis=0)])
    y = np.concatenate([y_base, np.repeat(y_own, weight)])
    X, y = np.vstack([X, hu.mirror_features(X)]), np.concatenate([y, y])
    start = time.time()
    model = train.make_model(model_kind).fit(X, y)
    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_OUT, compress=3)
    data = export_web.export_model(model, hu.load_labels())
    if export_web.REPORT_FILE.exists():   # keep the look-alike rates measured for the base model
        report = json.loads(export_web.REPORT_FILE.read_text(encoding="utf-8"))
        data["look_alikes"] = report.get("look_alikes", {})
    data["personal"] = {"date": time.strftime("%Y-%m-%d %H:%M"), "own_samples": int(len(y_own)),
                        "weight": weight, "signs": sorted({int(v) for v in y_own}),
                        "train_seconds": round(time.time() - start)}
    WEB_OUT.parent.mkdir(parents=True, exist_ok=True)
    WEB_OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    SAMPLES_OUT.write_text(json.dumps(np.column_stack([y_own, X_own]).tolist()), encoding="utf-8")
    return data["personal"]


def forget():
    """Delete the personal model (the app then uses the normal model again)."""
    for path in (MODEL_OUT, WEB_OUT, SAMPLES_OUT):
        path.unlink(missing_ok=True)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", nargs="?", help="JSON file: [[label, f0, ..., f62], ...]")
    parser.add_argument("--forget", action="store_true", help="delete the personal model")
    args = parser.parse_args(argv)
    if args.forget:
        forget()
        print("Personal model deleted.")
        return None
    if not args.samples:
        parser.error("give a samples file or --forget")
    with open(args.samples, encoding="utf-8") as f:
        X, y = parse_samples(json.load(f))
    info = train_personal(X, y)
    print(f"Personal model trained with {info['own_samples']} own samples ({len(info['signs'])} signs) "
          f"in {info['train_seconds']} s -> {WEB_OUT}")
    return info


if __name__ == "__main__":
    main()
