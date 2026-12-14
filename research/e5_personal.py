"""E5 - How many of a new signer's own samples does the model need?

Leave-subjects-out (10 folds). The held-out signers (alphabet subject i + digit subject i) give
k calibration samples per sign (the first k in recording order, k = 0..50). The model is trained on
all other subjects + these calibration samples (counted once, or repeated 10 times) and tested on
the held-out signers' remaining samples (order >= 50), which are never used for calibration.

Note: calibration and test samples come from the same recording sitting, so this is an optimistic
estimate of what recording yourself on another day gives.

Run:  python research/e5_personal.py
"""
import argparse

import numpy as np

import common as c

KS = [0, 1, 3, 5, 10, 25, 50]
WEIGHTS = [1, 10]


def run_one(X_tr, y_tr, w_tr, X_te, y_te):
    r = c.fit_predict("mlp_shape", X_tr, y_tr, X_te, mirror=True, weights=w_tr)
    return float(np.mean(r["pred"] == y_te))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e5_personal") and not args.force:
        c.log("e5: results exist (use --force to recompute)")
        return
    d = c.load_bdsl47()
    X, y = c.matrix(d, "norm"), d["label"].to_numpy()
    fold, order = d["fold"].to_numpy(), d["order"].to_numpy()
    jobs, keys = [], []
    for f in c.FOLDS:
        held = fold == f
        test = held & (order >= 50)
        for k in KS:
            calib = held & (order < k)
            for w in (WEIGHTS if k > 0 else [1]):
                tr = (~held) | calib
                weights = np.where(calib[tr], w, 1)
                jobs.append((run_one, X[tr], y[tr], weights, X[test], y[test]))
                keys.append((f, k, w))
    c.log(f"e5: {len(jobs)} fits")
    out = c.parallel(jobs)
    res = {}
    for (f, k, w), acc in zip(keys, out):
        res.setdefault(f"k={k}|w={w}", {"k": k, "w": w, "folds": {}})["folds"][f] = acc
    c.save_json("e5_personal", {"configs": res, "ks": KS, "weights": WEIGHTS})
    c.log("e5: done")


if __name__ == "__main__":
    main()
