"""E2 - Ablation of the app's design choices, on unseen signers (leave-subjects-out, 10 folds).

  shape features : hand-shape numbers (joint angles, finger spread, ...) added to the 63 coordinates
  mirror         : left/right flipped copies of every training sample
Each model is tested on the held-out signers as recorded, and on a mirrored copy of the same test
set (what a left-handed signer would look like; BdSL47 signers are recorded with one hand).

Run:  python research/e2_ablation.py
"""
import argparse

import numpy as np

import common as c
import hand_utils as hu

CONFIGS = [("mlp", False), ("mlp", True), ("mlp_shape", False), ("mlp_shape", True)]


def run_one(model, mirror, X_tr, y_tr, X_te, y_te):
    X_both = np.vstack([X_te, hu.mirror_features(X_te)])
    r = c.fit_predict(model, X_tr, y_tr, X_both, mirror=mirror)
    n = len(X_te)
    return {"acc": float(np.mean(r["pred"][:n] == y_te)), "acc_mirrored": float(np.mean(r["pred"][n:] == y_te)),
            "fit_s": r["fit_s"]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e2_ablation") and not args.force:
        c.log("e2: results exist (use --force to recompute)")
        return
    d = c.load_bdsl47()
    X, y, fold = c.matrix(d, "norm"), d["label"].to_numpy(), d["fold"].to_numpy()
    jobs, keys = [], []
    for model, mirror in CONFIGS:
        for f in c.FOLDS:
            te = fold == f
            jobs.append((run_one, model, mirror, X[~te], y[~te], X[te], y[te]))
            keys.append((model, mirror, f))
    c.log(f"e2: {len(jobs)} fits")
    out = c.parallel(jobs)
    res = {}
    for (model, mirror, f), r in zip(keys, out):
        res.setdefault(f"{model}|mirror={mirror}", {"model": model, "mirror": mirror, "folds": {}})["folds"][f] = r
    c.save_json("e2_ablation", {"configs": res})
    c.log("e2: done")


if __name__ == "__main__":
    main()
