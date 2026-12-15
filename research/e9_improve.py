"""E9 - Better accuracy on new signers: hand-frame features, hand augmentation, and more signers.

Variants (robust.py, all with mirrored copies like the application):
  base      : the application's model (MLP + shape features)
  frame     : + the 21 points in the hand's own coordinate frame
  aug       : + training copies with other finger lengths and slightly turned hands
  frame_aug : both (our proposed model)

1. BdSL47, leave-subjects-out (10 folds): every variant.
2. BSL-Static-48, leave-one-volunteer-out (5 folds): every variant.
3. Across datasets: every variant trained on all of BdSL47 and tested on BSL-Static-48 (per volunteer).
   The design was fixed before BSL-Static-48 was used, so 2 and 3 are an independent check.
4. More signers: base and frame_aug trained on the other dataset as well (BdSL47 LSO folds + all of
   BSL-Static-48; BSL-Static-48 LOVO folds + all of BdSL47).
5. Confidence on new signers (BdSL47 LSO, base and frame_aug): accuracy and share of accepted samples
   when only predictions with a maximum probability >= t are accepted, and the calibration error.

Run:  python research/e9_improve.py     (about 45-60 min on 6 parallel workers)
"""
import argparse

import numpy as np
from sklearn.metrics import f1_score

import common as c
import robust

THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
POOLED = ["base", "frame_aug"]


def run_one(variant, X_tr, y_tr, X_te, y_te, keep_conf=False):
    r = robust.fit_predict(variant, X_tr, y_tr, X_te)
    out = {"acc": float(np.mean(r["pred"] == y_te)), "f1": float(f1_score(y_te, r["pred"], average="macro")),
           "pred": r["pred"], "fit_s": r["fit_s"]}
    if keep_conf:
        out["conf"] = r["proba"].max(1)
    return out


def calibration(conf, correct, bins=15):
    """Expected calibration error (equal-width bins) and accuracy/coverage at each threshold."""
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    at = {str(t): {"coverage": float(np.mean(conf >= t)),
                   "accuracy": float(correct[conf >= t].mean()) if np.any(conf >= t) else None}
          for t in THRESHOLDS}
    return {"ece": float(ece), "mean_conf": float(conf.mean()), "accuracy": float(correct.mean()), "at": at}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e9_improve") and not args.force:
        c.log("e9: results exist (use --force to recompute)")
        return
    d, b = c.load_bdsl47(), c.load_bsl48()
    Xd, yd, fd = c.matrix(d, "norm"), d["label"].to_numpy(), d["fold"].to_numpy()
    Xb, yb, vb = c.matrix(b, "norm"), b["label"].to_numpy(), b["fold"].to_numpy()
    vols = sorted(set(vb))
    jobs, keys = [], []
    for v in robust.VARIANTS:                                       # 1. BdSL47 LSO (+ confidence for 5.)
        for f in c.FOLDS:
            tr, te = fd != f, fd == f
            jobs.append((run_one, v, Xd[tr], yd[tr], Xd[te], yd[te], v in POOLED))
            keys.append(("bdsl47_lso", v, f))
    for v in POOLED:                                                # 4. + all of BSL-Static-48
        for f in c.FOLDS:
            tr, te = fd != f, fd == f
            jobs.append((run_one, v, np.vstack([Xd[tr], Xb]), np.concatenate([yd[tr], yb]), Xd[te], yd[te]))
            keys.append(("bdsl47_lso_pooled", v, f))
    for v in robust.VARIANTS:                                       # 3. across datasets
        jobs.append((run_one, v, Xd, yd, Xb, yb))
        keys.append(("cross", v, "all"))
    for v in POOLED:                                                # 4. + all of BdSL47
        for vol in vols:
            tr, te = vb != vol, vb == vol
            jobs.append((run_one, v, np.vstack([Xb[tr], Xd]), np.concatenate([yb[tr], yd]), Xb[te], yb[te]))
            keys.append(("bsl48_lovo_pooled", v, vol))
    for v in robust.VARIANTS:                                       # 2. BSL-Static-48 LOVO
        for vol in vols:
            tr, te = vb != vol, vb == vol
            jobs.append((run_one, v, Xb[tr], yb[tr], Xb[te], yb[te]))
            keys.append(("bsl48_lovo", v, vol))
    c.log(f"e9: {len(jobs)} fits on {c.N_JOBS} workers")
    out = c.parallel(jobs)

    res = {k: {} for k in ("bdsl47_lso", "bdsl47_lso_pooled", "bsl48_lovo", "bsl48_lovo_pooled", "cross",
                           "confidence")}
    conf = {}
    for (kind, v, key), r in zip(keys, out):
        if kind == "cross":
            per = {vol: float(np.mean(r["pred"][vb == vol] == yb[vb == vol])) for vol in vols}
            res["cross"][v] = {"acc": r["acc"], "f1": r["f1"], "per_volunteer": per}
            continue
        res[kind].setdefault(v, {})[key] = {"acc": r["acc"], "f1": r["f1"], "fit_s": r["fit_s"]}
        if "conf" in r:
            te = fd == key
            conf.setdefault(v, ([], []))
            conf[v][0].append(r["conf"])
            conf[v][1].append(r["pred"] == yd[te])
    for v, (cf, ok) in conf.items():
        res["confidence"][v] = calibration(np.concatenate(cf), np.concatenate(ok).astype(float))
    res["variants"] = robust.VARIANTS
    res["settings"] = {"finger_scale": robust.FINGER_SCALE, "max_turn_deg": float(np.degrees(robust.MAX_TURN)),
                       "aug_copies": robust.AUG_COPIES}
    c.save_json("e9_improve", res)
    c.log("e9: done")


if __name__ == "__main__":
    main()
