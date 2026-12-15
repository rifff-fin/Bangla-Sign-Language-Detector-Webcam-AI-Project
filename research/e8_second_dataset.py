"""E8 - Do the findings hold on a second, independent dataset? (BSL-Static-48)

BSL-Static-48 (Mendeley Data 2026, CC BY 4.0): other people (5 volunteers), another camera (1920x1080),
another MediaPipe model (Holistic), the same 47 signs (its extra sign, visarga, is left out). Original photos
only; get the files with  python research/get_bsl48.py .

1. Near-copies: is the closest same-sign sample of a volunteer the one recorded just before or after it?
2. Protocols inside BSL-Static-48, the same 11 classifier/feature settings as E1:
   random 80:20 split (5 seeds) vs. leave-one-volunteer-out (LOVO, 5 folds), and the blocked split
   (5 folds over recording order, 2 samples left out on each side) for the application's model.
3. Across datasets (application's model, with mirrored copies): trained on all of BdSL47 and tested on each
   BSL-Static-48 volunteer, and the other way round (tested on each BdSL47 fold of 2 subject folders).
4. Same sign, same hand shape? Without any classifier: for every sign, the distance between its mean shape
   features (joint angles and fingertip distances, standardised on BdSL47) in BSL-Static-48 and in BdSL47,
   counted as how many *other* BdSL47 signs lie closer; plus a typical sample (medoid) of every sign in each
   dataset, in the hand's own frame (robust.hand_frame), for the figure.
5. Depth check: the two MediaPipe models give depth (z) on different scales (BSL-Static-48 about half), and
   depth enters the shape features. Part 4 is repeated with BSL-Static-48 depth rescaled to BdSL47's spread
   (1st-99th percentile, no labels used) and with depth left out; the BdSL47 -> BSL-Static-48 test of part 3
   is repeated with the rescaled depth.

Run:  python research/e8_second_dataset.py     (about 15-20 min)
"""
import argparse

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import common as c
import robust
from e1_protocols import CONFIGS, RANDOM_SEEDS
from e7_recordings import neighbour_stats

hu = c.hu

N_BLOCKS = 5
GAP = 2


def run_one(model, X_tr, y_tr, X_te, y_te, mirror=False):
    r = c.fit_predict(model, X_tr, y_tr, X_te, mirror=mirror)
    return {"acc": accuracy_score(y_te, r["pred"]), "f1": f1_score(y_te, r["pred"], average="macro"),
            "pred": r["pred"]}


def z_spread(X):
    z = X.reshape(-1, 21, 3)[:, :, 2]
    lo, hi = np.percentile(z, [1, 99])
    return hi - lo


def scale_z(X, f):
    P = X.reshape(-1, 21, 3).copy()
    P[:, :, 2] *= f
    return P.reshape(len(X), 63)


def closer_counts(Xb, yb, Xd, yd):
    """For every sign: how many other BdSL47 signs lie closer to the sign's BSL-Static-48 mean shape than the
    same BdSL47 sign does, and the same the other way round. Also returns the standardised shapes."""
    Sd = hu.shape_features(Xd)
    mu, sd = Sd.mean(0), Sd.std(0) + 1e-6
    Zb, Zd = (hu.shape_features(Xb) - mu) / sd, (Sd - mu) / sd
    signs = range(47)
    Cb = np.stack([Zb[yb == k].mean(0) for k in signs])
    Cd = np.stack([Zd[yd == k].mean(0) for k in signs])
    D = np.linalg.norm(Cb[:, None] - Cd[None], axis=2)        # D[i, j]: BSL-Static-48 sign i vs BdSL47 sign j
    return ([int(np.sum(D[k] < D[k, k])) for k in signs], [int(np.sum(D[:, k] < D[k, k])) for k in signs], Zb, Zd)


def sign_forms(b, d):
    """Classifier-free check (parts 4 and 5 of the docstring)."""
    Xb, yb = c.matrix(b, "norm"), b["label"].to_numpy()
    Xd, yd = c.matrix(d, "norm"), d["label"].to_numpy()
    signs = range(47)
    to_bdsl, to_bsl, Zb, Zd = closer_counts(Xb, yb, Xd, yd)
    ratio = z_spread(Xd) / z_spread(Xb)
    depth = {"z_ratio": float(ratio)}
    for name, (xb, xd) in {"z_rescaled": (scale_z(Xb, ratio), Xd), "no_z": (scale_z(Xb, 0), scale_z(Xd, 0))}.items():
        a, r, _, _ = closer_counts(xb, yb, xd, yd)
        depth[name] = {"closer_bdsl47": a, "closer_bsl48": r}

    def medoid(Z, X, y, k):
        i = np.flatnonzero(y == k)
        return X[i[np.argmin(((Z[i] - Z[i].mean(0)) ** 2).sum(1))]]

    shapes = {}
    for k in signs:
        a = robust.hand_frame(medoid(Zd, Xd, yd, k)[None])[0]
        m = medoid(Zb, Xb, yb, k)
        # the classifier sees both hands alike (mirrored copies), so draw the BSL-Static-48 hand mirrored
        # when that version is closer to the BdSL47 one
        both = [robust.hand_frame(v[None])[0] for v in (m, hu.mirror_features(m[None])[0])]
        shapes[k] = {"bdsl47": a.round(4).tolist(), "bsl48": min(both, key=lambda q: np.abs(q - a).sum()).round(4).tolist()}
    return {"closer_bdsl47": to_bdsl, "closer_bsl48": to_bsl, "depth": depth,
            "n_bsl48": [int(np.sum(yb == k)) for k in signs], "n_bdsl47": [int(np.sum(yd == k)) for k in signs],
            "shapes": shapes}


def summarise_cross(r, groups, y_true):
    per = {g: float(np.mean(r["pred"][groups == g] == y_true[groups == g])) for g in sorted(set(groups))}
    return {"acc": r["acc"], "f1": r["f1"], "per_group": per,
            "per_sign": {int(k): float(np.mean(r["pred"][y_true == k] == k)) for k in sorted(set(y_true))}}


def cross_z(b, d, ratio):
    """Part 5: BdSL47 -> BSL-Static-48 with the test set's depth rescaled (application's model, mirrored)."""
    yb = b["label"].to_numpy()
    r = run_one("mlp_shape", c.matrix(d, "norm"), d["label"].to_numpy(), scale_z(c.matrix(b, "norm"), ratio), yb,
                True)
    return summarise_cross(r, b["fold"].to_numpy(), yb)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    old = c.load_json("e8_second_dataset")
    if old and not args.force:                                 # parts 4-5 were added later: add them if missing
        if "depth" not in old.get("forms", {}) or "bdsl47->bsl48|z_rescaled" not in old["cross"]:
            b, d = c.load_bsl48(), c.load_bdsl47()
            old["forms"] = sign_forms(b, d)
            old["cross"]["bdsl47->bsl48|z_rescaled"] = cross_z(b, d, old["forms"]["depth"]["z_ratio"])
            c.save_json("e8_second_dataset", old)
            c.log("e8: added sign forms and depth check")
        c.log("e8: results exist (use --force to recompute)")
        return
    b = c.load_bsl48()
    d = c.load_bdsl47()
    neighbours = {rep: neighbour_stats(b, rep) for rep in ("raw", "norm")}
    c.log(f"e8: neighbours {neighbours['norm']}")

    yb, vol, order = b["label"].to_numpy(), b["fold"].to_numpy(), b["order"].to_numpy()
    Xb = {"raw": c.matrix(b, "raw"), "norm": c.matrix(b, "norm")}
    n_file = b.groupby(["subject", "label"])["order"].transform("count").to_numpy()
    pos = order / n_file
    block = np.minimum((pos * N_BLOCKS).astype(int), N_BLOCKS - 1)
    jobs, keys = [], []
    for model, rep in CONFIGS:
        for seed in RANDOM_SEEDS:
            tr, te = train_test_split(np.arange(len(b)), test_size=0.2, stratify=yb, random_state=seed)
            jobs.append((run_one, model, Xb[rep][tr], yb[tr], Xb[rep][te], yb[te]))
            keys.append(("random", f"{model}|{rep}", f"seed{seed}"))
        for v in sorted(set(vol)):
            tr, te = np.flatnonzero(vol != v), np.flatnonzero(vol == v)
            jobs.append((run_one, model, Xb[rep][tr], yb[tr], Xb[rep][te], yb[te]))
            keys.append(("lovo", f"{model}|{rep}", v))
    for j in range(N_BLOCKS):                                  # blocked split, application's classifier
        test = block == j
        near = np.zeros(len(b), bool)
        for (s, lab), idx in b.groupby(["subject", "label"]).groups.items():
            idx = np.asarray(idx)
            o = order[idx]
            t = o[test[idx]]
            if len(t):
                near[idx] = ~test[idx] & ((o >= t.min() - GAP) & (o <= t.max() + GAP))
        tr, te = np.flatnonzero(~test & ~near), np.flatnonzero(test)
        jobs.append((run_one, "mlp_shape", Xb["norm"][tr], yb[tr], Xb["norm"][te], yb[te]))
        keys.append(("blocked", "mlp_shape|norm", f"block{j}"))
    Xd, yd = c.matrix(d, "norm"), d["label"].to_numpy()
    jobs.append((run_one, "mlp_shape", Xd, yd, Xb["norm"], yb, True))
    keys.append(("cross", "bdsl47->bsl48", "all"))
    jobs.append((run_one, "mlp_shape", Xb["norm"], yb, Xd, yd, True))
    keys.append(("cross", "bsl48->bdsl47", "all"))
    c.log(f"e8: {len(jobs)} fits on {c.N_JOBS} workers")
    out = c.parallel(jobs)

    res = {"neighbours": neighbours, "random": {}, "lovo": {}, "blocked": {}, "cross": {}}
    for (kind, cfg, key), r in zip(keys, out):
        if kind == "cross":
            if cfg == "bdsl47->bsl48":
                res["cross"][cfg] = summarise_cross(r, vol, yb)
            else:
                res["cross"][cfg] = summarise_cross(r, d["fold"].to_numpy(), yd)
        else:
            res[kind].setdefault(cfg, {})[key] = {"acc": r["acc"], "f1": r["f1"]}
    res["forms"] = sign_forms(b, d)
    res["cross"]["bdsl47->bsl48|z_rescaled"] = cross_z(b, d, res["forms"]["depth"]["z_ratio"])
    res["n_samples"] = len(b)
    res["volunteers"] = sorted(set(vol))
    c.save_json("e8_second_dataset", res)
    c.log("e8: done")


if __name__ == "__main__":
    main()
