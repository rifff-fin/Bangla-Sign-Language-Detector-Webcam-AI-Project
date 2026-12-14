"""E7 - Are neighbouring samples near-copies? Random vs. blocked splits of the same people.

Every BdSL47 sign file holds about 100 samples of one person, in the order they were recorded. If
neighbouring samples are near-copies of each other (as consecutive video frames are), a random split puts
a near-copy of almost every test sample into training, and the score says little about a new recording.

1. Neighbours: for every sample, is the closest sample of the same sign and subject folder the one
   recorded just before or after it? Compared with the share expected if the order were random.
2. Blocked split (all 20 subject folders in training): 5 folds; fold j tests on samples 20j..20j+19 of
   every sign file (fold 4 also takes samples 100-101), and the 2 samples on each side of the test block
   are left out of training. Same people, but a stretch of their recording the model never saw.
   Same 11 classifier/feature settings as E1.
3. One person (alphabet subjects, the app's model): trained on half of one subject's samples and tested on
   the other half: a random half, every other sample, or the first half (tested on the second half).

Run:  python research/e7_recordings.py     (about 10-15 min on 6 parallel workers)
"""
import argparse

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors

import common as c
from e1_protocols import CONFIGS

BLOCK = 20          # samples per test block
N_BLOCKS = 5
GAP = 2             # samples left out of training on each side of the test block
ONE_PERSON = ("random", "alternate", "first_half")


def block_splits(order):
    """-> [(j, train_index, test_index)] for the blocked 5-fold split."""
    block = np.minimum(order // BLOCK, N_BLOCKS - 1)
    out = []
    for j in range(N_BLOCKS):
        lo, hi = BLOCK * j, (BLOCK * (j + 1) - 1 if j < N_BLOCKS - 1 else 10 ** 6)
        test = block == j
        gap = ~test & (((order >= lo - GAP) & (order < lo)) | ((order > hi) & (order <= hi + GAP)))
        out.append((j, np.flatnonzero(~test & ~gap), np.flatnonzero(test)))
    return out


def one_person_split(kind, order, rng):
    if kind == "random":
        return rng.random(len(order)) < 0.5
    if kind == "alternate":
        return order % 2 == 0
    return order < 50                                     # first half -> train


def neighbour_stats(d, rep):
    """Share of samples whose nearest same-sign, same-folder sample is the previous/next one, the share
    expected by chance, and the median distance to the previous/next sample vs. to any other sample."""
    hits, chance, d_adj, d_any = [], [], [], []
    for _, g in d.groupby(["subject", "label"]):
        g = g.sort_values("order")
        X, o = c.matrix(g, rep), g["order"].to_numpy()
        n = len(o)
        _, idx = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)
        hits.append(np.abs(o[idx[:, 1]] - o) == 1)
        n_adj = np.where((o == o.min()) | (o == o.max()), 1, 2)
        chance.append(n_adj / (n - 1))
        dist = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        d_adj.append(np.diag(dist, 1))
        d_any.append(dist[np.triu_indices(n, 1)])
    return {"adjacent_share": float(np.mean(np.concatenate(hits))),
            "chance_share": float(np.mean(np.concatenate(chance))),
            "median_dist_adjacent": float(np.median(np.concatenate(d_adj))),
            "median_dist_any": float(np.median(np.concatenate(d_any)))}


def run_one(model, X_tr, y_tr, X_te, y_te):
    r = c.fit_predict(model, X_tr, y_tr, X_te)
    return {"acc": accuracy_score(y_te, r["pred"]), "f1": f1_score(y_te, r["pred"], average="macro")}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e7_recordings") and not args.force:
        c.log("e7: results exist (use --force to recompute)")
        return
    d = c.load_bdsl47()
    neighbours = {rep: neighbour_stats(d, rep) for rep in ("raw", "norm")}
    c.log(f"e7: neighbours {neighbours}")

    y, order = d["label"].to_numpy(), d["order"].to_numpy()
    X = {"raw": c.matrix(d, "raw"), "norm": c.matrix(d, "norm")}
    jobs, keys = [], []
    for model, rep in CONFIGS:
        for j, tr, te in block_splits(order):
            jobs.append((run_one, model, X[rep][tr], y[tr], X[rep][te], y[te]))
            keys.append(("blocked", f"{model}|{rep}", f"block{j}"))
    rng = np.random.default_rng(c.SEED)
    alpha = d[d["part"] == "alpha"]
    for s in sorted(alpha["subject"].unique()):
        g = alpha[alpha["subject"] == s]
        Xs, ys, os_ = c.matrix(g, "norm"), g["label"].to_numpy(), g["order"].to_numpy()
        for kind in ONE_PERSON:
            tr = one_person_split(kind, os_, rng)
            jobs.append((run_one, "mlp_shape", Xs[tr], ys[tr], Xs[~tr], ys[~tr]))
            keys.append(("one_person", kind, s))
    c.log(f"e7: {len(jobs)} fits on {c.N_JOBS} workers")
    out = c.parallel(jobs)

    blocked, one = {}, {k: {} for k in ONE_PERSON}
    for (kind, a, b), r in zip(keys, out):
        if kind == "blocked":
            model, rep = a.split("|")
            blocked.setdefault(a, {"model": model, "rep": rep, "blocks": {}})["blocks"][b] = r
        else:
            one[a][b] = r
    c.save_json("e7_recordings", {"neighbours": neighbours, "blocked": blocked, "one_person": one,
                                  "block": BLOCK, "gap": GAP})
    c.log("e7: done")


if __name__ == "__main__":
    main()
