"""E10 - More signers or more samples per signer? And does the MLP's regularization change the picture?

Leave-subjects-out on BdSL47 (10 folds), the application's model (MLP + shape features, mirrored copies).
1. Training data: n signer pairs (n alphabet + n digit folders, chosen at random among the 9 + 9 training
   folders of the fold; the n = 2 choice contains the n = 1 choice, and so on) and m samples per sign and
   folder, evenly spaced over the recording (m = all: about 100).
2. Sensitivity: L2 penalty alpha = 1e-4, 1e-2, 1e-1 (the application uses 1e-3; E2 has that result).

Run:  python research/e10_budget.py     (about 20-30 min)
"""
import argparse

import numpy as np

import common as c
import robust

NS = [1, 2, 4, 6, 9]
MS = [5, 10, 25, 0]              # 0 = all samples
ALPHAS = [1e-4, 1e-2, 1e-1]


def run_one(X_tr, y_tr, X_te, y_te, alpha=1e-3):
    r = robust.fit_predict("base", X_tr, y_tr, X_te, alpha=alpha)
    return float(np.mean(r["pred"] == y_te))


def spaced(d, m):
    """Mask: m samples per (subject folder, sign), evenly spaced over the recording (m = 0: all)."""
    if m == 0:
        return np.ones(len(d), bool)
    keep = np.zeros(len(d), bool)
    order = d["order"].to_numpy()
    for _, idx in d.groupby(["subject", "label"]).groups.items():
        idx = np.asarray(idx)
        pos = np.unique(np.round(np.linspace(0, len(idx) - 1, m)).astype(int))
        ranks = np.argsort(np.argsort(order[idx]))
        keep[idx[np.isin(ranks, pos)]] = True
    return keep


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e10_budget") and not args.force:
        c.log("e10: results exist (use --force to recompute)")
        return
    d = c.load_bdsl47()
    X, y, fold = c.matrix(d, "norm"), d["label"].to_numpy(), d["fold"].to_numpy()
    masks = {m: spaced(d, m) for m in MS}
    jobs, keys = [], []
    for i, f in enumerate(c.FOLDS):
        te = fold == f
        others = np.random.default_rng(c.SEED + i).permutation([g for g in c.FOLDS if g != f])
        for n in NS:
            chosen = np.isin(fold, others[:n])
            for m in MS:
                tr = chosen & masks[m]
                jobs.append((run_one, X[tr], y[tr], X[te], y[te]))
                keys.append(("budget", f"n={n}|m={m}", f))
        for a in ALPHAS:
            jobs.append((run_one, X[~te], y[~te], X[te], y[te], a))
            keys.append(("alpha", f"{a:g}", f))
    idx = sorted(range(len(jobs)), key=lambda k: -len(jobs[k][2]))   # biggest fits first
    jobs, keys = [jobs[k] for k in idx], [keys[k] for k in idx]
    c.log(f"e10: {len(jobs)} fits on {c.N_JOBS} workers")
    out = c.parallel(jobs)
    res = {"budget": {}, "alpha": {}}
    for (kind, cfg, f), acc in zip(keys, out):
        res[kind].setdefault(cfg, {})[f] = acc
    res.update(ns=NS, ms=MS, alphas=ALPHAS)
    c.save_json("e10_budget", res)
    c.log("e10: done")


if __name__ == "__main__":
    main()
