"""E1 - Does the evaluation protocol matter? Random 80:20 split vs. unseen signers.

Random split: 5 stratified 80:20 splits of all 47,000 samples (the protocol of the BdSL47 article),
so the same people appear in training and test.
Leave-subjects-out (LSO): 10 folds; fold i tests on alphabet subject i + digit subject i, which were
never seen in training.

Features: 'raw' = the 63 CSV numbers as published (image-relative), 'norm' = wrist-relative,
size-normalized (the app's features). 'mlp_shape' adds the app's hand-shape features.

Run:  python research/e1_protocols.py     (about 30-60 min on 6 parallel workers)
"""
import argparse

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import common as c

CONFIGS = [("knn", "raw"), ("svm", "raw"), ("lr", "raw"), ("rf", "raw"), ("mlp", "raw"),
           ("knn", "norm"), ("svm", "norm"), ("lr", "norm"), ("rf", "norm"), ("mlp", "norm"),
           ("mlp_shape", "norm")]
RANDOM_SEEDS = [0, 1, 2, 3, 4]


def splits(d):
    """-> [(protocol, key, train_index, test_index)]"""
    out = []
    for seed in RANDOM_SEEDS:
        tr, te = train_test_split(np.arange(len(d)), test_size=0.2, stratify=d["label"], random_state=seed)
        out.append(("random", f"seed{seed}", tr, te))
    for fold in c.FOLDS:
        te = np.flatnonzero(d["fold"].to_numpy() == fold)
        tr = np.flatnonzero(d["fold"].to_numpy() != fold)
        out.append(("lso", fold, tr, te))
    return out


def run_one(model, X_tr, y_tr, X_te, y_te):
    r = c.fit_predict(model, X_tr, y_tr, X_te)
    return {"acc": accuracy_score(y_te, r["pred"]), "f1": f1_score(y_te, r["pred"], average="macro"),
            "fit_s": r["fit_s"], "pred": r["pred"]}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e1_protocols") and not args.force:
        c.log("e1: results exist (use --force to recompute)")
        return
    d = c.load_bdsl47()
    y = d["label"].to_numpy()
    X = {"raw": c.matrix(d, "raw"), "norm": c.matrix(d, "norm")}
    sp = splits(d)
    jobs, keys = [], []
    for model, rep in CONFIGS:
        for protocol, key, tr, te in sp:
            jobs.append((run_one, model, X[rep][tr], y[tr], X[rep][te], y[te]))
            keys.append((model, rep, protocol, key, te))
    c.log(f"e1: {len(jobs)} fits on {c.N_JOBS} workers")
    out = c.parallel(jobs)

    results = {}
    for (model, rep, protocol, key, te), r in zip(keys, out):
        cfg = results.setdefault(f"{model}|{rep}", {"model": model, "rep": rep, "random": {}, "lso": {}})
        cfg[protocol][key] = {"acc": r["acc"], "f1": r["f1"], "fit_s": r["fit_s"]}
        if model == "mlp_shape" and protocol == "lso":   # kept for E3 (confusions)
            np.savez_compressed(c.RESULTS / "cache" / f"e1_lso_mlp_shape_{key}.npz",
                                y=y[te], pred=r["pred"], subject=d["subject"].to_numpy()[te])
    c.save_json("e1_protocols", {"configs": results, "random_seeds": RANDOM_SEEDS, "folds": c.FOLDS,
                                 "n_samples": len(d)})
    c.log("e1: done")


if __name__ == "__main__":
    main()
