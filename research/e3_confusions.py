"""E3 - Which signs are confused, and is that the people or the hand points?

1. Confusion matrix of the app's model (MLP + shape features) on unseen signers, from the E1
   leave-subjects-out predictions (run e1_protocols.py first).
2. Same person vs. new person, for the most confused letter pairs:
   - new person : binary classifier for the pair, trained on 9 alphabet subjects, tested on the 10th
   - same person: binary classifier trained on the first 50 samples of ONE subject, tested on that
     subject's later samples (own data, same recording; E7 shows that later samples of a recording are
     not near-copies of the earlier ones, so this is not a random split)
   If even the same-person score is low, the signs are hard to separate from the 21 hand points alone.
3. Same person, all 37 letters: per-subject model on its first 50 samples per sign, tested on the rest.

Run:  python research/e3_confusions.py
"""
import argparse

import numpy as np

import common as c

TOP_PAIRS = 6


def load_e1_predictions():
    ys, ps, subj = [], [], []
    for f in c.FOLDS:
        z = np.load(c.RESULTS / "cache" / f"e1_lso_mlp_shape_{f}.npz", allow_pickle=True)
        ys.append(z["y"]), ps.append(z["pred"]), subj.append(z["subject"])
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(subj)


def confusion(y, pred, n=47):
    m = np.zeros((n, n), int)
    np.add.at(m, (y, pred), 1)
    return m


def letter_pairs(m, k):
    """Most confused letter-letter pairs (both directions added), as rates of the pair's samples."""
    scores = []
    for a in c.LETTERS:
        for b in c.LETTERS:
            if a < b:
                both = m[a, b] + m[b, a]
                scores.append((both / (m[a].sum() + m[b].sum()), a, b))
    return [(a, b, s) for s, a, b in sorted(scores, reverse=True)[:k]]


def binary_acc(X_tr, y_tr, X_te, y_te):
    r = c.fit_predict("mlp_shape", X_tr, y_tr, X_te)
    return float(np.mean(r["pred"] == y_te))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e3_confusions") and not args.force:
        c.log("e3: results exist (use --force to recompute)")
        return
    y, pred, _ = load_e1_predictions()
    m = confusion(y, pred)
    pairs = letter_pairs(m, TOP_PAIRS)

    d = c.load_bdsl47()
    alpha = d[d["part"] == "alpha"]
    X, yy = c.matrix(alpha, "norm"), alpha["label"].to_numpy()
    subj, order = alpha["subject"].to_numpy(), alpha["order"].to_numpy()

    jobs, keys = [], []
    for a, b, _ in pairs:
        in_pair = np.isin(yy, [a, b])
        for s in sorted(set(subj)):
            te = in_pair & (subj == s)
            tr = in_pair & (subj != s)
            jobs.append((binary_acc, X[tr], yy[tr], X[te], yy[te])); keys.append(("new", a, b, s))
            first = te & (order < 50)
            rest = te & (order >= 50)
            jobs.append((binary_acc, X[first], yy[first], X[rest], yy[rest])); keys.append(("same", a, b, s))
    for s in sorted(set(subj)):                              # same person, all 37 letters
        first, rest = (subj == s) & (order < 50), (subj == s) & (order >= 50)
        jobs.append((binary_acc, X[first], yy[first], X[rest], yy[rest])); keys.append(("same37", -1, -1, s))
    c.log(f"e3: {len(jobs)} fits")
    out = c.parallel(jobs)

    pair_res = {f"{a}-{b}": {"a": a, "b": b, "lso_confusion_rate": rate, "new": {}, "same": {}}
                for a, b, rate in pairs}
    same37 = {}
    for (kind, a, b, s), acc in zip(keys, out):
        if kind == "same37":
            same37[s] = acc
        else:
            pair_res[f"{a}-{b}"][kind][s] = acc
    per_sign = {int(k): float(m[k, k] / m[k].sum()) for k in range(47)}
    c.save_json("e3_confusions", {"confusion": m, "pairs": pair_res, "same_person_37": same37,
                                  "per_sign_recall": per_sign, "n_test": int(len(y))})
    c.log("e3: done")


if __name__ == "__main__":
    main()
