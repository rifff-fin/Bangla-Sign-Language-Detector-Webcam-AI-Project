"""E11 - Can the application learn a new user's signs from the words the user picks?

While a user spells, the application shows five word suggestions. When the user picks the intended word,
the signs of that word are known, so every sample of the word becomes a labelled sample of this user, without
a separate recording session. Does retraining with these samples help on the user's later signs?

Same folds as E4 (alphabet subjects only, 37 letter classes): the application's model (MLP + shape features,
mirrored copies) is trained on 8 subjects, subject i+1 gives the look-alike rates, and subject i is the user.
  use phase : the user spells W words (drawn by corpus frequency) with samples at positions < 48; each word is
              decoded with the look-alike score completed by edit distance (E4).
  picked    : if the intended word is among the five suggestions, the user picks it -> its samples are
              labelled with the word's signs (correct by construction); otherwise the word gives no labels.
  automatic : no user action: the samples are labelled with the signs of the top-1 word, right or wrong
              (only when that word has as many signs as were typed).
  enrolment : for comparison, the first 5 samples of every letter, labelled (as in E5).
The model is retrained with the user's labelled samples counted 10 times (E5's better weighting) and tested on
the user's samples at positions >= 50 (never used for training; positions 48-49 are left out, so that no
training sample directly precedes a test sample, cf. E7): letter accuracy, and 2,000 new words spelled with these
samples (same words and samples for every setting).

Run:  python research/e11_picked_words.py     (about 20-30 min)
"""
import argparse

import numpy as np

import common as c
import train as app_train
import words as app_words
from e4_words import TOP_VOCAB, FastDecoder, completed

WS = [25, 50, 100, 200]       # words spelled before retraining
USE_BEFORE = 50               # tests: positions >= 50
GAP = 2                       # use phase: positions < USE_BEFORE - GAP (no near-copy of a test sample)
N_TEST_WORDS = 2000
WEIGHT = 10
ENROL_K = 5


def predict(X_tr, y_tr, w_tr, X_te):
    return c.fit_predict("mlp_shape", X_tr, y_tr, X_te, mirror=True, weights=w_tr)["pred"]


def draw(rng, top, probs, pool, n):
    """n words drawn by frequency; for every sign of a word, one random sample index of that sign."""
    targets = [top[i] for i in rng.choice(len(top), n, p=probs)]
    return targets, [[int(rng.choice(pool[s])) for s in t[0]] for t in targets]


def word_scores(entries, decoders, targets, typed):
    exact = decoders["exact"]
    edits = exact.edit_top(typed)
    hit = {"edit": [0, 0], "channel": [0, 0]}
    for (_, word, _), t, e in zip(targets, typed, edits):
        hit["edit"][0] += entries[e[0]][1] == word
        hit["edit"][1] += word in [entries[i][1] for i in e[:5]]
        b, five = completed(decoders["channel"], t, e)
        hit["channel"][0] += entries[b][1] == word
        hit["channel"][1] += word in [entries[i][1] for i in five]
    return {k: {"top1": v[0] / len(targets), "top5": v[1] / len(targets)} for k, v in hit.items()}


def harvest(entries, dec, targets, idx, base_pred):
    """Per word of the use phase: labelled (index, sign) pairs if picked / automatic."""
    typed = [tuple(int(base_pred[j]) for j in ix) for ix in idx]
    edits = dec["exact"].edit_top(typed)
    picked, auto, n_picked = [], [], []
    for (signs, word, _), ix, t, e in zip(targets, idx, typed, edits):
        b, five = completed(dec["channel"], t, e)
        ok = word in [entries[i][1] for i in five]
        n_picked.append(ok)
        picked.append(list(zip(ix, signs)) if ok else [])
        guess = entries[b][0]
        auto.append(list(zip(ix, guess)) if len(guess) == len(ix) else [])
    return picked, auto, n_picked


def own_samples(pairs_per_word, w):
    pairs = sorted({(int(j), int(s)) for word in pairs_per_word[:w] for j, s in word})
    return np.array([j for j, _ in pairs], int), np.array([s for _, s in pairs], int)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e11_picked_words") and not args.force:
        c.log("e11: results exist (use --force to recompute)")
        return
    entries = app_words.WordPredictor().entries
    top = entries[:TOP_VOCAB]
    counts = np.array([cnt for _, _, cnt in top], float)
    probs = counts / counts.sum()
    d = c.load_bdsl47()
    a = d[d["part"] == "alpha"].reset_index(drop=True)
    X, y, fold, order = c.matrix(a, "norm"), a["label"].to_numpy(), a["fold"].to_numpy(), a["order"].to_numpy()

    splits, jobs = [], []
    for i, f in enumerate(c.FOLDS):
        v = c.FOLDS[(i + 1) % len(c.FOLDS)]
        te, va = np.flatnonzero(fold == f), np.flatnonzero(fold == v)
        tr = np.flatnonzero((fold != f) & (fold != v))
        splits.append((f, v, tr, va, te))
        jobs.append((predict, X[tr], y[tr], None, np.vstack([X[va], X[te]])))
    c.log(f"e11: {len(jobs)} base fits")
    base = c.parallel(jobs)

    jobs, keys, state = [], [], {}
    for i, ((f, v, tr, va, te), pr) in enumerate(zip(splits, base)):
        p_val, p_test = pr[:len(va)], pr[len(va):]
        pred_of = np.full(len(y), -1)
        pred_of[te] = p_test
        dec = {"exact": FastDecoder(entries),
               "channel": FastDecoder(entries, app_train.look_alikes(y[va], p_val, min_typed=10))}
        early = {s: te[(y[te] == s) & (order[te] < USE_BEFORE - GAP)] for s in c.LETTERS}
        later = {s: te[(y[te] == s) & (order[te] >= USE_BEFORE)] for s in c.LETTERS}
        targets, idx = draw(np.random.default_rng(c.SEED + 100 + i), top, probs, early, max(WS))
        picked, auto, n_picked = harvest(entries, dec, targets, idx, pred_of)
        test_idx = te[order[te] >= USE_BEFORE]
        state[f] = {"dec": dec, "later": later, "test_idx": test_idx, "pred_of": pred_of, "harvest": {}}
        sets = {f"picked|{w}": own_samples(picked, w) for w in WS}
        sets.update({f"auto|{w}": own_samples(auto, w) for w in WS})
        first = te[order[te] < ENROL_K]
        sets[f"enrol|{ENROL_K}"] = (first, y[first])
        for name, (j, s) in sets.items():
            n_words = int(name.split("|")[1]) if not name.startswith("enrol") else 0
            state[f]["harvest"][name] = {
                "n_samples": len(j), "n_signs": len(set(s.tolist())),
                "label_acc": float(np.mean(s == y[j])) if len(j) else None,
                "picked_share": float(np.mean(n_picked[:n_words])) if n_words else None}
            Xa, ya = np.vstack([X[tr], X[j]]), np.concatenate([y[tr], s])
            wa = np.concatenate([np.ones(len(tr), int), np.full(len(j), WEIGHT)])
            jobs.append((predict, Xa, ya, wa, X[test_idx]))
            keys.append((f, name))
    c.log(f"e11: {len(jobs)} retraining fits")
    out = c.parallel(jobs)

    preds = {f: {"base": s["pred_of"][s["test_idx"]]} for f, s in state.items()}
    for (f, name), pr in zip(keys, out):
        preds[f][name] = pr
    res = {}
    for i, (f, s) in enumerate(state.items()):
        targets, idx = draw(np.random.default_rng(c.SEED + 200 + i), top, probs, s["later"], N_TEST_WORDS)
        pos = {int(j): k for k, j in enumerate(s["test_idx"])}
        res[f] = {"harvest": s["harvest"]}
        for name, pr in preds[f].items():
            typed = [tuple(int(pr[pos[j]]) for j in ix) for ix in idx]
            res[f][name] = {"letter_acc": float(np.mean(pr == y[s["test_idx"]])),
                            "words": word_scores(entries, s["dec"], targets, typed)}
        c.log(f"e11: fold {f} letters base {res[f]['base']['letter_acc']:.3f} "
              f"picked|{max(WS)} {res[f][f'picked|{max(WS)}']['letter_acc']:.3f} "
              f"enrol {res[f][f'enrol|{ENROL_K}']['letter_acc']:.3f}")
    c.save_json("e11_picked_words", {"folds": res, "ws": WS, "weight": WEIGHT, "enrol_k": ENROL_K,
                                     "use_before": USE_BEFORE, "gap": GAP, "n_test_words": N_TEST_WORDS})
    c.log("e11: done")


if __name__ == "__main__":
    main()
