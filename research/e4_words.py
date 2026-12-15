"""E4 - From signed letters to words, for signers the model never saw.

For each fold i (10 folds, alphabet signers only, 37 letter classes):
  train      : the app's model (MLP + shape features, mirrored copies) on 8 alphabet subjects
  validation : subject i+1 -> how often each typed letter is really another one ("look-alikes")
  test       : subject i spells words: every letter of a word is one of subject i's real samples
               of that sign, run through the model.
Words are drawn from the 5,000 most frequent dictionary words, either by frequency ("token":
what people type most) or uniformly ("type": any of the 5,000 words).

Decoders (all return the word for the typed letters):
  letters : no dictionary; right only if every letter was recognized (reference)
  exact   : most frequent dictionary word with exactly the typed letters (the app before E4)
  edit    : dictionary word with the smallest edit distance, ties by frequency
            (Levenshtein matching, as in earlier Bangla sign-to-text systems)
  app     : word frequency x look-alike rates, as in the first version of the app: best exact-length
            word, nothing if no word fits (the app then types the letters); top-5 = exact-length words,
            then longer words that start with the same signs
  channel : the same score, completed by edit distance: if no word fits, the closest word by edit
            distance; top-5 = exact-length look-alike words, then the closest words by edit distance
            (= the app's suggestion list since this study, words.WordPredictor.suggest)
  oracle  : like channel, but look-alike rates measured on the test subject itself (upper bound)
  likelihood : variant of channel that uses P(typed | intended) instead of P(intended | typed),
            i.e. the textbook noisy-channel form (Kernighan et al. 1990)

Enrolment (realistic version of the oracle): the test subject's own look-alike rates are measured on their
first k samples per letter (k = 10 or 50), and words are spelled with their later samples (position >= 50),
which were not used for the rates. Compared on the same later samples with edit distance and channel.

The vectorized decoder here is checked against the app's words.WordPredictor before use.

Run:  python research/e4_words.py
"""
import argparse

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

import common as c
import train as app_train
import words as app_words

N_WORDS = 2000
TOP_VOCAB = 5000
ENROL_KS = [10, 50]          # own samples per letter used to measure the user's look-alike rates
ENROL_TEST_FROM = 50         # words are spelled with samples from this position on


class FastDecoder:
    """Vectorized copy of words.WordPredictor ranking (same scores, same tie order)."""

    def __init__(self, entries, look_alikes=None):
        self.entries = entries
        self.counts = np.array([cnt for _, _, cnt in entries], float)
        self.lengths = np.array([len(s) for s, _, _ in entries])
        L = self.lengths.max()
        self.S = np.full((len(entries), L), 47, int)          # 47 = padding (never matches)
        for i, (s, _, _) in enumerate(entries):
            self.S[i, :len(s)] = s
        self.strings = ["".join(chr(65 + x) for x in s) for s, _, _ in entries]
        self.W = np.zeros((48, 48))
        np.fill_diagonal(self.W[:47, :47], 1.0)
        for p, row in (look_alikes or {}).items():
            self.W[int(p)] = 0.0
            for t, r in row.items():
                self.W[int(p), int(t)] = float(r)

    def ranked(self, typed):
        n = len(typed)
        cand = self.lengths >= n
        score = self.counts.copy()
        for i, p in enumerate(typed):
            score = score * self.W[p, self.S[:, i]]
        ok = cand & (score > 0)
        idx = np.flatnonzero(ok)
        exact = idx[self.lengths[idx] == n]
        longer = idx[self.lengths[idx] > n]
        exact = exact[np.lexsort((exact, -score[exact]))]
        longer = longer[np.lexsort((longer, -score[longer]))]
        return exact, longer

    def best(self, typed):
        exact, _ = self.ranked(typed)
        return int(exact[0]) if len(exact) else None

    def top5(self, typed):
        exact, longer = self.ranked(typed)
        return [int(i) for i in np.concatenate([exact[:5], longer[:max(0, 5 - len(exact))]])]

    def exact_ranked(self, typed):
        return [int(i) for i in self.ranked(typed)[0]]

    def edit_top(self, typed_batch, k=10):
        """For many typed sequences: indices of the k closest words (edit distance, then frequency)."""
        q = ["".join(chr(65 + x) for x in t) for t in typed_batch]
        out = []
        for start in range(0, len(q), 200):
            dist = cdist(q[start:start + 200], self.strings, scorer=Levenshtein.distance, workers=4)
            for row in dist:
                out.append([int(i) for i in np.argsort(row, kind="stable")[:k]])
        return out


def check_against_app(entries, look_alikes, rng):
    """The fast decoders must give the same words as the app's words.py: the best exact word, and the
    suggestion list (= look-alike words completed by edit distance)."""
    app = app_words.WordPredictor(look_alikes=look_alikes)
    fast = FastDecoder(entries, look_alikes)
    for _ in range(300):
        s, _, _ = entries[rng.integers(len(entries))]
        typed = tuple(int(x) for x in s)
        if rng.random() < 0.7:                    # change some letters to look-alikes / random ones
            typed = tuple(int(rng.integers(37)) if rng.random() < 0.3 else x for x in typed)
        if rng.random() < 0.2 and len(typed) > 1:  # or drop the last sign (word not finished)
            typed = typed[:-1]
        b = fast.best(typed)
        assert (entries[b][1] if b is not None else None) == app.best_exact(typed), typed
        _, five = completed(fast, typed, fast.edit_top([typed])[0])
        assert [entries[i][1] for i in five] == app.suggest(typed), typed


def likelihood_alikes(y_true, y_pred, letters=c.LETTERS, min_count=10, min_rate=0.1):
    """Same format as train.look_alikes, but each weight is P(typed p | intended t)."""
    from collections import Counter
    n_t = Counter(int(t) for t in y_true)
    pair = Counter((int(t), int(p)) for t, p in zip(y_true, y_pred))
    out = {}
    for p in letters:
        row = {t: round(pair[(t, p)] / n_t[t], 3) for t in letters
               if t != p and n_t[t] >= min_count and pair[(t, p)] / n_t[t] >= min_rate}
        if row:
            row[p] = round(max(pair[(p, p)] / n_t[p] if n_t[p] else 0.0, 0.01), 3)
            out[p] = row
    return out


def fold_predictions(train_idx, val_idx, test_idx, X, y):
    r = c.fit_predict("mlp_shape", X[train_idx], y[train_idx], np.vstack([X[val_idx], X[test_idx]]), mirror=True)
    nv = len(val_idx)
    return r["pred"][:nv], r["pred"][nv:]


def completed(dec, typed, edits):
    """Look-alike score completed by edit distance -> (best index, top-5 indices)."""
    exact = dec.exact_ranked(typed)
    best = exact[0] if exact else edits[0]               # no word fits -> closest by edit distance
    return best, (exact[:5] + [i for i in edits if i not in exact[:5]])[:5]


def draw_words(rng, top, counts, setting, pool):
    probs = counts / counts.sum() if setting == "token" else None
    targets = [top[i] for i in rng.choice(len(top), N_WORDS, p=probs)]
    typed = [tuple(int(rng.choice(pool[s])) for s in t[0]) for t in targets]
    return targets, typed


def decode_fold(entries, y_val, p_val, y_test, p_test, o_test, seed):
    rng = np.random.default_rng(seed)
    alikes_val = app_train.look_alikes(y_val, p_val, min_typed=10)
    alikes_test = app_train.look_alikes(y_test, p_test, min_typed=10)
    dec = {"exact": FastDecoder(entries), "channel": FastDecoder(entries, alikes_val),
           "oracle": FastDecoder(entries, alikes_test),
           "likelihood": FastDecoder(entries, likelihood_alikes(y_val, p_val))}
    pool = {lab: p_test[y_test == lab] for lab in c.LETTERS}
    top = entries[:TOP_VOCAB]
    counts = np.array([cnt for _, _, cnt in top], float)
    res = {}
    for setting in ("token", "type"):
        targets, typed = draw_words(rng, top, counts, setting, pool)
        edits = dec["exact"].edit_top(typed)
        hit = {k: [0, 0] for k in ("letters", "exact", "edit", "app", "channel", "oracle", "likelihood")}
        for (signs, word, _), t, e in zip(targets, typed, edits):
            hit["letters"][0] += t == tuple(signs)
            hit["letters"][1] += t == tuple(signs)
            hit["edit"][0] += entries[e[0]][1] == word
            hit["edit"][1] += word in [entries[i][1] for i in e[:5]]
            b = dec["exact"].best(t)
            hit["exact"][0] += b is not None and entries[b][1] == word
            hit["exact"][1] += word in [entries[i][1] for i in dec["exact"].top5(t)]
            b = dec["channel"].best(t)                      # the app: no word fits -> letters (wrong)
            hit["app"][0] += b is not None and entries[b][1] == word
            hit["app"][1] += word in [entries[i][1] for i in dec["channel"].top5(t)]
            for k in ("channel", "oracle", "likelihood"):
                b, five = completed(dec[k], t, e)
                hit[k][0] += entries[b][1] == word
                hit[k][1] += word in [entries[i][1] for i in five]
        res[setting] = {k: {"top1": v[0] / N_WORDS, "top5": v[1] / N_WORDS} for k, v in hit.items()}
    res["letter_acc"] = float(np.mean(p_test == y_test))

    # enrolment: the user's own look-alike rates from their first k samples; words from their later samples
    later = o_test >= ENROL_TEST_FROM
    pool_l = {lab: p_test[(y_test == lab) & later] for lab in c.LETTERS}
    dec_l = {"channel": dec["channel"]}
    for k in ENROL_KS:
        early = o_test < k
        dec_l[f"enrol{k}"] = FastDecoder(entries, app_train.look_alikes(y_test[early], p_test[early], min_typed=10))
    rng_l = np.random.default_rng(seed + 1000)
    res["later"] = {"letter_acc": float(np.mean(p_test[later] == y_test[later]))}
    for setting in ("token", "type"):
        targets, typed = draw_words(rng_l, top, counts, setting, pool_l)
        edits = dec["exact"].edit_top(typed)
        hit = {k: [0, 0] for k in ["letters", "edit", *dec_l]}
        for (signs, word, _), t, e in zip(targets, typed, edits):
            hit["letters"][0] += t == tuple(signs)
            hit["letters"][1] += t == tuple(signs)
            hit["edit"][0] += entries[e[0]][1] == word
            hit["edit"][1] += word in [entries[i][1] for i in e[:5]]
            for k, D in dec_l.items():
                b, five = completed(D, t, e)
                hit[k][0] += entries[b][1] == word
                hit[k][1] += word in [entries[i][1] for i in five]
        res["later"][setting] = {k: {"top1": v[0] / N_WORDS, "top5": v[1] / N_WORDS} for k, v in hit.items()}
    res["look_alikes_val"] = {str(k): {str(t): r for t, r in v.items()} for k, v in alikes_val.items()}
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if c.load_json("e4_words") and not args.force:
        c.log("e4: results exist (use --force to recompute)")
        return
    entries = app_words.WordPredictor().entries
    check_against_app(entries, {"24": {"24": 0.5, "33": 0.4}, "7": {"7": 0.56, "9": 0.32}, "9": {"9": 0.52, "7": 0.26}},
                      np.random.default_rng(0))
    c.log("e4: fast decoder matches words.py")

    d = c.load_bdsl47()
    a = d[d["part"] == "alpha"].reset_index(drop=True)
    X, y, fold, order = c.matrix(a, "norm"), a["label"].to_numpy(), a["fold"].to_numpy(), a["order"].to_numpy()
    jobs, splits = [], []
    for i, f in enumerate(c.FOLDS):
        v = c.FOLDS[(i + 1) % len(c.FOLDS)]
        te, va = np.flatnonzero(fold == f), np.flatnonzero(fold == v)
        tr = np.flatnonzero((fold != f) & (fold != v))
        jobs.append((fold_predictions, tr, va, te, X, y))
        splits.append((f, v, te, va))
    c.log(f"e4: {len(jobs)} fits")
    preds = c.parallel(jobs)
    out = {}
    for i, ((f, v, te, va), (p_val, p_test)) in enumerate(zip(splits, preds)):
        out[f] = decode_fold(entries, y[va], p_val, y[te], p_test, order[te], seed=c.SEED + i)
        out[f]["validation_subject"] = v
        c.log(f"e4: fold {f} letters {out[f]['letter_acc']:.3f} token exact {out[f]['token']['exact']['top1']:.3f}"
              f" channel {out[f]['token']['channel']['top1']:.3f}"
              f" | later: channel {out[f]['later']['token']['channel']['top1']:.3f}"
              f" enrol50 {out[f]['later']['token']['enrol50']['top1']:.3f}")
    c.save_json("e4_words", {"folds": out, "n_words": N_WORDS, "vocab": TOP_VOCAB, "enrol_ks": ENROL_KS,
                             "enrol_test_from": ENROL_TEST_FROM})
    c.log("e4: done")


if __name__ == "__main__":
    main()
