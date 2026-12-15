"""Signer-independent benchmark splits for BdSL47 and BSL-Static-48, so that other work can report comparable
numbers on new signers.

    python research/benchmark.py            # writes research/benchmark/splits.json (+ prints a summary)

In your own code:
    from benchmark import folds
    for name, train_index, test_index in folds("bdsl47_lso"):   # also "bsl48_lovo", "cross_bdsl47_to_bsl48",
        ...                                                     # "cross_bsl48_to_bdsl47", "bdsl47_blocked"
Indices refer to common.load_bdsl47() / common.load_bsl48() (for the cross protocols: train on the first
dataset, test on the second).
"""
import json

import numpy as np

import common as c

OUT = c.ROOT / "research" / "benchmark" / "splits.json"
PROTOCOLS = ["bdsl47_lso", "bdsl47_blocked", "bsl48_lovo", "cross_bdsl47_to_bsl48", "cross_bsl48_to_bdsl47"]


def folds(protocol):
    """Yield (fold name, train indices, test indices)."""
    if protocol == "bdsl47_lso":
        f = c.load_bdsl47()["fold"].to_numpy()
        for k in c.FOLDS:
            yield k, np.flatnonzero(f != k), np.flatnonzero(f == k)
    elif protocol == "bdsl47_blocked":
        from e7_recordings import block_splits
        for j, tr, te in block_splits(c.load_bdsl47()["order"].to_numpy()):
            yield f"block{j}", tr, te
    elif protocol == "bsl48_lovo":
        v = c.load_bsl48()["fold"].to_numpy()
        for k in sorted(set(v)):
            yield k, np.flatnonzero(v != k), np.flatnonzero(v == k)
    elif protocol == "cross_bdsl47_to_bsl48":
        yield "all", np.arange(len(c.load_bdsl47())), np.arange(len(c.load_bsl48()))
    elif protocol == "cross_bsl48_to_bdsl47":
        yield "all", np.arange(len(c.load_bsl48())), np.arange(len(c.load_bdsl47()))
    else:
        raise ValueError(f"unknown protocol {protocol}; choose from {PROTOCOLS}")


def main():
    d, b = c.load_bdsl47(), c.load_bsl48()
    labels = c.labels()
    bsl_names = {**{37 + k: f"D{k}" for k in range(10)}, **{k: f"L{k + 1}" for k in range(36)}, 36: "L38"}
    folders = d.groupby("subject")[["gender", "age"]].first()
    spec = {
        "classes": [{"id": k, "signs": labels[k], "bdsl47_label": k if k < 37 else k - 37,
                     "bdsl47_part": "alphabet" if k < 37 else "digit", "bsl_static_48_class": bsl_names[k]}
                    for k in range(47)],
        "bdsl47": {
            "files": "Bangla Sign Language Dataset CSV Files (Mendeley Data doi:10.17632/pbb3w3f92y.3)",
            "subject_folders": {s: {"gender": g, "age": int(a)} for s, (g, a) in folders.iterrows()},
            "lso_folds": {k: [f"alpha_s{k}", f"digit_s{k}"] for k in c.FOLDS},
            "lso_note": "fold k tests on alphabet subject folder k and digit subject folder k together and trains on "
                        "the other 18 folders (the two parts list different people under the same number)",
            "blocked_folds": "fold j (0-4) tests on samples 20j..20j+19 of every sign file (fold 4 also 100-101), "
                             "training leaves out the 2 samples on each side of the test block",
        },
        "bsl_static_48": {
            "files": "02_Processed_Features_NPY + 03_Metadata (Mendeley Data doi:10.17632/ms5phkw8sr.2)",
            "use": "original photos only (file names without '_mirror'), samples with a detected hand, the first "
                   "63 numbers (the hand); class L37 (visarga) left out",
            "lovo_folds": {v: f"test on volunteer {v}, train on the other four" for v in sorted(set(b["fold"]))},
            "image_size": list(c.BSL48_SIZE),
        },
        "cross": "train on all of one dataset, test on all of the other (47 shared classes)",
        "sizes": {"bdsl47": int(len(d)), "bsl_static_48": int(len(b))},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    for prot in PROTOCOLS:
        n = sum(1 for _ in folds(prot))
        c.log(f"benchmark: {prot}: {n} fold(s)")
    c.log(f"benchmark: wrote {OUT}")


if __name__ == "__main__":
    main()
