"""Shared helpers for the research experiments (see research/README.md).

Data: the original BdSL47 keypoint CSV files (data/bdsl47/...), read directly so the results do
not depend on the app's own converted copy. Every experiment writes:
  research/results/<name>.json          raw numbers (per fold)
  research/paper/generated/<name>.tex   LaTeX macros + tables used by the paper
so the paper only contains numbers that these scripts measured.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hand_utils as hu          # noqa: E402  (app code: features, shape features)

BDSL_DIR = ROOT / "data" / "bdsl47" / "Bangla Sign Language Dataset CSV Files"
RESULTS = ROOT / "research" / "results"
PAPER = ROOT / "research" / "paper"
GENERATED = PAPER / "generated"
FIGURES = PAPER / "figures"
for _d in (RESULTS, GENERATED, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
FOLDS = [f"{i:02d}" for i in range(1, 11)]          # fold i = alphabet subject i + digit subject i
LETTERS = list(range(0, 37))
DIGITS = list(range(37, 47))
COORDS = [f"{a}{i:02d}" for i in range(21) for a in "xyz"]
WIDTH, HEIGHT = 640, 480                             # BdSL47 image size (Data in Brief article)
N_JOBS = int(os.environ.get("RESEARCH_JOBS", "6"))   # parallel folds (each limited to 2 BLAS threads)


# ----------------------------------------------------------------------------- data
def _subject_info(folder_name):
    m = re.match(r"Subject\s*(\d+)\s*-\s*(Male|Female),\s*(\d+)", folder_name, re.I)
    return (f"{int(m.group(1)):02d}", m.group(2).capitalize(), int(m.group(3))) if m else (None, None, None)


def load_bdsl47(cache=True):
    """All 47,000 samples -> DataFrame with
    label, part ('alpha'|'digit'), subject (e.g. 'alpha_s01'), fold ('01'..'10'), gender, age,
    order (position of the sample inside its sign file), raw (63 CSV numbers), norm (63 app features).
    """
    cache_file = RESULTS / "cache" / "bdsl47.pkl"
    if cache and cache_file.exists():
        return pd.read_pickle(cache_file)
    rows = []
    for part, sub in (("alpha", "Sign Alphabet Dataset CSV Files"), ("digit", "Sign Digit Dataset CSV Files")):
        for folder in sorted((BDSL_DIR / sub).iterdir()):
            fold, gender, age = _subject_info(folder.name)
            if fold is None:
                continue
            for csv in sorted(folder.glob("*.csv")):
                df = pd.read_csv(csv)
                df.columns = [c.strip().lower() for c in df.columns]
                df = df.dropna(subset=COORDS + ["label"])
                labels = df["label"].astype(int).to_numpy()
                if part == "digit" and labels.max() <= 9:
                    labels = labels + 37                    # digits are 37..46 in the merged set
                raw = df[COORDS].to_numpy(np.float32)
                for k, (lab, r) in enumerate(zip(labels, raw)):
                    rows.append((int(lab), part, f"{part}_s{fold}", fold, gender, age, k, r))
    d = pd.DataFrame(rows, columns=["label", "part", "subject", "fold", "gender", "age", "order", "raw"])
    d["norm"] = [hu.to_features(r.reshape(21, 3), WIDTH, HEIGHT) for r in d["raw"]]
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    d.to_pickle(cache_file)
    return d


BSL48_DIR = ROOT / "data" / "bsl48"                   # python research/get_bsl48.py
BSL48_SIZE = (1920, 1080)                            # image size of all BSL-Static-48 photos


def bsl48_label(cls):
    """BSL-Static-48 class name -> BdSL47 sign id (None for L37 = visarga, which BdSL47 does not have).
    L1..L36 are the same letter groups as BdSL47 signs 0..35, L38 (chandrabindu) is sign 36, D0..D9 = 37..46."""
    kind, n = cls[0], int(cls[1:])
    if kind == "D":
        return 37 + n
    return n - 1 if n <= 36 else (36 if n == 38 else None)


def load_bsl48(cache=True):
    """BSL-Static-48 (5 volunteers), original photos only (no mirrored copies), mapped to the 47 BdSL47 signs.
    Same columns as load_bdsl47(); subject = 'bsl48_V01'..'bsl48_V05', order = rank inside volunteer+sign."""
    cache_file = RESULTS / "cache" / "bsl48.pkl"
    if cache and cache_file.exists():
        return pd.read_pickle(cache_file)
    parts = []
    for split in ("train", "val", "test"):
        X = np.load(BSL48_DIR / "02_Processed_Features_NPY" / f"X_{split}.npy", allow_pickle=False)
        m = pd.read_csv(BSL48_DIR / "03_Metadata" / f"{split}_metadata.csv")
        assert len(m) == len(X), split
        m["raw"] = list(X[:, :63].astype(np.float32))        # the hand is always in the first 63 numbers
        m["found"] = np.abs(X[:, :63]).sum(1) > 0
        parts.append(m)
    m = pd.concat(parts, ignore_index=True)
    m = m[~m["filename"].str.contains("_mirror") & m["found"]].copy()
    m["label"] = [bsl48_label(k) for k in m["class"]]
    m = m[m["label"].notna()].copy()
    m["label"] = m["label"].astype(int)
    m["idx"] = m["filename"].str.extract(r"_(\d+)\.jpg$")[0].astype(int)
    m = m.sort_values(["volunteer", "label", "idx"]).reset_index(drop=True)
    m["order"] = m.groupby(["volunteer", "label"]).cumcount()
    d = pd.DataFrame({"label": m["label"], "part": np.where(m["label"] >= 37, "digit", "alpha"),
                      "subject": "bsl48_" + m["volunteer"], "fold": m["volunteer"], "gender": None, "age": None,
                      "order": m["order"], "raw": m["raw"]})
    d["norm"] = [hu.to_features(r.reshape(21, 3), *BSL48_SIZE) for r in d["raw"]]
    d.to_pickle(cache_file)
    return d


def matrix(df, column):
    return np.stack(df[column].to_numpy()).astype(np.float32)


# ----------------------------------------------------------------------------- models
def make_model(name):
    """Classifiers compared in the paper. 'mlp_shape' is exactly the app's model (train.py)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.svm import SVC

    mlp = dict(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=500, early_stopping=True, random_state=SEED)
    return {
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "svm": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED)),
        "lr": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "rf": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=1, random_state=SEED),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(**mlp)),
        "mlp_shape": lambda: make_pipeline(FunctionTransformer(hu.shape_features), StandardScaler(),
                                           MLPClassifier(**mlp)),
    }[name]()


MODEL_NAMES = {"knn": "k-NN", "svm": "SVM (RBF)", "lr": "Logistic reg.", "rf": "Random forest",
               "mlp": "MLP", "mlp_shape": "MLP + shape features"}


def fit_predict(model_name, X_train, y_train, X_test, mirror=False, weights=None):
    """Train one model and predict. mirror=True adds left/right flipped copies of the training
    samples (as the app does). weights: optional integer repeat count per training sample."""
    from threadpoolctl import threadpool_limits
    if weights is not None:
        X_train, y_train = np.repeat(X_train, weights, axis=0), np.repeat(y_train, weights)
    if mirror:
        X_train = np.vstack([X_train, hu.mirror_features(X_train)])
        y_train = np.concatenate([y_train, y_train])
    with threadpool_limits(2):
        t0 = time.time()
        model = make_model(model_name).fit(X_train, y_train)
        fit_s = time.time() - t0
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") and model_name != "svm" else None
    return {"pred": pred, "proba": proba, "classes": getattr(model, "classes_", None), "fit_s": fit_s}


def parallel(jobs):
    """Run [(function, args...)] in parallel processes, keep the order."""
    from joblib import Parallel, delayed
    return Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(delayed(f)(*a) for f, *a in jobs)


# ----------------------------------------------------------------------------- statistics
def mean_std(values):
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test on paired per-fold values (p-value)."""
    from scipy.stats import wilcoxon as w
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return 1.0
    return float(w(a, b).pvalue)


# ----------------------------------------------------------------------------- output
def save_json(name, data):
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    return path


def load_json(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def write_tex(name, macros=None, blocks=()):
    """research/paper/generated/<name>.tex: \\newcommand macros (loaded in the preamble);
    <name>_table.tex: the LaTeX tables (placed in the text with \\input)."""
    head = "% Generated by research/report.py -- do not edit by hand.\n"
    lines = [head]
    for key, value in (macros or {}).items():
        assert re.fullmatch(r"[A-Za-z]+", key), key
        lines.append(f"\\newcommand{{\\{key}}}{{{value}}}\n")
    (GENERATED / f"{name}.tex").write_text("".join(lines), encoding="utf-8")
    if blocks:
        (GENERATED / f"{name}_table.tex").write_text(head + "".join(blocks), encoding="utf-8")


FAR_SIGN = 5   # E8: a sign "looks different in the two datasets" when at least this many other signs lie
               # closer to its mean hand shape, in both directions (closer_bdsl47 and closer_bsl48)


def far_signs(closer_a, closer_b):
    return [k for k in range(len(closer_a)) if min(closer_a[k], closer_b[k]) >= FAR_SIGN]


def forms_shown(e8):
    """E8 figure: the two signs that transfer best in both directions (for reference), then the far signs."""
    f = e8["forms"]
    there = {int(k): v for k, v in e8["cross"]["bdsl47->bsl48"]["per_sign"].items()}
    back = {int(k): v for k, v in e8["cross"]["bsl48->bdsl47"]["per_sign"].items()}
    ref = sorted(range(47), key=lambda k: (-min(there[k], back[k]), k))[:2]
    return ref, far_signs(f["closer_bdsl47"], f["closer_bsl48"])


def labels():
    return {int(k): v for k, v in hu.load_labels().items()}


def bn(text):
    """Bangla text for LaTeX (the paper defines \\bn with a Bangla font)."""
    return f"\\bn{{{text}}}"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
