"""Model changes aimed at new signers (tested in E9).

frame : the application's features + the 21 points expressed in a coordinate frame fixed to the hand
        (origin wrist, y = wrist -> middle-finger base, z = palm normal), divided by the palm length.
        The same hand shape then gives the same numbers however the hand is turned.
aug   : extra training copies that imitate other people's hands: every finger made 10% shorter or longer
        (independently), and the whole hand turned by up to 15 degrees around each axis.

Both start from the 63 wrist-normalized numbers of hand_utils.to_features, like the application.
"""
import time

import numpy as np

import common as c

hu = c.hu
FINGER_CHAINS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
FINGER_SCALE = 0.10            # finger length x U(0.9, 1.1)
MAX_TURN = np.radians(15)      # rotation around x, y and z, each U(-15, 15) degrees
AUG_COPIES = 1                 # augmented copies per training sample
VARIANTS = ["base", "frame", "aug", "frame_aug"]


def hand_frame(X):
    """(n, 63) wrist-normalized points -> (n, 63) points in the hand's own coordinate frame."""
    P = np.asarray(X, np.float64).reshape(-1, 21, 3)
    ey = P[:, 9] / (np.linalg.norm(P[:, 9], axis=1, keepdims=True) + 1e-6)
    n = np.cross(P[:, 5], P[:, 17])
    ez = n - np.sum(n * ey, axis=1, keepdims=True) * ey
    ez /= np.linalg.norm(ez, axis=1, keepdims=True) + 1e-6
    ex = np.cross(ey, ez)
    R = np.stack([ex, ey, ez], axis=2)                         # columns = new axes
    Q = np.einsum("nij,njk->nik", P, R)
    Q /= np.linalg.norm(P[:, 9], axis=1)[:, None, None] + 1e-6
    return Q.reshape(len(P), 63)


def frame_features(X):
    return np.hstack([hu.shape_features(X), hand_frame(X)])


def _rotation(rng, n):
    a, b, g = (rng.uniform(-MAX_TURN, MAX_TURN, n) for _ in range(3))
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    one, zero = np.ones(n), np.zeros(n)
    Rx = np.stack([one, zero, zero, zero, ca, -sa, zero, sa, ca], 1).reshape(n, 3, 3)
    Ry = np.stack([cb, zero, sb, zero, one, zero, -sb, zero, cb], 1).reshape(n, 3, 3)
    Rz = np.stack([cg, -sg, zero, sg, cg, zero, zero, zero, one], 1).reshape(n, 3, 3)
    return Rz @ Ry @ Rx


def augment(X, rng):
    """(n, 63) -> (n, 63): other finger lengths and a slightly turned hand, normalized like to_features."""
    P = np.asarray(X, np.float64).reshape(-1, 21, 3).copy()
    for chain in FINGER_CHAINS:
        s = rng.uniform(1 - FINGER_SCALE, 1 + FINGER_SCALE, len(P))[:, None, None]
        base = P[:, chain[0]][:, None, :]
        P[:, chain[1:]] = base + s * (P[:, chain[1:]] - base)
    P = np.einsum("nij,nkj->nki", _rotation(rng, len(P)), P)    # rotate around the wrist (origin)
    scale = np.maximum(np.abs(P[:, :, :2]).reshape(len(P), -1).max(1), 1e-6)
    return (P / scale[:, None, None]).reshape(len(P), 63).astype(np.float32)


def make(variant, seed=c.SEED, alpha=1e-3):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    feats = frame_features if variant in ("frame", "frame_aug") else hu.shape_features
    return make_pipeline(FunctionTransformer(feats), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(256, 128), alpha=alpha, max_iter=500,
                                       early_stopping=True, random_state=seed))


def fit_predict(variant, X_train, y_train, X_test, seed=c.SEED, alpha=1e-3):
    """Train one variant (always with mirrored copies, like the application) -> predictions + probabilities."""
    from threadpoolctl import threadpool_limits
    X_train, y_train = np.asarray(X_train, np.float32), np.asarray(y_train)
    if variant in ("aug", "frame_aug"):
        rng = np.random.default_rng(seed)
        X_train = np.vstack([X_train] + [augment(X_train, rng) for _ in range(AUG_COPIES)])
        y_train = np.concatenate([y_train] * (AUG_COPIES + 1))
    X_train = np.vstack([X_train, hu.mirror_features(X_train)])
    y_train = np.concatenate([y_train, y_train])
    with threadpool_limits(2):
        t0 = time.time()
        model = make(variant, seed, alpha).fit(X_train, y_train)
        fit_s = time.time() - t0
        proba = model.predict_proba(X_test)
    classes = model.classes_
    return {"pred": classes[proba.argmax(1)], "proba": proba, "classes": classes, "fit_s": fit_s}
