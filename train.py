"""Train the sign classifier.

Examples:
  python train.py                   # all 47 BdSL47 signs + your own recordings (if any)
  python train.py --just-my-signs   # only the signs you recorded (README Level 1 style)
  python train.py --model rf        # Random Forest instead of the small neural network
  python train.py --only-mine       # ignore BdSL47
  python train.py --signs digits    # only ০-৯ (Level 2).  --signs letters = only the 37 letters
  python train.py --test-session s3 # test on this session (default: your last one)
"""
import argparse
import json
import sys
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import hand_utils as hu

MY_CSV = hu.ROOT / "data" / "my_samples.csv"
BDSL_CSV = hu.ROOT / "data" / "bdsl47_features.csv"
MODEL_OUT = hu.ROOT / "models" / "bdsl_model.joblib"
REPORT_OUT = hu.ROOT / "models" / "train_report.json"
FEATURES = [f"f{i}" for i in range(hu.NUM_FEATURES)]
SIGN_SETS = {"all": range(0, 47), "letters": range(0, 37), "digits": range(37, 47)}
# Without your own data, these BdSL47 signers are kept apart as "new people" for the test
BDSL_TEST_SIGNERS = ("s09", "s10")


def make_model(kind):
    """The 63 numbers -> extra hand-shape numbers (hu.shape_features) -> classifier."""
    shape = FunctionTransformer(hu.shape_features)
    if kind == "rf":
        return make_pipeline(shape, RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42))
    return make_pipeline(shape, StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=500,
                                       early_stopping=True, random_state=42))


def to_xy(df, mirror=True):
    """DataFrame -> X, y. mirror=True also adds a left/right flipped copy of each sample."""
    X = df[FEATURES].to_numpy(np.float32)
    y = df["label"].to_numpy(int)
    if mirror:
        X, y = np.vstack([X, hu.mirror_features(X)]), np.concatenate([y, y])
    return X, y


def load_csv(path):
    return pd.read_csv(path, dtype={"session": str}) if path.exists() else pd.DataFrame()


def is_bdsl(sessions):
    """True for BdSL47 rows (their sessions are named bdsl47_...), False for your own."""
    return sessions.astype(str).str.startswith("bdsl47_").to_numpy()


def split(mine, extra, test_session):
    """-> train_df, test_df, a sentence that says what the test measures.

    Your samples: tested on a session the model never saw (default: your last one).
    BdSL47: tested on signers the model never saw (s09, s10). With both, you get both numbers.
    """
    if not mine.empty and not test_session:
        sessions = sorted(mine["session"].unique())
        test_session = sessions[-1] if len(sessions) > 1 else None
    everything = pd.concat([d for d in (mine, extra) if not d.empty], ignore_index=True)
    session = everything["session"].astype(str)
    is_test = np.zeros(len(everything), bool)
    desc = []
    if test_session:
        is_test |= (session == test_session).to_numpy()
        if not is_test.any():
            raise SystemExit(f"No samples with session '{test_session}'.")
        desc.append(f"session '{test_session}' (never seen in training)")
    elif not mine.empty:                       # your rows come first in `everything`
        _, picked = train_test_split(np.arange(len(mine)), test_size=0.2, stratify=mine["label"],
                                     random_state=42)
        is_test[picked] = True
        print("Only 1 session of your own -> random split. Your score will look TOO good.")
        print("Tip: record a 2nd session (--session s2) at another time/light for an honest test.")
        desc.append("random 20% of your only session (too optimistic)")
    if not extra.empty:
        bdsl = is_bdsl(session)
        held = bdsl & session.str.endswith(BDSL_TEST_SIGNERS).to_numpy()
        if held.any() and (bdsl & ~held).any():
            is_test |= held
            desc.append(f"{session[held].nunique()} BdSL47 signers never seen in training")
        elif mine.empty:
            _, picked = train_test_split(np.arange(len(everything)), test_size=0.2,
                                         stratify=everything["label"], random_state=42)
            is_test[picked] = True
            desc.append("random 20% of the BdSL47 samples (too optimistic)")
    return everything[~is_test], everything[is_test], " + ".join(desc)


def look_alikes(y_true, y_pred, letters=SIGN_SETS["letters"], min_typed=20, min_rate=0.1):
    """How often a typed letter was really another letter, measured on the honest test.

    -> {typed: {really: rate}}, only for letters that have a look-alike (rate >= min_rate).
    The word guesser (words.py, web/words.js) uses it: when ত is typed, a word with শ there
    can still win if it is much more common. Digits are left out: they never sit inside a word.
    """
    letters = set(letters)
    out = {}
    for typed in sorted(letters):
        really = Counter(int(t) for t, p in zip(y_true, y_pred) if p == typed)
        n = sum(really.values())
        if n < min_typed:
            continue
        row = {t: round(c / n, 3) for t, c in really.items() if t in letters and c / n >= min_rate}
        row[typed] = round(max(really.get(typed, 0) / n, 0.01), 3)
        if len(row) > 1:
            out[typed] = row
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # print Bangla safely
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "rf"], default="mlp")
    parser.add_argument("--only-mine", action="store_true", help="do not use BdSL47 data")
    parser.add_argument("--just-my-signs", action="store_true",
                        help="only the signs you recorded, not all 47 (README Level 1 style)")
    parser.add_argument("--all-signs", action="store_true", help=argparse.SUPPRESS)  # old name; now the default
    parser.add_argument("--signs", choices=list(SIGN_SETS), default="all")
    parser.add_argument("--test-session", help="session used only for testing (default: your last one)")
    args = parser.parse_args(argv)

    labels = hu.load_labels()
    keep = set(SIGN_SETS[args.signs])
    mine = load_csv(MY_CSV)
    extra = pd.DataFrame() if args.only_mine else load_csv(BDSL_CSV)
    mine = mine[mine["label"].isin(keep)] if not mine.empty else mine
    extra = extra[extra["label"].isin(keep)] if not extra.empty else extra
    if mine.empty and extra.empty:
        raise SystemExit("No data yet. Run collect_data.py (your signs) and/or prepare_bdsl47.py.")

    if not mine.empty and not extra.empty and args.just_my_signs:
        extra = extra[extra["label"].isin(mine["label"].unique())]  # only signs you recorded too
    n_signs = len(set().union(*(d["label"] for d in (mine, extra) if not d.empty)))
    if n_signs < 2:
        raise SystemExit(f"That would make a model that knows only {n_signs} sign, so it would see that sign "
                         "everywhere. Your current model was NOT changed.\n"
                         "Run 'python train.py' (all 47 signs + your recordings), or record more signs.")
    if not extra.empty:
        print(f"Using {len(extra)} BdSL47 samples (other people's hands).")
    if not mine.empty:
        print(f"Using {len(mine)} of your own samples, sessions {sorted(mine['session'].unique())}.")
    else:
        print("No samples of your own yet -> training on BdSL47 only.")

    # 1) Honest test: test on a session / people the model never saw
    train_df, test_df, test_desc = split(mine, extra, args.test_session)
    print(f"Test set: {test_desc}")
    X_train, y_train = to_xy(train_df)
    X_test, y_test = to_xy(test_df, mirror=False)
    start = time.time()
    model = make_model(args.model).fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(f"\nTest accuracy: {acc:.1%}  ({len(y_test)} test samples, "
          f"trained on {len(y_train)} in {time.time() - start:.0f}s)")
    from_bdsl = is_bdsl(test_df["session"])
    by_group = {}
    if from_bdsl.any() and not from_bdsl.all():
        by_group = {"my_hand": float(accuracy_score(y_test[~from_bdsl], pred[~from_bdsl])),
                    "new_people": float(accuracy_score(y_test[from_bdsl], pred[from_bdsl]))}
        print(f"  on YOUR hand: {by_group['my_hand']:.1%} ({(~from_bdsl).sum()} samples)   "
              f"on NEW people (BdSL47): {by_group['new_people']:.1%} ({from_bdsl.sum()} samples)")
    print()
    shown = sorted(set(y_test))
    print(classification_report(y_test, pred, labels=shown, zero_division=0,
                                target_names=[f"{c} {labels.get(c, '?')}" for c in shown]))
    mixups = Counter((int(t), int(p)) for t, p in zip(y_test, pred) if t != p)
    if mixups:
        print("Most common mix-ups (real -> predicted):")
        for (t, p), n in mixups.most_common(5):
            print(f"  {labels.get(t, t)} -> {labels.get(p, p)} : {n} times")

    alikes = look_alikes(y_test, pred)
    if alikes:
        print("\nLook-alike letters (the word guesser will also try these):")
        for typed, row in alikes.items():
            others = ", ".join(f"{labels.get(t, t)} {r:.0%}" for t, r in row.items() if t != typed)
            print(f"  typed {labels.get(typed, typed)} -> really {others}")

    # 2) Final model: learn from ALL data, then save it for app.py
    X_all, y_all = to_xy(pd.concat([d for d in (mine, extra) if not d.empty]))
    final = make_model(args.model).fit(X_all, y_all)
    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_OUT, compress=3)
    print(f"\nSaved final model ({len(y_all)} samples, {len(set(y_all))} signs) -> {MODEL_OUT}")

    per_sign = {int(c): float(np.mean(pred[y_test == c] == c)) for c in shown}
    report = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "model": args.model, "signs": args.signs,
        "test": test_desc, "test_accuracy": round(float(acc), 4), "test_samples": int(len(y_test)),
        **{f"test_accuracy_{k}": round(v, 4) for k, v in by_group.items()},
        "per_sign_accuracy": {f"{c} {labels.get(c, '?')}": round(a, 3) for c, a in per_sign.items()},
        "top_mixups": [f"{labels.get(t, t)} -> {labels.get(p, p)}: {n}"
                       for (t, p), n in mixups.most_common(10)],
        "final_model_samples": int(len(y_all)), "final_model_signs": int(len(set(y_all))),
        "my_samples": int(len(mine)), "bdsl47_samples": int(len(extra)),
        "look_alikes": {str(p): {str(t): r for t, r in row.items()} for p, row in alikes.items()},
    }
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
