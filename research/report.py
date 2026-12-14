"""Turn research/results/*.json into LaTeX macros and tables (research/paper/generated/*.tex).

The paper uses only these macros/tables for its numbers. Run after the experiments:
    python research/report.py
"""
import numpy as np

import common as c

LAB = c.labels()
MODEL_KEY = {"knn": "Knn", "svm": "Svm", "lr": "Lr", "rf": "Rf", "mlp": "Mlp", "mlp_shape": "MlpShape"}
REP_KEY = {"raw": "Raw", "norm": "Norm"}
REP_NAME = {"raw": "CSV coordinates", "norm": "wrist-normalized"}


def pm(values, digits=1):
    m, s = c.mean_std(values)
    return f"{100 * m:.{digits}f} $\\pm$ {100 * s:.{digits}f}"


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def sign_name(k):
    return c.bn(LAB[k])


# ----------------------------------------------------------------------------- dataset
def report_dataset():
    d = c.load_bdsl47()
    subj = d[["subject", "part", "gender", "age"]].drop_duplicates().sort_values("subject")
    rows = []
    for f in c.FOLDS:
        a = subj[subj.subject == f"alpha_s{f}"].iloc[0]
        g = subj[subj.subject == f"digit_s{f}"].iloc[0]
        rows.append(f"{int(f)} & {a.gender[0]}, {a.age} & {g.gender[0]}, {g.age} \\\\\n")
    table = ("\\begin{table}[t]\n\\centering\n\\caption{Subject folders of the BdSL47 keypoint files "
             "(gender, age as written in the folder names). Fold $i$ holds out both subjects of row $i$.}\n"
             "\\label{tab:subjects}\n\\small\n\\begin{tabular}{ccc}\n\\toprule\n"
             "Fold & Alphabet subject & Digit subject \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    same = sum(1 for f in c.FOLDS
               if tuple(subj[subj.subject == f"alpha_s{f}"][["gender", "age"]].iloc[0])
               == tuple(subj[subj.subject == f"digit_s{f}"][["gender", "age"]].iloc[0]))
    alpha_meta = set(map(tuple, subj[subj.part == "alpha"][["gender", "age"]].to_numpy()))
    digit_meta = set(map(tuple, subj[subj.part == "digit"][["gender", "age"]].to_numpy()))
    c.write_tex("dataset", {
        "nSamples": f"{len(d):,}".replace(",", "{,}"),
        "nAlpha": f"{(d.part == 'alpha').sum():,}".replace(",", "{,}"),
        "nDigit": f"{(d.part == 'digit').sum():,}".replace(",", "{,}"),
        "nSubjectFolders": str(d.subject.nunique()),
        "nSameNumberSameMeta": str(same),
        "nSharedMeta": str(len(alpha_meta & digit_meta)),
        "minPerSign": str(int(d.groupby(["subject", "label"]).size().min())),
        "maxPerSign": str(int(d.groupby(["subject", "label"]).size().max())),
    }, [table])


# ----------------------------------------------------------------------------- E1
def report_e1():
    r = c.load_json("e1_protocols")
    if not r:
        return
    e7 = c.load_json("e7_recordings")
    macros, rows, drops, block_drops, people_drops = {}, [], [], [], []
    for key, cfg in r["configs"].items():
        model, rep = cfg["model"], cfg["rep"]
        rnd = [v["acc"] for v in cfg["random"].values()]
        lso = [v["acc"] for v in cfg["lso"].values()]
        lso_f1 = [v["f1"] for v in cfg["lso"].values()]
        name = MODEL_KEY[model] + REP_KEY[rep]
        macros[f"accRand{name}"] = c.pct(np.mean(rnd))
        macros[f"accLso{name}"] = c.pct(np.mean(lso))
        macros[f"sdLso{name}"] = c.pct(np.std(lso, ddof=1))
        macros[f"minLso{name}"] = c.pct(np.min(lso))
        macros[f"maxLso{name}"] = c.pct(np.max(lso))
        drop = 100 * (np.mean(rnd) - np.mean(lso))
        drops.append(drop)
        macros[f"drop{name}"] = f"{drop:.1f}"
        blk = [v["acc"] for v in e7["blocked"][key]["blocks"].values()] if e7 else None
        if blk:
            macros[f"accBlock{name}"] = c.pct(np.mean(blk))
            block_drops.append(100 * (np.mean(rnd) - np.mean(blk)))
            people_drops.append(100 * (np.mean(blk) - np.mean(lso)))
        label = c.MODEL_NAMES[model] + ("$^\\dagger$" if model == "mlp_shape" else "")
        cells = [pm(rnd)] + ([pm(blk)] if blk else []) + [pm(lso), pm(lso_f1)]
        rows.append(f"{label} & {REP_NAME[rep]} & " + " & ".join(cells) + " \\\\\n")
    macros["dropMin"], macros["dropMax"] = f"{min(drops):.1f}", f"{max(drops):.1f}"
    if block_drops:
        macros["blockDropMin"], macros["blockDropMax"] = f"{min(block_drops):.1f}", f"{max(block_drops):.1f}"
        macros["peopleDropMin"], macros["peopleDropMax"] = f"{min(people_drops):.1f}", f"{max(people_drops):.1f}"
        macros["nPeopleGapLarger"] = str(sum(b > a for a, b in zip(block_drops, people_drops)))
        macros["nConfigs"] = str(len(block_drops))
    best_rand = max(r["configs"].values(), key=lambda v: np.mean([x["acc"] for x in v["random"].values()]))
    best_lso = max(r["configs"].values(), key=lambda v: np.mean([x["acc"] for x in v["lso"].values()]))
    macros["bestRandModel"] = c.MODEL_NAMES[best_rand["model"]] + f" ({REP_NAME[best_rand['rep']]})"
    macros["bestLsoModel"] = c.MODEL_NAMES[best_lso["model"]] + f" ({REP_NAME[best_lso['rep']]})"
    macros["bestLsoAcc"] = c.pct(np.mean([x["acc"] for x in best_lso["lso"].values()]))
    macros["bestRandAcc"] = c.pct(np.mean([x["acc"] for x in best_rand["random"].values()]))
    blocked_head = ("Blocked split & ", "blocked 5-fold split (the same people; test = a 20-sample stretch of every "
                    "recording that was not in training); ") if e7 else ("", "")
    table = ("\\begin{table*}[t]\n\\centering\n\\caption{Accuracy (\\%, mean $\\pm$ std) of the same classifiers "
             "under three protocols: random 80:20 split (5 seeds; the protocol of~\\cite{rayeed2023bdsl47}); "
             + blocked_head[1] + "leave-subjects-out (LSO; 10 folds, test people never seen). F1 = macro F1 under "
             "LSO. $^\\dagger$The application's classifier (the application also trains on mirrored copies, Table~\\ref{tab:ablation}).}\n\\label{tab:protocols}\n\\small\n"
             "\\begin{tabular}{ll" + "c" * (4 if e7 else 3) + "}\n\\toprule\n"
             "Classifier & Features & Random split & " + blocked_head[0] + "LSO (unseen signers) & LSO macro F1"
             " \\\\\n\\midrule\n" + "".join(rows[:5]) + "\\midrule\n" + "".join(rows[5:]) +
             "\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    c.write_tex("e1_protocols", macros, [table])


# ----------------------------------------------------------------------------- E2
def report_e2():
    r = c.load_json("e2_ablation")
    if not r:
        return
    cfg = r["configs"]

    def col(key, field):
        return [cfg[key]["folds"][f][field] for f in c.FOLDS]

    names = [("mlp|mirror=False", "63 normalized coordinates"), ("mlp|mirror=True", "\\quad + mirrored copies"),
             ("mlp_shape|mirror=False", "\\quad + shape features"),
             ("mlp_shape|mirror=True", "\\quad + shape features + mirrored copies$^\\dagger$")]
    rows = [f"{label} & {pm(col(k, 'acc'))} & {pm(col(k, 'acc_mirrored'))} \\\\\n" for k, label in names]
    macros = {}
    for k, short in zip([n[0] for n in names], ["Base", "Mirror", "Shape", "ShapeMirror"]):
        macros[f"abl{short}"] = c.pct(np.mean(col(k, "acc")))
        macros[f"abl{short}Left"] = c.pct(np.mean(col(k, "acc_mirrored")))
    macros["pShape"] = pval(c.wilcoxon(col("mlp_shape|mirror=False", "acc"), col("mlp|mirror=False", "acc")))
    macros["nShapeBetter"] = str(sum(a > b for a, b in zip(col("mlp_shape|mirror=False", "acc"),
                                                          col("mlp|mirror=False", "acc"))))
    macros["pMirrorLeft"] = pval(c.wilcoxon(col("mlp_shape|mirror=True", "acc_mirrored"),
                                            col("mlp_shape|mirror=False", "acc_mirrored")))
    macros["pMirrorRight"] = pval(c.wilcoxon(col("mlp_shape|mirror=True", "acc"),
                                             col("mlp_shape|mirror=False", "acc")))
    table = ("\\begin{table}[t]\n\\centering\n\\caption{Ablation on unseen signers (LSO, 10 folds; MLP; "
             "accuracy \\%, mean $\\pm$ std). \\emph{Mirrored test}: the same test hands flipped left/right, "
             "i.e.\\ as a left-handed signer would appear. $^\\dagger$Application model.}\n"
             "\\label{tab:ablation}\n\\small\n\\begin{tabular}{lcc}\n\\toprule\n"
             "Input & Test as recorded & Mirrored test \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e2_ablation", macros, [table])


# ----------------------------------------------------------------------------- E3
def report_e3():
    r = c.load_json("e3_confusions")
    if not r:
        return
    m = np.array(r["confusion"])
    rows, macros = [], {}
    for i, (key, p) in enumerate(r["pairs"].items()):
        new = list(p["new"].values())
        same = list(p["same"].values())
        rows.append(f"{sign_name(p['a'])} -- {sign_name(p['b'])} & {c.pct(p['lso_confusion_rate'])} & "
                    f"{pm(new)} & {pm(same)} \\\\\n")
        if i == 0:
            macros.update(topPair=f"{sign_name(p['a'])}--{sign_name(p['b'])}",
                          topPairRate=c.pct(p["lso_confusion_rate"]),
                          topPairNew=c.pct(np.mean(new)), topPairSame=c.pct(np.mean(same)),
                          topPairSameMin=c.pct(np.min(same)), topPairSameMax=c.pct(np.max(same)))
    same37 = list(r["same_person_37"].values())
    macros["accSameAll"], macros["sdSameAll"] = c.pct(np.mean(same37)), c.pct(np.std(same37, ddof=1))
    rec = {int(k): v for k, v in r["per_sign_recall"].items()}
    order = sorted(rec, key=rec.get)
    macros["worstSigns"] = ", ".join(f"{sign_name(k)} ({c.pct(rec[k], 0)}\\%)" for k in order[:5])
    macros["bestSigns"] = ", ".join(f"{sign_name(k)} ({c.pct(rec[k], 0)}\\%)" for k in order[::-1][:5])
    off = m.copy()
    np.fill_diagonal(off, 0)
    t, p_ = np.unravel_index(off.argmax(), off.shape)
    macros["topConfusion"] = f"{sign_name(t)} $\\rightarrow$ {sign_name(p_)}"
    macros["topConfusionRate"] = c.pct(off[t, p_] / m[t].sum())
    letter_digit = sum(off[a, b] for a in c.LETTERS for b in c.DIGITS) + sum(off[a, b] for a in c.DIGITS for b in c.LETTERS)
    macros["shareLetterDigit"] = c.pct(letter_digit / off.sum())
    table = ("\\begin{table}[t]\n\\centering\n\\caption{The most confused letter pairs. \\emph{LSO conf.}: share "
             "of the pair's test samples given the other letter (MLP + shape features, unseen signers). \\emph{New person}: "
             "binary classifier for the pair, trained on 9 alphabet subjects, tested on the 10th. \\emph{Same person}: "
             "trained on the first 50 samples of one subject, tested on that subject's later samples "
             "(accuracy \\%, mean $\\pm$ std over 10 subjects; chance = 50\\%).}\n\\label{tab:pairs}\n\\small\n"
             "\\begin{tabular}{lccc}\n\\toprule\nPair & LSO conf. & New person & Same person \\\\\n\\midrule\n"
             + "".join(rows) + "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e3_confusions", macros, [table])


# ----------------------------------------------------------------------------- E4
def report_e4():
    r = c.load_json("e4_words")
    if not r:
        return
    folds = r["folds"]
    methods = [("letters", "Letters only (no dictionary)"), ("exact", "Exact dictionary lookup"),
               ("edit", "Edit-distance matching"), ("app", "Look-alike score, as in the application"),
               ("channel", "Look-alike score + edit distance (ours)"),
               ("likelihood", "\\quad likelihood form $P(\\hat{s}\\mid s)$"),
               ("oracle", "\\quad with test-signer rates (oracle)")]

    def vals(setting, method, k):
        return [folds[f][setting][method][k] for f in c.FOLDS]

    rows, macros = [], {}
    for m, label in methods:
        cells = []
        for setting in ("token", "type"):
            for k in ("top1", "top5"):
                cells.append("--" if (m == "letters" and k == "top5") else pm(vals(setting, m, k)))
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\\n")
        for setting in ("token", "type"):
            for k in ("top1", "top5"):
                rank = {"top1": "TopOne", "top5": "TopFive"}[k]
                macros[f"word{m.capitalize()}{setting.capitalize()}{rank}"] = c.pct(np.mean(vals(setting, m, k)))
    for setting in ("token", "type"):
        S = setting.capitalize()
        macros[f"pAppExact{S}"] = pval(c.wilcoxon(vals(setting, "app", "top1"), vals(setting, "exact", "top1")))
        for other, O in (("exact", "Exact"), ("edit", "Edit"), ("app", "App")):
            for k, K in (("top1", ""), ("top5", "Five")):
                a, b = vals(setting, "channel", k), vals(setting, other, k)
                macros[f"pChan{O}{K}{S}"] = pval(c.wilcoxon(a, b))
                macros[f"nChanBetter{O}{K}{S}"] = str(sum(x > y for x, y in zip(a, b)))
    macros["letterAccWords"] = c.pct(np.mean([folds[f]["letter_acc"] for f in c.FOLDS]))
    macros["nWords"] = f"{r['n_words']:,}".replace(",", "{,}")
    macros["vocabSize"] = f"{r['vocab']:,}".replace(",", "{,}")
    import words as app_words                                  # the dictionary the decoders search
    macros["dictSize"] = f"{len(app_words.WordPredictor().entries):,}".replace(",", "{,}")
    table = ("\\begin{table*}[t]\n\\centering\n\\caption{Word accuracy (\\%, mean $\\pm$ std over 10 test signers) "
             "when unseen signers finger-spell " + macros["nWords"] + " words per fold. \\emph{Token}: words drawn "
             "by frequency from the " + macros["vocabSize"] + " most common words; \\emph{type}: drawn uniformly "
             "from them. Top-5 = the intended word is among the five suggestions.}\n\\label{tab:words}\n\\small\n"
             "\\begin{tabular}{lcccc}\n\\toprule\n& \\multicolumn{2}{c}{Token (frequent words)} & "
             "\\multicolumn{2}{c}{Type (any word)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
             "Decoder & Top-1 & Top-5 & Top-1 & Top-5 \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    c.write_tex("e4_words", macros, [table])


# ----------------------------------------------------------------------------- E5
def report_e5():
    r = c.load_json("e5_personal")
    if not r:
        return
    cfg = r["configs"]

    def acc(k, w):
        key = f"k={k}|w={w if k else 1}"
        return [cfg[key]["folds"][f] for f in c.FOLDS]

    macros = {"persZero": c.pct(np.mean(acc(0, 1))), "persZeroSd": c.pct(np.std(acc(0, 1), ddof=1))}
    words = {1: "One", 3: "Three", 5: "Five", 10: "Ten", 25: "TwentyFive", 50: "Fifty"}
    rows = []
    for k in r["ks"]:
        if k == 0:
            rows.append(f"0 & \\multicolumn{{2}}{{c}}{{{pm(acc(0, 1))}}} \\\\\n")
            continue
        for w in r["weights"]:
            macros[f"pers{words[k]}W{'One' if w == 1 else 'Ten'}"] = c.pct(np.mean(acc(k, w)))
        rows.append(f"{k} & {pm(acc(k, 1))} & {pm(acc(k, 10))} \\\\\n")
    macros["pFiveWTen"] = pval(c.wilcoxon(acc(5, 10), acc(0, 1)))
    table = ("\\begin{table}[t]\n\\centering\n\\caption{Accuracy (\\%) on new signers after adding $k$ of "
             "their own samples per sign to training, counted once ($w$=1) or ten times ($w$=10). "
             "Mean $\\pm$ std over 10 folds; test samples are the signers' later samples.}\n"
             "\\label{tab:personal}\n\\small\n\\begin{tabular}{rcc}\n\\toprule\n"
             "$k$ & $w$ = 1 & $w$ = 10 \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e5_personal", macros, [table])


# ----------------------------------------------------------------------------- E6
def report_e6():
    r = c.load_json("e6_speed")
    if not r:
        return
    macros = {
        "cpuName": r["machine"]["cpu"].replace("(R)", "").replace("(TM)", "").strip(),
        "mpMedian": f"{r['mediapipe']['median_ms']:.1f}", "mpPninetyfive": f"{r['mediapipe']['p95_ms']:.1f}",
        "pyMedian": f"{r['python_classifier']['median_ms']:.2f}",
        "jsMedian": f"{r['js_classifier']['median_ms']:.3f}" if r["js_classifier"] else "--",
        "webModelKB": f"{r['sizes_kb']['web_model_json']:.0f}",
        "handModelMB": f"{r['sizes_kb']['hand_landmarker_task'] / 1024:.1f}",
        "mlpParams": f"{r['mlp_parameters']:,}".replace(",", "{,}"),
        "mpFps": f"{1000 / (r['mediapipe']['median_ms'] + (r['js_classifier'] or r['python_classifier'])['median_ms']):.0f}",
    }
    c.write_tex("e6_speed", macros)


# ----------------------------------------------------------------------------- E7
def report_e7():
    r, e1 = c.load_json("e7_recordings"), c.load_json("e1_protocols")
    if not r or not e1:
        return
    nb = r["neighbours"]["norm"]
    macros = {"adjShare": c.pct(nb["adjacent_share"]), "adjChance": c.pct(nb["chance_share"]),
              "adjShareRaw": c.pct(r["neighbours"]["raw"]["adjacent_share"]),
              "distRatio": f"{nb['median_dist_any'] / nb['median_dist_adjacent']:.1f}"}
    names = {"random": ("OneRandom", "a random half of the samples", "the other half"),
             "alternate": ("OneAlternate", "every other sample", "the samples in between"),
             "first_half": ("OneFirstHalf", "the first half of every recording", "the second half")}
    rows = []
    for kind, (key, train, test) in names.items():
        acc = [v["acc"] for v in r["one_person"][kind].values()]
        macros[f"acc{key}"] = c.pct(np.mean(acc))
        macros[f"min{key}"], macros[f"max{key}"] = c.pct(np.min(acc)), c.pct(np.max(acc))
        rows.append(f"One person & {train} & {test} & {pm(acc)} \\\\\n")
    app = e1["configs"]["mlp_shape|norm"]
    rnd = [v["acc"] for v in app["random"].values()]
    blk = [v["acc"] for v in r["blocked"]["mlp_shape|norm"]["blocks"].values()]
    lso = [v["acc"] for v in app["lso"].values()]
    rows += ["\\midrule\n",
             f"All 20 folders & a random 80\\% & the other 20\\% & {pm(rnd)} \\\\\n",
             f"All 20 folders & 80\\% of every recording & an unseen 20-sample stretch & {pm(blk)} \\\\\n",
             f"18 folders & all their samples & the 2 held-out folders (LSO) & {pm(lso)} \\\\\n"]
    macros.update(accAppRand=c.pct(np.mean(rnd)), accAppBlock=c.pct(np.mean(blk)), accAppLso=c.pct(np.mean(lso)))
    table = ("\\begin{table}[t]\n\\centering\n\\caption{Where the random-split accuracy comes from (MLP + shape "
             "features; accuracy \\%, mean $\\pm$ std). Top: models trained on one alphabet subject and tested on the same "
             "subject (10 subjects, 37 letters). Bottom: all 47 signs; the blocked split leaves out 2 samples on "
             "each side of the test stretch.}\n\\label{tab:recording}\n\\small\n"
             "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{p{1.45cm}p{2.25cm}p{2.0cm}c}\n\\toprule\n"
             "People & Trained on & Tested on & Accuracy \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e7_recordings", macros, [table])


def main():
    report_dataset()
    for f in (report_e1, report_e2, report_e3, report_e4, report_e5, report_e6, report_e7):
        f()
    c.log("report: wrote " + ", ".join(p.name for p in sorted(c.GENERATED.glob("*.tex"))))


if __name__ == "__main__":
    main()
