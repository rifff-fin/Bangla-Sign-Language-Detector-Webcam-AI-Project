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


def join_signs(ks):
    names = [sign_name(k) for k in ks]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1] if names else "none"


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
        n_larger = sum(b > a for a, b in zip(block_drops, people_drops))
        macros["peopleGapShare"] = (f"all {len(block_drops)}" if n_larger == len(block_drops)
                                    else f"{n_larger} of the {len(block_drops)}")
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
             "\\label{tab:ablation}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{lcc}\n\\toprule\n"
             "Input & Test as recorded & Mirrored test \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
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
               ("edit", "Edit-distance matching"), ("app", "Look-alike score (first application version)"),
               ("channel", "Look-alike score + edit distance (ours, in the application)"),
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
    later_rows = []
    if "later" in folds[c.FOLDS[0]]:
        ks = r.get("enrol_ks", [10, 50])
        lmethods = [("edit", "Edit-distance matching"), ("channel", "Look-alike + edit, another signer's rates")]
        lmethods += [(f"enrol{k}", f"Look-alike + edit, own rates from {k} samples per letter") for k in ks]

        def lvals(setting, method, k):
            return [folds[f]["later"][setting][method][k] for f in c.FOLDS]

        for m, label in lmethods:
            cells = [pm(lvals(st, m, k)) for st in ("token", "type") for k in ("top1", "top5")]
            later_rows.append(f"{label} & " + " & ".join(cells) + " \\\\\n")
            for st in ("token", "type"):
                for k in ("top1", "top5"):
                    rank = {"top1": "TopOne", "top5": "TopFive"}[k]
                    name = ({"edit": "Edit", "channel": "Channel"}[m] if m in ("edit", "channel")
                            else "Enrol" + {10: "Ten", 50: "Fifty"}[int(m[5:])])
                    macros[f"later{name}{st.capitalize()}{rank}"] = c.pct(np.mean(lvals(st, m, k)))
        for st in ("token", "type"):
            S = st.capitalize()
            for k, K in (("top1", ""), ("top5", "Five")):
                a, b_ = lvals(st, "enrol50", k), lvals(st, "channel", k)
                macros[f"pEnrolChan{K}{S}"] = pval(c.wilcoxon(a, b_))
                macros[f"nEnrolBetter{K}{S}"] = str(sum(x > y for x, y in zip(a, b_)))
                macros[f"pEnrolEdit{K}{S}"] = pval(c.wilcoxon(a, lvals(st, "edit", k)))
                a10 = lvals(st, "enrol10", k)
                macros[f"pEnrolTenChan{K}{S}"] = pval(c.wilcoxon(a10, b_))
        macros["letterAccLater"] = c.pct(np.mean([folds[f]["later"]["letter_acc"] for f in c.FOLDS]))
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
             ("\\midrule\n\\multicolumn{5}{l}{\\emph{Enrolment: words spelled with the test signers' later samples "
              "(positions $\\geq$ 50); own rates measured on their first samples}} \\\\\n" + "".join(later_rows)
              if later_rows else "") +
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
             "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{>{\\raggedright\\arraybackslash}p{1.45cm}>{\\raggedright\\arraybackslash}p{2.25cm}>{\\raggedright\\arraybackslash}p{2.0cm}c}\n\\toprule\n"
             "People & Trained on & Tested on & Accuracy \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e7_recordings", macros, [table])


# ----------------------------------------------------------------------------- E8
def report_e8():
    r = c.load_json("e8_second_dataset")
    if not r:
        return
    nb = r["neighbours"]["norm"]
    macros = {"bslSamples": f"{r['n_samples']:,}".replace(",", "{,}"), "bslVolunteers": str(len(r["volunteers"])),
              "bslAdjShare": c.pct(nb["adjacent_share"]), "bslAdjChance": c.pct(nb["chance_share"])}
    rows, drops = [], []
    for key in r["random"]:
        model, rep = key.split("|")
        rnd = [v["acc"] for v in r["random"][key].values()]
        lovo = [v["acc"] for v in r["lovo"][key].values()]
        name = MODEL_KEY[model] + REP_KEY[rep]
        macros[f"bslRand{name}"], macros[f"bslLovo{name}"] = c.pct(np.mean(rnd)), c.pct(np.mean(lovo))
        macros[f"bslMinLovo{name}"], macros[f"bslMaxLovo{name}"] = c.pct(np.min(lovo)), c.pct(np.max(lovo))
        drops.append(100 * (np.mean(rnd) - np.mean(lovo)))
        label = c.MODEL_NAMES[model] + ("$^\\dagger$" if model == "mlp_shape" else "")
        short = {"raw": "CSV", "norm": "wrist-n."}[rep]
        rows.append(f"{label} & {short} & {pm(rnd)} & {pm(lovo)} \\\\\n")
    macros["bslDropMin"], macros["bslDropMax"] = f"{min(drops):.1f}", f"{max(drops):.1f}"
    macros["bslRandMin"] = c.pct(min(np.mean([v["acc"] for v in x.values()]) for x in r["random"].values()))
    blk = [v["acc"] for v in r["blocked"]["mlp_shape|norm"].values()]
    macros["bslBlockMlpShapeNorm"] = c.pct(np.mean(blk))
    for direction, M in (("bdsl47->bsl48", "ToBsl"), ("bsl48->bdsl47", "ToBdsl")):
        x = r["cross"][direction]
        per = list(x["per_group"].values())
        macros[f"cross{M}"] = c.pct(x["acc"])
        macros[f"cross{M}Min"], macros[f"cross{M}Max"] = c.pct(min(per)), c.pct(max(per))
        rec = {int(k): v for k, v in x["per_sign"].items()}
        worst = sorted(rec, key=rec.get)[:5]
        macros[f"cross{M}Worst"] = ", ".join(f"{sign_name(k)} ({c.pct(rec[k], 0)}\\%)" for k in worst)
        macros[f"cross{M}NBelowTwenty"] = str(sum(v < 0.2 for v in rec.values()))
        rare = [k for k in sorted(rec, key=rec.get) if rec[k] < 0.02]
        macros[f"cross{M}NRare"], macros[f"cross{M}Rare"] = str(len(rare)), join_signs(rare)
    f = r.get("forms")
    if f:
        closest = [min(a, b) for a, b in zip(f["closer_bdsl47"], f["closer_bsl48"])]
        far = c.far_signs(f["closer_bdsl47"], f["closer_bsl48"])
        ref, _ = c.forms_shown(r)
        macros["nFormFar"], macros["formFarSigns"] = str(len(far)), join_signs(far)
        macros["formFarMin"], macros["formFarMax"] = str(min(closest[k] for k in far)), str(max(closest[k] for k in far))
        macros["formOtherMax"] = str(max(closest[k] for k in range(47) if k not in far))
        macros["formFarThreshold"] = str(c.FAR_SIGN)
        macros["formRefSigns"] = join_signs(ref)
        macros["zRatio"] = f"{f['depth']['z_ratio']:.1f}"
        for name, M in (("z_rescaled", "Rescaled"), ("no_z", "NoZ")):
            far_d = c.far_signs(f["depth"][name]["closer_bdsl47"], f["depth"][name]["closer_bsl48"])
            macros[f"formSame{M}"] = "yes" if far_d == far else "no"
            macros[f"formFar{M}"] = join_signs(far_d)
        for direction, M, n in (("bdsl47->bsl48", "ToBsl", f["n_bsl48"]), ("bsl48->bdsl47", "ToBdsl", f["n_bdsl47"])):
            rec = {int(k): v for k, v in r["cross"][direction]["per_sign"].items()}
            keep = [k for k in range(47) if k not in far]
            macros[f"cross{M}Other"] = c.pct(sum(rec[k] * n[k] for k in keep) / sum(n[k] for k in keep))
    z = r["cross"].get("bdsl47->bsl48|z_rescaled")
    if z:
        macros["crossToBslZ"] = c.pct(z["acc"])
    table = ("\\begin{table}[t]\n\\centering\n\\caption{Second dataset: BSL-Static-48~\\cite{khan2026bslstatic48} "
             "(" + macros["bslSamples"] + " original photos of " + macros["bslVolunteers"] + " volunteers, 47 shared signs). "
             "Accuracy \\%, mean $\\pm$ std: random 80:20 split (5 seeds) and leave-one-volunteer-out (LOVO, 5 folds). "
             "$^\\dagger$Application's classifier.}\n\\label{tab:second}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n"
             "\\begin{tabular}{llcc}\n\\toprule\nClassifier & Features & Random split & LOVO \\\\\n\\midrule\n"
             + "".join(rows[:5]) + "\\midrule\n" + "".join(rows[5:]) +
             "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e8_second_dataset", macros, [table])


# ----------------------------------------------------------------------------- E9
VARIANT_NAME = {"base": "Application model (MLP + shape, mirrored)", "frame": "\\quad + hand-frame coordinates",
                "aug": "\\quad + hand augmentation", "frame_aug": "\\quad + both"}
VARIANT_KEY = {"base": "Base", "frame": "Frame", "aug": "Aug", "frame_aug": "Ours"}


def report_e9():
    r = c.load_json("e9_improve")
    if not r:
        return
    macros, rows = {}, []

    def accs(kind, v):
        return [x["acc"] for x in r[kind][v].values()]

    for v in r["variants"]:
        K = VARIANT_KEY[v]
        lso, lovo = accs("bdsl47_lso", v), accs("bsl48_lovo", v)
        cross = r["cross"][v]["acc"]
        macros[f"imp{K}Lso"], macros[f"imp{K}Lovo"], macros[f"imp{K}Cross"] = (
            c.pct(np.mean(lso)), c.pct(np.mean(lovo)), c.pct(cross))
        rows.append(f"{VARIANT_NAME[v]} & {pm(lso)} & {pm(lovo)} & {c.pct(cross)} \\\\\n")
        if v != "base":
            macros[f"p{K}Lso"] = pval(c.wilcoxon(lso, accs("bdsl47_lso", "base")))
            macros[f"n{K}BetterLso"] = str(sum(a > b for a, b in zip(lso, accs("bdsl47_lso", "base"))))
            macros[f"n{K}BetterLovo"] = str(sum(a > b for a, b in zip(lovo, accs("bsl48_lovo", "base"))))
            per_v = r["cross"][v]["per_volunteer"]
            macros[f"n{K}BetterCross"] = str(sum(per_v[k] > r["cross"]["base"]["per_volunteer"][k] for k in per_v))
    rows.append("\\midrule\n\\multicolumn{4}{l}{\\emph{Trained on the other dataset as well (more signers)}} \\\\\n")
    for v in ("base", "frame_aug"):
        K = VARIANT_KEY[v]
        lso, lovo = accs("bdsl47_lso_pooled", v), accs("bsl48_lovo_pooled", v)
        macros[f"pool{K}Lso"], macros[f"pool{K}Lovo"] = c.pct(np.mean(lso)), c.pct(np.mean(lovo))
        macros[f"poolMin{K}Lovo"] = c.pct(np.min(lovo))
        name = "Application model" if v == "base" else "\\quad + both changes"
        rows.append(f"{name} & {pm(lso)} & {pm(lovo)} & -- \\\\\n")
    macros["pPoolBaseLso"] = pval(c.wilcoxon(accs("bdsl47_lso_pooled", "base"), accs("bdsl47_lso", "base")))
    macros["pPoolOursLso"] = pval(c.wilcoxon(accs("bdsl47_lso_pooled", "frame_aug"), accs("bdsl47_lso", "base")))
    macros["nPoolOursBetterLso"] = str(sum(a > b for a, b in zip(accs("bdsl47_lso_pooled", "frame_aug"),
                                                                 accs("bdsl47_lso", "base"))))
    macros["nPoolOursBetterLovo"] = str(sum(a > b for a, b in zip(accs("bsl48_lovo_pooled", "frame_aug"),
                                                                  accs("bsl48_lovo", "base"))))
    gain_lso = 100 * (np.mean(accs("bdsl47_lso_pooled", "frame_aug")) - np.mean(accs("bdsl47_lso", "base")))
    gain_lovo = 100 * (np.mean(accs("bsl48_lovo_pooled", "frame_aug")) - np.mean(accs("bsl48_lovo", "base")))
    macros["gainLso"], macros["gainLovo"] = f"{gain_lso:.1f}", f"{gain_lovo:.1f}"
    table = ("\\begin{table}[t]\n\\centering\n\\caption{Accuracy on new signers (\\%, mean $\\pm$ std over folds). "
             "BdSL47: leave-subjects-out (10 folds); BSL-Static-48: leave-one-volunteer-out (5 folds); Cross: trained on "
             "all of BdSL47, tested on all of BSL-Static-48. BSL-Static-48 was not used to design the changes.}\n"
             "\\label{tab:improve}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\columnwidth}{!}{%\n"
             "\\begin{tabular}{lccc}\n\\toprule\n"
             "Model & BdSL47 & BSL-St.-48 & Cross \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    conf_rows = []
    for v, K in (("base", "Base"), ("frame_aug", "Ours")):
        cf = r["confidence"][v]
        macros[f"ece{K}"], macros[f"meanConf{K}"] = c.pct(cf["ece"]), c.pct(cf["mean_conf"])
        for t, T in (("0.6", "Six"), ("0.9", "Nine")):
            macros[f"cov{K}{T}"] = c.pct(cf["at"][t]["coverage"])
            macros[f"acc{K}{T}"] = c.pct(cf["at"][t]["accuracy"])
            macros[f"rej{K}{T}"] = c.pct(1 - cf["at"][t]["coverage"])
    for t in ("0.0", "0.5", "0.6", "0.8", "0.9", "0.95"):
        cells = []
        for v in ("base", "frame_aug"):
            a = r["confidence"][v]["at"][t]
            cells += [c.pct(a["coverage"]), c.pct(a["accuracy"]) if a["accuracy"] is not None else "--"]
        conf_rows.append(f"{t} & " + " & ".join(cells) + " \\\\\n")
    ctable = ("\\begin{table}[t]\n\\centering\n\\caption{Confidence on new signers (BdSL47, LSO). A prediction is "
              "accepted only if the highest class probability is at least $t$: share of accepted samples (Acc.\\ share) and "
              "accuracy of the accepted ones (\\%). ECE = expected calibration error.}\n\\label{tab:confidence}\n\\small\n"
              "\\begin{tabular}{rcccc}\n\\toprule\n& \\multicolumn{2}{c}{Application model} & "
              "\\multicolumn{2}{c}{+ both changes} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
              "$t$ & Acc.\\ share & Accuracy & Acc.\\ share & Accuracy \\\\\n\\midrule\n" + "".join(conf_rows) +
              "\\midrule\nECE & \\multicolumn{2}{c}{" + macros["eceBase"] + "} & \\multicolumn{2}{c}{" + macros["eceOurs"] +
              "} \\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e9_improve", macros, [table])
    c.write_tex("e9_confidence", None, [ctable])                  # table only (placed in another section)


# ----------------------------------------------------------------------------- E10
NUM_WORD = {1: "One", 2: "Two", 4: "Four", 6: "Six", 9: "Nine", 5: "Five", 10: "Ten", 25: "TwentyFive", 0: "All"}


def report_e10():
    r = c.load_json("e10_budget")
    if not r:
        return
    macros = {}
    for n in r["ns"]:
        for m in r["ms"]:
            v = list(r["budget"][f"n={n}|m={m}"].values())
            macros[f"budget{NUM_WORD[n]}{NUM_WORD[m]}"] = c.pct(np.mean(v))
    means = [np.mean(list(v.values())) for v in r["alpha"].values()]
    e2 = c.load_json("e2_ablation")
    if e2:
        means.append(np.mean([e2["configs"]["mlp_shape|mirror=True"]["folds"][f]["acc"] for f in c.FOLDS]))
    macros["alphaMin"], macros["alphaMax"] = c.pct(min(means)), c.pct(max(means))
    acc = {(n, m): np.mean(list(r["budget"][f"n={n}|m={m}"].values())) for n in r["ns"] for m in r["ms"]}
    lo_n, hi_n, lo_m = min(r["ns"]), max(r["ns"]), min(m for m in r["ms"] if m)
    macros["budgetGainSigners"] = f"{100 * (acc[(hi_n, 0)] - acc[(lo_n, 0)]):.1f}"
    macros["budgetGainSamples"] = f"{100 * (acc[(hi_n, 0)] - acc[(hi_n, lo_m)]):.1f}"
    macros["budgetMaxPairs"], macros["budgetMinSamples"] = str(hi_n), str(lo_m)
    c.write_tex("e10_budget", macros)


# ----------------------------------------------------------------------------- E11
NUM_W = {25: "TwentyFive", 50: "Fifty", 100: "Hundred", 200: "TwoHundred"}


def report_e11():
    r = c.load_json("e11_picked_words")
    if not r:
        return
    F = r["folds"]
    fs = list(F)

    def let(name):
        return [F[f][name]["letter_acc"] for f in fs]

    def word(name, k="top1"):
        return [F[f][name]["words"]["channel"][k] for f in fs]

    def harv(name, key):
        return np.mean([F[f]["harvest"][name][key] for f in fs])

    enrol = f"enrol|{r['enrol_k']}"
    macros = {"pickBase": c.pct(np.mean(let("base"))), "pickWordBase": c.pct(np.mean(word("base"))),
              "pickWordFiveBase": c.pct(np.mean(word("base", "top5"))),
              "pickEnrol": c.pct(np.mean(let(enrol))), "pickWordEnrol": c.pct(np.mean(word(enrol))),
              "pickWordFiveEnrol": c.pct(np.mean(word(enrol, "top5"))), "pickEnrolK": str(r["enrol_k"]),
              "pickEnrolN": f"{harv(enrol, 'n_samples'):.0f}", "pickWeight": str(r["weight"]),
              "pEnrolBase": pval(c.wilcoxon(let(enrol), let("base"))),
              "pickedShare": c.pct(np.mean([F[f]["harvest"][f"picked|{max(r['ws'])}"]["picked_share"] for f in fs]))}
    rows = [f"No own samples & 0 & -- & {pm(let('base'))} & {c.pct(np.mean(word('base')))} & "
            f"{c.pct(np.mean(word('base', 'top5')))} \\\\\n",
            f"Enrolment, {r['enrol_k']} per letter & {harv(enrol, 'n_samples'):.0f} & {harv(enrol, 'n_signs'):.0f} & "
            f"{pm(let(enrol))} & {c.pct(np.mean(word(enrol)))} & {c.pct(np.mean(word(enrol, 'top5')))} \\\\\n",
            "\\midrule\n\\multicolumn{6}{l}{\\emph{Labels from the words the user picks, after $W$ words}} \\\\\n"]
    for kind, K in (("picked", "Pick"), ("auto", "Auto")):
        if kind == "auto":
            rows.append("\\midrule\n\\multicolumn{6}{l}{\\emph{Labels from the top-1 word, no user action}} \\\\\n")
        for w in r["ws"]:
            name, W = f"{kind}|{w}", NUM_W.get(w, str(w))
            macros[f"{K.lower()}{W}"] = c.pct(np.mean(let(name)))
            macros[f"{K.lower()}Word{W}"] = c.pct(np.mean(word(name)))
            macros[f"{K.lower()}WordFive{W}"] = c.pct(np.mean(word(name, "top5")))
            macros[f"{K.lower()}N{W}"] = f"{harv(name, 'n_samples'):.0f}"
            macros[f"{K.lower()}Signs{W}"] = f"{harv(name, 'n_signs'):.0f}"
            macros[f"p{K}{W}"] = pval(c.wilcoxon(let(name), let("base")))
            macros[f"p{K}Word{W}"] = pval(c.wilcoxon(word(name), word("base")))
            macros[f"n{K}Better{W}"] = str(sum(a > b for a, b in zip(let(name), let("base"))))
            macros[f"p{K}Enrol{W}"] = pval(c.wilcoxon(let(name), let(enrol)))
            macros[f"p{K}WordEnrol{W}"] = pval(c.wilcoxon(word(name), word(enrol)))
            if kind == "auto":
                macros[f"autoLabelAcc{W}"] = c.pct(harv(name, "label_acc"))
            rows.append(f"$W = {w}$ & {harv(name, 'n_samples'):.0f} & {harv(name, 'n_signs'):.0f} & {pm(let(name))} & "
                        f"{c.pct(np.mean(word(name)))} & {c.pct(np.mean(word(name, 'top5')))} \\\\\n")
    table = ("\\begin{table}[t]\n\\centering\n\\caption{Learning a new user's signs while they use the application "
             "(10 unseen alphabet signers). The user's labelled samples (counted " + str(r["weight"]) + " times) are "
             "added to the training data; tests on the user's later samples. Own: labelled own samples; Signs: letters "
             "with at least one of them (of 37). Letter accuracy (mean $\\pm$ std) and accuracy for 2{,}000 new "
             "frequent words (top-1 / top-5, look-alike score completed by edit distance), \\%.}\n\\label{tab:picked}\n"
             "\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrccc}\n\\toprule\n"
             "Own samples from & Own & Signs & Letters & Top-1 & Top-5 \\\\\n\\midrule\n" + "".join(rows) +
             "\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    c.write_tex("e11_picked_words", macros, [table])


def main():
    report_dataset()
    for f in (report_e1, report_e2, report_e3, report_e4, report_e5, report_e6, report_e7, report_e8, report_e9,
              report_e10, report_e11):
        f()
    c.log("report: wrote " + ", ".join(p.name for p in sorted(c.GENERATED.glob("*.tex"))))


if __name__ == "__main__":
    main()
