"""Figures for the paper, drawn from research/results/*.json -> research/paper/figures/*.pdf (+ .png).

    python research/figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common as c  # noqa: E402

COL, FULL = 3.45, 7.1                        # IEEE column / page width (inches)
BLUE, ORANGE, GREEN, RED, SKY, PURPLE, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9",
                                               "#CC79A7", "#8C8C8C")   # Okabe-Ito (colour-blind safe)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "savefig.dpi": 300,
})
SHORT = {"knn": "k-NN", "svm": "SVM", "lr": "LR", "rf": "RF", "mlp": "MLP", "mlp_shape": "MLP+shape"}


def save(fig, name):
    fig.savefig(c.FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(c.FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def fig_protocols():
    r = c.load_json("e1_protocols")
    if not r:
        return
    e7 = c.load_json("e7_recordings")
    keys = list(r["configs"])
    cfgs = [r["configs"][k] for k in keys]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [2.3, 1]})
    x = np.arange(len(cfgs))
    series = [("Random 80:20 split", SKY, [[v["acc"] * 100 for v in cf["random"].values()] for cf in cfgs])]
    if e7:
        series.append(("Blocked split (same people, unseen stretch)", ORANGE,
                       [[v["acc"] * 100 for v in e7["blocked"][k]["blocks"].values()] for k in keys]))
    series.append(("Leave-subjects-out (unseen people)", BLUE,
                   [[v["acc"] * 100 for v in cf["lso"].values()] for cf in cfgs]))
    w = 0.8 / len(series)
    for i, (label, col, vals) in enumerate(series):
        a.bar(x + (i - (len(series) - 1) / 2) * w, [np.mean(v) for v in vals], w * 0.95,
              yerr=[np.std(v, ddof=1) for v in vals], color=col, label=label, error_kw={"lw": 0.5, "capsize": 1})
    a.set_xticks(x, [SHORT[cf["model"]].replace("+", "+\n") for cf in cfgs])
    a.set_ylabel("Accuracy (%)")
    a.set_ylim(0, 100)
    a.axvline(4.5, color=GREY, lw=0.5, ls=":")
    n_raw = sum(cf["rep"] == "raw" for cf in cfgs)
    for center, text in (((n_raw - 1) / 2, "CSV coordinates (as published)"),
                         ((n_raw + len(cfgs) - 1) / 2, "wrist-normalized")):
        a.annotate(text, xy=(center, 0), xycoords=("data", "axes fraction"), xytext=(0, -24),
                   textcoords="offset points", ha="center", va="top", fontsize=7, color="#444444")
    a.set_title("(a) Same data and models, three evaluation protocols", loc="left")
    app = r["configs"]["mlp_shape|norm"]
    folds = [app["lso"][f]["acc"] * 100 for f in c.FOLDS]
    b.bar(np.arange(10), folds, 0.7, color=BLUE)
    b.axhline(np.mean([v["acc"] * 100 for v in app["random"].values()]), color=SKY, lw=1, ls="--",
              label="random")
    if e7:
        b.axhline(np.mean([v["acc"] * 100 for v in e7["blocked"]["mlp_shape|norm"]["blocks"].values()]),
                  color=ORANGE, lw=1, ls="-.", label="blocked")
    b.axhline(np.mean(folds), color=BLUE, lw=1, ls=":", label="LSO mean")
    b.set_xticks(np.arange(10), [str(int(f)) for f in c.FOLDS])
    b.set_xlabel("Held-out fold (signer pair)")
    b.set_ylim(0, 100)
    b.set_title("(b) MLP+shape: each unseen fold; lines = means", loc="left")
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.9))
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(series), frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.5, handlelength=1.4)
    save(fig, "fig_protocols")


def fig_confusion():
    r = c.load_json("e3_confusions")
    if not r:
        return
    m = np.array(r["confusion"], float)
    m = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(COL, COL * 0.92))
    im = ax.imshow(np.sqrt(m), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    for pos in (36.5,):
        ax.axhline(pos, color=RED, lw=0.6)
        ax.axvline(pos, color=RED, lw=0.6)
    ticks = list(range(0, 47, 5))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Predicted sign id")
    ax.set_ylabel("True sign id (0-36 letters, 37-46 digits)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=np.sqrt([0, 0.05, 0.2, 0.5, 1]))
    cb.ax.set_yticklabels(["0", "5%", "20%", "50%", "100%"])
    cb.outline.set_linewidth(0.4)
    save(fig, "fig_confusion")


def fig_words():
    r = c.load_json("e4_words")
    if not r:
        return
    methods = [("exact", "Exact\nlookup"), ("edit", "Edit\ndistance"), ("app", "Look-alike\n(first app)"),
               ("channel", "Look-alike\n+ edit (ours)"), ("oracle", "Oracle\nrates")]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    x = np.arange(len(methods))
    for j, (k, col, off, label) in enumerate((("top1", BLUE, -0.2, "top-1"), ("top5", SKY, 0.2, "top-5"))):
        vals = [[r["folds"][f]["token"][m][k] * 100 for f in c.FOLDS] for m, _ in methods]
        ax.bar(x + off, [np.mean(v) for v in vals], 0.38, yerr=[np.std(v, ddof=1) for v in vals], color=col,
               error_kw={"lw": 0.6, "capsize": 1.5}, label=label)
    ax.set_xticks(x, [lab for _, lab in methods])
    ax.set_ylabel("Frequent words right (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
    save(fig, "fig_words")


def fig_personal():
    r = c.load_json("e5_personal")
    if not r:
        return
    cfg = r["configs"]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    base = [cfg["k=0|w=1"]["folds"][f] * 100 for f in c.FOLDS]
    ks = [k for k in r["ks"] if k > 0]
    for w, col, mk in ((1, SKY, "o"), (10, BLUE, "s")):
        vals = np.array([[cfg[f"k={k}|w={w}"]["folds"][f] * 100 for f in c.FOLDS] for k in ks])
        xs = [0] + ks
        mean = np.concatenate([[np.mean(base)], vals.mean(1)])
        sd = np.concatenate([[np.std(base, ddof=1)], vals.std(1, ddof=1)])
        ax.plot(xs, mean, marker=mk, ms=3, color=col, lw=1, label=f"own samples counted {'once' if w == 1 else '10 times'}")
        ax.fill_between(xs, mean - sd, mean + sd, color=col, alpha=0.15, lw=0)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0] + ks, [str(k) for k in [0] + ks])
    ax.set_xlabel("Own samples per sign added to training ($k$)")
    ax.set_ylabel("Accuracy on new signer (%)")
    ax.set_ylim(40, 100)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_personal")


def fig_budget():
    r = c.load_json("e10_budget")
    if not r:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    styles = {5: (SKY, "o"), 10: (GREEN, "s"), 25: (ORANGE, "^"), 0: (BLUE, "D")}
    for m in r["ms"]:
        vals = np.array([[r["budget"][f"n={n}|m={m}"][f] * 100 for f in c.FOLDS] for n in r["ns"]])
        col, mk = styles[m]
        ax.errorbar(r["ns"], vals.mean(1), yerr=vals.std(1, ddof=1) / np.sqrt(vals.shape[1]), color=col, marker=mk,
                    ms=3, lw=1,
                    capsize=1.5, elinewidth=0.5, label=f"{m} samples per sign" if m else "all (about 100) per sign")
    ax.set_xticks(r["ns"])
    ax.set_xlabel("Signer pairs in training (alphabet + digit folder)")
    ax.set_ylabel("Accuracy on new signers (%)")
    ax.set_ylim(40, 75)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_budget")


EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def fig_forms():
    r = c.load_json("e8_second_dataset")
    if not r or "forms" not in r:
        return
    ref, far = c.forms_shown(r)
    signs = ref + far
    fig, axes = plt.subplots(2, 2 * len(signs), figsize=(FULL, 2.2))
    fig.subplots_adjust(left=0.03, right=0.99, top=0.9, bottom=0.01, hspace=0.08, wspace=0.05)
    for j, k in enumerate(signs):
        for i, (ds, col) in enumerate((("bdsl47", BLUE), ("bsl48", ORANGE))):
            P = np.array(r["forms"]["shapes"][str(k)][ds]).reshape(21, 3)
            for v, (cx, view) in enumerate(((0, "palm"), (2, "side"))):
                ax = axes[i, 2 * j + v]
                for e in EDGES:
                    ax.plot(P[list(e), cx], P[list(e), 1], "-", color=col, lw=0.9, solid_capstyle="round")
                ax.plot(P[0, cx], P[0, 1], "o", color=col, ms=2)
                ax.set_aspect("equal")
                ax.set_xlim(-1.2, 1.2)
                ax.set_ylim(-0.15, 2.35)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if i == 0:
                    ax.set_title(f"({chr(97 + j)}) {view}", fontsize=7)
        if j == len(ref) - 1:
            x = (axes[0, 2 * j + 1].get_position().x1 + axes[0, 2 * j + 2].get_position().x0) / 2
            fig.add_artist(plt.Line2D([x, x], [0.04, 0.96], color=GREY, lw=0.6, ls="--"))
    axes[0, 0].set_ylabel("BdSL47", fontsize=7, color=BLUE)
    axes[1, 0].set_ylabel("BSL-Static-48", fontsize=7, color=ORANGE)
    save(fig, "fig_forms")


def fig_picked():
    r = c.load_json("e11_picked_words")
    if not r:
        return
    F, ws = r["folds"], [0] + r["ws"]
    enrol = f"enrol|{r['enrol_k']}"

    def series(kind, metric):
        names = ["base"] + [f"{kind}|{w}" for w in r["ws"]]
        return np.array([[metric(F[f][n]) * 100 for f in F] for n in names])

    metrics = (("(a) Letters", lambda x: x["letter_acc"]), ("(b) Frequent words, top-1",
                                                             lambda x: x["words"]["channel"]["top1"]))
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True)
    for ax, (title, metric) in zip(axes, metrics):
        for kind, col, mk, ls, label in (("picked", BLUE, "o", "-", "picked words"),
                                         ("auto", SKY, "s", "--", "top-1 word, no user action")):
            v = series(kind, metric)
            ax.errorbar(ws, v.mean(1), yerr=v.std(1, ddof=1) / np.sqrt(v.shape[1]), color=col, marker=mk, ms=2.5,
                        lw=1, ls=ls, capsize=1.5, elinewidth=0.5, label=label)
        e = np.mean([metric(F[f][enrol]) * 100 for f in F])
        ax.axhline(e, color=ORANGE, lw=0.9, ls=":", label=f"enrolment, {r['enrol_k']} per letter")
        ax.set_title(title, fontsize=7)
        ax.set_xticks(ws)
        ax.set_xlabel("Words spelled")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(65, 90)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig_picked")


def main():
    for f in (fig_protocols, fig_confusion, fig_words, fig_personal, fig_budget, fig_forms, fig_picked):
        f()
    c.log("figures: " + ", ".join(p.name for p in sorted(c.FIGURES.glob("*.pdf"))))


if __name__ == "__main__":
    main()
