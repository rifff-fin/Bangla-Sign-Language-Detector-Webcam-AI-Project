# 🔬 Research: from app to paper — status

_Started 2026-12-14. Goal: a solo-authored paper by Abdullah Al Rifat, built on this project._

**Rule for the whole folder:** the paper only contains numbers that the scripts here measured.
Each experiment writes `results/<name>.json`; `report.py` turns those into LaTeX macros and tables in
`paper/generated/`; `figures.py` draws `paper/figures/`. Nobody types a result number into the paper by hand.

## Step-by-step status

| Step | What | Status |
|---|---|---|
| 0 | Verify the facts and references (BdSL47 article read via Europe PMC; others via Crossref/arXiv/NCBI) | ✅ |
| 1 | `common.py`: read the original BdSL47 CSVs (47,000 samples, 20 subject folders) | ✅ |
| 2 | **E1** `e1_protocols.py`: random 80:20 split vs. unseen signers, 6 classifiers × 2 feature types | ✅ |
| 3 | **E2** `e2_ablation.py`: shape features and mirroring (incl. simulated left-handed signers) | ✅ |
| 4 | **E3** `e3_confusions.py`: confusion matrix; same-person vs. new-person tests for look-alike pairs | ✅ |
| 5 | **E4** `e4_words.py`: letters → words for unseen signers (exact / edit distance / look-alike decoding, enrolment) | ✅ |
| 6 | **E5** `e5_personal.py`: how many own samples a new signer needs | ✅ |
| 7 | **E6** `e6_speed.py`: speed and size (MediaPipe, Python, JavaScript) | ✅ |
| 8 | **E7** `e7_recordings.py`: are neighbouring samples near-copies? blocked split + one-person splits | ✅ |
| 9 | `get_bsl48.py` + **E8** `e8_second_dataset.py`: second dataset (BSL-Static-48), across datasets, sign forms | ✅ |
| 10 | **E9** `e9_improve.py` + `robust.py`: hand-frame coordinates, hand augmentation, pooled data, confidence | ✅ |
| 11 | **E10** `e10_budget.py`: more signers or more samples per signer? + regularisation check | ✅ |
| 12 | **E11** `e11_picked_words.py`: learning a new user's signs from the words they pick | ✅ |
| 13 | `benchmark.py`: signer-independent splits for both datasets → `benchmark/splits.json` | ✅ |
| 14 | `report.py` + `figures.py` + `paper/main.tex` (full draft, IEEE format) + `check_paper.py` passes | ✅ |
| 15 | Both improvements in the app: close words in the suggestions, learning from picked words ("Update my model"); paper updated | ✅ |
| 16 | `overleaf_zip.py`: paper packed for Overleaf → `research/paper_overleaf.zip` (see [Compile the paper](#compile-the-paper)) | ✅ |
| 17 | **You:** log in to Overleaf (Overleaf Workshop: Login with Cookies), upload the ZIP, compile with XeLaTeX, fill in affiliation/e-mail, rewrite in your own words, read the papers cited | ⏳ |

## Headline results (from `paper/generated/`, app model = MLP + shape features)

| Question | Answer |
|---|---|
| Random 80:20 split (as in the BdSL47 article) | 97.7% — our numbers match the article's (k-NN 95.6 vs 96.40, RF 96.7 vs 96.84, SVM 93.6 vs 93.65) |
| Same people, unseen stretch of each recording (blocked split) | 91.2% — neighbouring samples are near-copies (32% of nearest neighbours are the next/previous sample; 2% by chance) |
| Unseen people (leave-subjects-out) | **67.5% ± 11.5** (44–83% depending on the person); all classifiers lose 20–50 points vs. random split |
| Second dataset BSL-Static-48 (5 volunteers) | random split 99.5% vs. **88.9%** on an unseen volunteer; blocked split 99.3% |
| Across datasets | BdSL47 → BSL-Static-48 **68.4%**, the other way 31.9%. অ/য়, ও, ণ/ন are **formed differently** in the two datasets (shown without any classifier; holds with depth rescaled or removed) |
| More signers or more samples? | 1 → 9 signer pairs: **+15.2 points**; 5 → ~100 samples per sign: +1.5 points |
| Hand-frame coordinates, hand augmentation, pooled datasets | **do not close the gap** (BdSL47 67.9 vs 68.7, n.s.; pooled 67.7, p = 0.039) — reported honestly |
| Confidence on new signers | mean confidence 94.3% vs. 68.7% accuracy (ECE 25.6); the app's 0.6 threshold rejects only 4.1% |
| Shape features / mirroring | +2.2 points (p = 0.027); mirroring makes left-handed users work (36.9% → 68.4%) |
| Words, frequent, unseen signers (top-1 / top-5) | exact lookup 46.1 / 47.0 · app's look-alike score 53.1 / 55.1 · edit distance 71.8 / 89.3 · look-alike + edit distance 72.7 / 89.1 · user's own rates (upper bound) 87.2 / 94.7 · enrolment with 50 own samples per letter 78.1 (vs. 71.7) |
| Personalisation (explicit enrolment) | 66.6% → 73.4% with 5 own samples per sign (p = 0.002), 83.5% with 50 |
| **Learning from picked words (new method)** | no enrolment session: after 200 words letters **74.8 → 81.6%** (10/10 signers, p = 0.002), words **71.6 → 84.7%** top-1, 88.7 → 96.2% top-5; after 25 words already 78.4% |
| Speed | MediaPipe 22.6 ms per frame; classifier 1.0 ms (Python), 0.08 ms (JavaScript) |

**Honest summary for the paper:** random splits overstate accuracy (mostly because of seen people, partly
because of near-copy samples), on both datasets. Moving between datasets is harder still, partly because some
signs are made differently. More signers help far more than more samples; changes for hand geometry and pooling
the datasets do not. What helps is the user: dictionary matching rescues many words, and the samples of the words
a user picks from the suggestions personalise the model without any extra effort.

**Both app improvements from this study are now built** (paper, Section "The Application"):
(1) the suggestion list adds the closest words by edit distance (top-5 55% → 89% in the simulation;
`words.py` / `web/words.js`, tested to give the same list as the research decoder); (2) the app keeps the
letters of the words you pick and **"Update my model"** retrains on your computer with them counted 10 times
(words 71.6% → 84.7% after 200 words in the simulation; `personalize.py`, `web/learn.js`).

## Important finding about the dataset

The BdSL47 article says *10 signers*. But the keypoint folders name each subject with gender and age, and
the **alphabet and digit folders list different people under the same number** (e.g. alphabet subject 01 =
female, 24; digit subject 01 = female, 52). So the experiments treat all **20 folders as separate signers**,
and fold *i* holds out alphabet subject *i* **and** digit subject *i*. No folder is ever in both training and
test. The paper states this openly.

## How to reproduce

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt   # extra packages for research
.\.venv\Scripts\python.exe research\run_all.py                          # all experiments + tables + figures + check
```

Needs `data/bdsl47/` (run `python prepare_bdsl47.py --download` once); `run_all.py` downloads the
BSL-Static-48 landmarks (about 30 MB) itself. Runs on 6 parallel workers (`RESEARCH_JOBS=...` to change);
everything from scratch takes about 4.5 hours.

## Compile the paper

No LaTeX is installed on this PC, so the paper is compiled on Overleaf. Pack it first:

```powershell
.\.venv\Scripts\python.exe research/overleaf_zip.py    # -> research/paper_overleaf.zip (main.tex, refs.bib, tables, figures, Bangla font)
```

**With the Overleaf Workshop extension in VS Code** (installed):
1. Click the **Overleaf** icon in the left bar → **Add New Server** → `https://www.overleaf.com` → **Login to Server**
   → choose **Login with Cookies**. Get the cookie in a browser where you are logged in to Overleaf: F12 →
   *Network* → reload overleaf.com → click the request named `project` → *Request Headers* → copy the value of
   **Cookie** (looks like `overleaf_session2=...`). Keep this value private: it works like your password.
2. Right-click the server → **New Project** → **Upload Project** → pick `research/paper_overleaf.zip`.
3. Open the project, run **Set Compiler** (Ctrl+Shift+P, type "Overleaf: Set Compiler") → **XeLaTeX**
   (needed for the Bangla font), then **Compile Project** (Ctrl+Alt+B) and **View Compiled PDF** (Ctrl+Alt+V).

**Or in the browser:** overleaf.com → *New Project → Upload Project* → the ZIP → *Menu → Compiler → XeLaTeX* → Recompile.

Before submitting: fill in your affiliation and e-mail (top of `main.tex`, `[Affiliation --- fill in]`), and
rewrite the text in your own words.

## AI-use disclosure

The paper's acknowledgment states that an AI assistant (Claude, Anthropic) helped write code and the draft.
Keep it, and rewrite the text in your own words before submitting. See the conversation notes on IEEE/arXiv rules.
