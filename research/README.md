# 🔬 Research: from app to paper — status

_Started 2026-12-14. Goal: a solo-authored paper by Abdullah Al Rifat, built on this project._

**Rule for the whole folder:** the paper only contains numbers that the scripts here measured.
Each experiment writes `results/<name>.json`; `report.py` turns those into LaTeX macros and tables in
`paper/generated/`; `figures.py` draws `paper/figures/`. Nobody types a result number into the paper by hand.

## Step-by-step status

| Step | What | Status |
|---|---|---|
| 0 | Verify the facts and references (BdSL47 article read via Europe PMC; others via Crossref/arXiv) | ✅ |
| 1 | `common.py`: read the original BdSL47 CSVs (47,000 samples, 20 subject folders) | ✅ |
| 2 | **E1** `e1_protocols.py`: random 80:20 split vs. unseen signers, 6 classifiers × 2 feature types | ✅ |
| 3 | **E2** `e2_ablation.py`: shape features and mirroring (incl. simulated left-handed signers) | ✅ |
| 4 | **E3** `e3_confusions.py`: confusion matrix; same-person vs. new-person tests for look-alike pairs | ✅ |
| 5 | **E4** `e4_words.py`: letters → words for unseen signers (exact / edit distance / look-alike decoding) | ✅ |
| 6 | **E5** `e5_personal.py`: how many own samples a new signer needs | ✅ |
| 7 | **E6** `e6_speed.py`: speed and size (MediaPipe, Python, JavaScript) | ✅ |
| 8 | **E7** `e7_recordings.py`: are neighbouring samples near-copies? blocked split + one-person splits | ✅ |
| 9 | `report.py` + `figures.py`: LaTeX numbers, tables, figures | ✅ |
| 10 | `paper/main.tex`: full draft (IEEE conference format) + `check_paper.py` passes | ✅ |
| 11 | **You:** compile on Overleaf, fill in affiliation/e-mail, rewrite in your own words, read the papers cited | ⏳ |

## Headline results (from `paper/generated/`, app model = MLP + shape features)

| Question | Answer |
|---|---|
| Random 80:20 split (as in the BdSL47 article) | 97.7% — our numbers match the article's (k-NN 95.6 vs 96.40, RF 96.7 vs 96.84, SVM 93.6 vs 93.65) |
| Same people, unseen stretch of each recording (blocked split) | 91.2% — neighbouring samples are near-copies (32% of nearest neighbours are the next/previous sample; 2% by chance) |
| Unseen people (leave-subjects-out) | **67.5% ± 11.5** (44–83% depending on the person); all 6 classifiers lose 20–50 points vs. random split |
| Shape features / mirroring | +2.2 points (p = 0.027); mirroring makes left-handed users work (36.9% → 68.4%) |
| Words, frequent, unseen signers (top-1 / top-5) | exact lookup 46.1 / 47.0 · app's look-alike score 53.1 / 55.1 · edit distance 71.8 / 89.3 · look-alike + edit distance 72.7 / 89.1 · user's own rates (upper bound) 87.2 / 94.7 |
| Personalisation | 66.6% → 73.4% with 5 own samples per sign (p = 0.002), 83.5% with 50 |
| Speed | MediaPipe 22.6 ms per frame; classifier 1.0 ms (Python), 0.08 ms (JavaScript) |

**Honest summary for the paper:** random splits overstate accuracy (mostly because of seen people, partly
because of near-copy samples). Dictionary matching is what rescues words; confusion rates from *another* signer
add little over plain edit distance, but the user's *own* rates would add a lot — the natural next step.

**Possible app improvement this suggests:** the app's suggestion list does not yet use edit distance
(top-5 55% vs. 89% in the simulation). Adding close words to the *suggestions* is safe; automatically
replacing the typed letters would also change names, so the app keeps the letters when no word fits.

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

Needs `data/bdsl47/` (run `python prepare_bdsl47.py --download` once). Runs on 6 parallel workers
(`RESEARCH_JOBS=...` to change).

## Compile the paper

No LaTeX is installed on this PC. Use **Overleaf**: upload the `research/paper/` folder, set
*Menu → Compiler → XeLaTeX* (needed for the Bangla font), and compile `main.tex`.

## AI-use disclosure

The paper's acknowledgment states that an AI assistant (Claude, Anthropic) helped write code and the draft.
Keep it, and rewrite the text in your own words before submitting. See the conversation notes on IEEE/arXiv rules.
