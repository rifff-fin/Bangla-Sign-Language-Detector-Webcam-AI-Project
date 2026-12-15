# ✅ Project status — Bangla Sign Language Detector

_Last updated: 2026-12-15. Built and tested step by step from [README.md](README.md)._

## Short answer

> 🔬 **Research paper:** the study built on this project (experiments, results, LaTeX draft) is in
> [research/](research/). Its own status file is [research/README.md](research/README.md).

**The build is done.** Every step in the README that a computer can do is built and tested. A
trained model for all 47 signs is already in `models/`, so `python app.py` works now.

**For conversations, double-click `start.bat`** (or run `python start.py`). It opens the conversation app
in your browser. You sign letters, the app guesses the whole word, you send it, and the other person
speaks or types back. You can also teach it your own one-hand sign for a whole word. Details: [Conversation mode](#conversation-mode-added-after-your-request-not-good-for-full-conversation).

**One thing only you can do:** record **your own hand** with the webcam (Step 2), then train again.
The current model learned from the people in the BdSL47 dataset. On a new person it is right
about **68–72%** of the time. Recording yourself is the README's main path, and it should make the
app much more accurate for your hand.

---

## Step-by-step checklist

| Step | What | Status | How it was checked |
|---|---|---|---|
| 0 | Setup: `.venv` (Python 3.12), packages, hand model, Bangla font, `labels.json`, `.gitignore` | ✅ Done | `mediapipe 1.4.0` imports; model + font files present |
| 1 | `hand_utils.py` (hand points, features, drawing, Bangla text) | ✅ Done | 8 tests, incl. real hand detection on 47 sign photos |
| 2 | `collect_data.py` (record your signs) | ✅ Done · 🟡 **you started**: sign ১ recorded (300 samples, 2 sittings) | 3 tests with a fake webcam; your real recordings trained in |
| 3 | `train.py` (train + honest test) | ✅ Done | 6 tests; real training run below |
| 4 | `app.py` (live detector + word builder) | ✅ Done | 8 tests, incl. a full run with a fake webcam that types "১" |
| 5 | `prepare_bdsl47.py` (BdSL47 dataset) | ✅ Done | 47,000 samples, all 47 signs, 20 signer folders |
| 6 | All 37 letters in `labels.json` | ✅ Done | Order checked against Table 2 of the BdSL47 paper |
| 7 | Level 4 → **web version** (`web/`) | ✅ Done | JS gives the same numbers as Python (Node test); page tested in Chrome with a fake camera |

| Level | Status |
|---|---|
| Level 1 — 5 digits (১–৫) | ✅ The model knows them (from BdSL47). ⏳ Your own recordings still to do. |
| Level 2 — 10 digits + word builder | ✅ Done (`python app.py --digits-only` for numbers) |
| Level 3 — 37 letters + BdSL47 | ✅ Done |
| Level 4 — web version | ✅ Done |

Tests: **45 passed** — run `.\.venv\Scripts\python.exe -m pytest tests`

### Conversation mode (added after your request: "not good for full conversation")

| Part | Status |
|---|---|
| Word prediction (like T9): letters you sign → real Bangla words with correct কার (`words.py`, `web/words.js`, 30,000 words) | ✅ Done, 4 tests (Python = JS) |
| Conversation screen in the web app: your message, word suggestions, chat, Send, Speak, Listen, quick phrases | ✅ Done, tested in Chrome |
| Teach your own word signs ("My signs") | ✅ Done, tested in Chrome |
| One-command start (`start.bat` / `python start.py`) | ✅ Done, tested |
| Close words in the suggestions (a letter misread, missing or extra still finds the word) | ✅ Done, 2 tests (Python = JS) |
| "Learn from my words": the app keeps the letters of the words you pick; "Update my model" retrains on your computer (`personalize.py`) | ✅ Done, 5 tests, tested end to end in a browser |

**What was tested in Chrome** (fake camera that shows the sign photos, real page, real models):
spelled আ + ম + ই → the message box shows **আমি** (suggestions: আমি, আমিও, আমিই…) → lowered the hand →
word finished → tapped the phrase **ধন্যবাদ** → Enter → chat bubble "আমি ধন্যবাদ" → the other person typed
"আমিও ভালো আছি" → their bubble appeared. Then taught a sign for **হ্যালো** (79 examples in 2 s); showing
that hand shape typed "হ্যালো". No console errors. The phone-size layout (390 px wide) has no sideways scrolling.

How it works:

- **Word guessing.** Many letters share one sign (ব/ভ, শ/ষ/স…), and vowel signs (ই, উ…) must become কার
  (ি, ু…) inside a word. The app keeps the signs of the current word and looks them up in 30,000 common
  Bangla words, most common first. ব + আ + ল + ও → **ভালো**. If no word fits, it shows the letters as signed.
- **Look-alike letters (e.g. ত and শ/ষ/স).** Some signs are fists that differ only in hidden finger
  positions, so the hand points look almost the same. Even a model trained on the same person's own hand tells ত
  from শ only ~73% of the time. So `train.py` measures how often each typed letter was really another one
  (on people it never saw), e.g. **typed ত = really শ/ষ/স 40%**. The word guesser uses this: a common word with a
  look-alike letter can still win (typed ত + এ → **সে**). Tested by spelling 1,500 common words with the real
  signs of people the model never saw: **words right 60% → 74%** (and 12% → 17% for a very hard signer).
- **Close words.** If a letter was misread, missed or signed twice, the suggestions also show the closest
  dictionary words (fewest letters different, most common first). In the research simulation this puts the
  right word in the top 5 for **89%** of common words, up from 55%.
- **Learn from my words.** When you tap a suggestion, the app knows which letters you meant, so it keeps the hand
  shapes of that word with the right letter names (only in this browser). After 25 words or more, press
  **Update my model** (card "Learn from my words"): `start.py` retrains the model on this computer with your
  letters counted 10 times (a few minutes; you can keep using the app), and the app switches to it. "Use my
  personal model" switches back and forth; **Forget** deletes your letters and the personal model. In the research
  simulation, 200 picked words raised word accuracy for a new person from **72% to 85%**.
- **Finishing a word.** Lower your hand for about 1 second, or press **Space** / "Next word", or tap a suggestion
  (keys **1–5**). Optional: send automatically when the hand is down for a few seconds (Settings).
- **Speak / Listen.** "Speak" reads your message aloud. "Listen" types what the other person says
  (Bangla speech-to-text, needs Chrome or Edge and internet). They can also type in the box.
- **Quick phrases** (greetings, questions, answers, needs) are one tap. You can add your own.
- **My signs.** Write a word, press Record, hold any one-hand shape still for 2 s. The app compares the live hand
  with your examples. On the BdSL47 data the default strictness (5) catches ~72% of the frames of the taught
  shape and wrongly matches under 1% of other signs. After recording, lower your hand once before using the new sign.
- The camera picture stays on your computer. Only Listen (and some voices) use the browser's online speech service.
- Settings, chat, phrases and your signs are kept in the browser (this computer only).

---

## Results (real numbers)

**Accuracy on people the model never saw** (the honest number):

| Test | Result |
|---|---|
| 4 BdSL47 signers kept out of training (`python train.py`) | **72.1%** (9,400 samples) → **73.1%** with your ১ recordings added |
| Your own hand, sign ১, 2nd sitting (never seen in training) | **100%** (100 samples) |
| 5-fold test, each time 4 signers kept out | **68.0%** average |
| Same 5-fold test with only the README's 63 numbers | 64.4% (MLP) · 56.4% (Random Forest) |

The BdSL47 paper reports ~97%, but that is a random split, so the same people appear in training and
test. On a **new** person it is ~70%. This is why recording your own hand (Step 2) matters.

- Best signs: ৯, ছ, ফ, প, ব/ভ, ৪, ৫, আ (90–100%). Hardest: ঞ, শ/ষ/স, উ/ঊ, ক (under 35%).
- Most common mix-ups: ঞ→০, শ/ষ/স→ত, ঁ→থ, ড→৮, ৭→ল. Digits and letters that look alike get confused (the paper says the same).
- **47 example photos** through the whole pipeline (`python check_photos.py`): **42/47** right.
  With `--digits-only`: all **10/10** digit photos right.
- **Web version in Chrome** (fake camera showing the 47 photos): **40/47** right, almost the same misses as Python.
  The JS code gives exactly the same numbers as Python (Node test), and JS MediaPipe gives exactly the same hand points as Python on the same image.
- Model size 1.5 MB, ~0.4 ms per prediction. Model choice test: Random Forest (300 trees) = 80 MB and 19 ms.
- You tried it live: it detects letters and 0–9 ✅.

---

## Things I changed from the README (and why)

1. **Your folder name broke MediaPipe.** The "—" in `Bangla Sign Language Detector (BdSL) — Webcam AI Project`
   is a non-English character. MediaPipe's C++ code and `cv2.imread` cannot open such paths on Windows
   (`FileNotFoundError`). Fix: the model is loaded as bytes, images with `hu.read_image()`. The README code would have crashed here.
2. **BdSL47 download.** The Mendeley page blocks scripts. I took the same CSV files from the authors' public
   Kaggle copy (`rayeed045/bangla-sign-language-dataset-csv-files`) and checked the format against
   the authors' code and the paper: `x00, y00, z00 … x20, y20, z20, Label`, letters 0–36, digits 37–46.
   The zip is kept at `data/bdsl47_csv_files.zip`.
3. **The letter order (labels 0–36)** comes from Table 2 of the paper. Some signs stand for more than
   one letter (e.g. `0 = অ/য়`, `4 = র/ঋ/ড়/ঢ়`, `33 = শ/ষ/স`). The app shows all of them and **types the first one**.
4. **Default model = small neural network (MLP)**, not Random Forest: on new people it scored higher, and it is
   0.6 MB instead of ~80 MB and ~50× faster per frame. `python train.py --model rf` still works.
5. **Extra hand-shape numbers** (`hu.shape_features`): finger-joint bends, finger spread, fingertip
   distances and hand direction, all computed from the same 63 numbers, so the CSV format is unchanged.
   On new people this raised accuracy from 64.4% to 67.2% (same network, 5-fold test), better in every fold.
6. **`train.py` works without your data**: it trains on BdSL47 only and tests on 4 signers it never saw.
   New options: `--signs digits|letters|all`, `--just-my-signs`. It also writes `models/train_report.json`.
   **Changed after your first recording:** the README version trains only on the signs you recorded. You recorded
   only ১, so the model knew 1 sign and saw ১ everywhere (and the web export failed). Now `python train.py` always
   keeps all 47 signs and adds your recordings. It refuses to save a 1-sign model, and it reports two scores:
   on your hand and on new people. The old behaviour is `--just-my-signs`.
7. **Bangla text in the OpenCV window**: the Noto font has no `/` or `0-9`, so those showed as □. Now Bangla
   parts use the Bangla font and the rest a Latin font. য় ড় ঢ় are drawn in their one-letter form so the dot sits right.
8. **MediaPipe finds the hand fresh in every frame** (not "tracking" mode). BdSL47 was made that way, and it scored
   42/47 vs 39/47 on the photos. It is about 2× slower; `python app.py --tracking` uses the faster mode.
9. **Web version mirrors the picture before MediaPipe**, exactly like the Python app. Mirroring the points afterwards
   gives different depth values and wrong letters (found and fixed in the browser test).
10. **Small extras:** example photo of the sign in the corner of `collect_data.py`; `app.py --digits-only` and `--hold`;
   `check_photos.py` (runs the 47 example photos through the whole pipeline, no webcam needed);
   `.vscode/settings.json` points VS Code at `.venv`.

---

## How to use it

```powershell
.\.venv\Scripts\Activate.ps1

python app.py                      # live detector (all 47 signs)
python app.py --digits-only        # only ০–৯, better for typing numbers

# make it learn YOUR hand (recommended):
python collect_data.py --label 38 --samples 200 --session s1     # repeat for each sign you want
python collect_data.py --label 38 --samples 100 --session s2     # 2nd sitting = honest test
python train.py                    # all 47 signs + your recordings
python train.py --just-my-signs    # ...or only the signs you recorded (Level 1 practice)

# conversation app (web) — trains/exports if needed, then opens the browser
python start.py                    # or double-click start.bat
python start.py --no-browser --port 8000
```

In the app: **Start camera** → hold a sign ~1 s to add it → lower your hand to finish the word →
**Send** (or Enter). Keys: Space = next word, Enter = send, Backspace = undo, Esc = clear, 1–5 = pick a suggestion.


---

## Not done / honest limits

- 🟡 **Your own recordings (Step 2)** — sign ১ is done (300 samples). Record the signs you use most the same way, then run `python train.py` again. It keeps all 47 signs every time.
- ✅ **Live test with a real hand** — you confirmed it detects letters and 0–9.
- ❌ **Moving word signs from a dataset (BdSLW60)**: 2.5–25 GB, needs a Kaggle login, NonCommercial-NoDerivatives
  licence, hours of processing, and its authors reach only ~75%. Not used. Instead: word prediction + your own word signs.
- ⏳ **Demo video** (README "Demo + CV tips") — needs you.
- In the **OpenCV window**, joined letters still look broken (e.g. `ক্ষ` shows as `ক্‌ষ`). Pillow on Windows
  has no Bangla text shaping. Typed signs are single letters, so typing is fine. The **web version shows them correctly**.
- **Speak** needs a Bangla voice. Microsoft Edge has one built in; in Chrome it depends on your system.
  Without one, the browser may read with a wrong voice. **Listen** needs Chrome or Edge and internet.
- **This is not full sign-language translation.** Real BdSL uses moving two-hand signs, face and body. This app
  reads one-hand still signs (letters, digits and the word signs you teach it) and guesses words from letters.
  Full sentence-level BdSL recognition needs a large video dataset and is research work.
- Signs that look alike get confused (the paper mentions ৬ vs দ). Use `--digits-only` when typing numbers.

## Files

| File | Job |
|---|---|
| `hand_utils.py` | shared helpers (camera, MediaPipe, features, Bangla drawing) |
| `collect_data.py` | record your signs → `data/my_samples.csv` |
| `prepare_bdsl47.py` | BdSL47 CSVs → `data/bdsl47_features.csv` |
| `train.py` | train + honest test → `models/bdsl_model.joblib`, `models/train_report.json` |
| `app.py` | live detector + word builder |
| `check_photos.py` | quick pipeline check on 47 example photos |
| `export_web.py` | model → `web/model.json` for the browser |
| `start.py`, `start.bat` | one-command start: prepare model if needed, serve `web/`, open the browser; also retrains your personal model on request |
| `personalize.py` | personal model: retrain with the letters of the words you picked → `web/personal_model.json` |
| `web/` | conversation app: `index.html`, `main.js` (page), `bdsl.js` (model), `composer.js` (message + timers), `custom.js` (your signs), `learn.js` (letters from picked words), `phrases.js`, `words.js` |
| `labels.json` | sign id → Bangla letter(s), all 47 |
| `assets/signs/` | example photo of every sign (BdSL47 paper, Table 2, CC BY 4.0) |
| `docs/sign_chart_*.png` | the full sign chart pages from the paper |
| `words.py`, `web/words.js`, `assets/words_bn.txt` | word prediction (30,000 Bangla words from film subtitles; FrequencyWords word list, CC BY-SA 4.0) |
| `tests/` | 38 automated tests (fake webcam, Node checks of the web code) |

**Dataset citation:** Rayeed, S.M., Tuba, S.T., Mahmud, H., et al. (2023). *BdSL47: A complete depth-based Bangla sign
alphabet and digit dataset.* Data in Brief 51, 109799. Data: Mendeley Data, doi: 10.17632/pbb3w3f92y.3 (CC BY 4.0).
