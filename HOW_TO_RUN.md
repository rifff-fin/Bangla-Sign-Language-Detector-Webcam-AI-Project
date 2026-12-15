# ▶️ How to run — all commands

Every command for this project, in one place. Run them in **PowerShell** inside the project folder.

---

## 1. The easy way (conversation app)

Double-click **`start.bat`**. That's all.

- **First time:** it creates `.venv` and installs the packages (a few minutes).
- **First time on a new computer:** it also downloads the BdSL47 data and trains the model (a few more minutes).
  The `data/` and `models/` folders are not on GitHub, so a fresh copy needs this once.
- It then opens the app in your browser. Keep the black window open while you use it. Close it, or press
  **Ctrl+C** in it, to stop.

Same thing from PowerShell:

```powershell
.\.venv\Scripts\python.exe start.py                     # opens the browser by itself
.\.venv\Scripts\python.exe start.py --port 8000         # choose the port (default 8000; if busy, the next free one)
.\.venv\Scripts\python.exe start.py --no-browser        # only start the server, open the link yourself
```

### Using the app

1. Press **Start camera** and allow the webcam.
2. Show a sign and **hold it ~1 second**. The letter is added to your message.
3. **Lower your hand** to finish the word. The app picks the most likely Bangla word.
   Or tap one of the word suggestions.
4. Press **Send** (or Enter). Your message goes into the chat. Press 🔊 to read it aloud.
5. The other person answers with **Listen** (speaks Bangla) or types in their box.

| Key | Does |
|---|---|
| Space | finish the word / next word |
| Enter | send the message |
| Backspace | undo the last letter |
| Esc | clear the message |
| 1 – 5 | pick a word suggestion |

- **Quick phrases**: one tap adds a whole phrase. "Add" saves your own.
- **My signs**: type a word, press **Record**, hold any one-hand shape still for 2 s, then lower your hand.
  From now on that shape types the whole word.
- **Learn from my words**: every word you tap in the suggestions teaches the app how *you* sign its letters
  (kept in this browser only). After 25 words or more, press **Update my model**. It retrains on this computer
  (a few minutes, only with `start.bat` / `start.py`) and then uses your personal model. Untick
  "Use my personal model" to go back; **Forget** deletes your letters and the personal model.
- **Settings**: hold time, how sure the app must be, auto-send, text size, voice, digits only.

> Best browser: **Microsoft Edge** (it has a Bangla voice built in). **Listen** needs Chrome or Edge and internet.

---

## 2. First-time setup by hand (only if `start.bat` does not work)

You need **Python 3.12** (this project was built with 3.12.10).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt        # app only
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt    # app + tests
```

**Shorter commands:** activate the venv once per PowerShell window. After that, `python` means the
project's Python, and you can drop the `.\.venv\Scripts\` part from every command below.

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell says *"running scripts is disabled"*, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The commands below assume the venv is active.

---

## 3. Live detector window (Python + OpenCV)

The original desktop app. It shows the camera with the detected letter and types it after you hold it.

```powershell
python app.py                     # all 47 signs (letters + digits)
python app.py --digits-only       # only ০–৯ (better when typing numbers)
python app.py --hold 1.5          # hold a sign 1.5 s to type it (default 1.0)
python app.py --min-conf 0.4      # accept less sure guesses (use if signs never show; default 0.6)
python app.py --camera 1          # use a second webcam (default 0)
python app.py --tracking          # faster hand finding, a bit less accurate
```

Keys in the window: **Space** = space · **Backspace** = delete · **c** = clear all · **q** or **Esc** = quit.
When you quit, the typed text is printed in the terminal.

---

## 4. Teach it YOUR hand (most accurate)

The model learned from the people in the BdSL47 dataset. On a new person it is right ~70% of the time.
Recording your own hand makes it better for you.

**a) Record samples for a sign.** `--label` is the sign number from the table below.

```powershell
python collect_data.py --label 38 --samples 200 --session s1     # sign ১, first sitting
python collect_data.py --label 38 --samples 100 --session s2     # later, second sitting (used as the honest test)
```

In the window: **Space** = start/pause recording · **q** or **Esc** = stop and save.
The example photo of the sign is shown in the top-right corner. Samples are added to `data/my_samples.csv`.
Tip: move your hand a little (closer, farther, slightly turned) while recording.

**b) Train again.**

```powershell
python train.py                   # all 47 signs (BdSL47) + your recordings  ← use this
python train.py --just-my-signs   # only the signs you recorded (README Level 1 practice)
python train.py --only-mine       # only your recordings, no BdSL47
python train.py --signs digits    # only digits   (also: letters, all)
python train.py --model rf        # Random Forest instead of the default small neural network (mlp)
python train.py --test-session s2 # choose which of your sittings is kept for testing
```

It prints the accuracy on data it did not train on, **on your hand** (your last sitting) and **on new
people** (4 BdSL47 signers it never saw), and saves `models/bdsl_model.joblib` and `models/train_report.json`.
It refuses to save a model that knows only 1 sign; your old model stays.

You can record signs one by one over time. Every `python train.py` keeps all 47 signs and adds everything
you recorded so far.

**c) Use it.** `python app.py` uses the new model right away. The conversation app (`start.py`) copies the
new model into `web/` by itself the next time it starts.

### Sign numbers (`--label`)

| # | Sign | # | Sign | # | Sign | # | Sign | # | Sign |
|---|---|---|---|---|---|---|---|---|---|
| 0 | অ/য় | 10 | খ/ক্ষ | 20 | ঠ | 30 | ব/ভ | 40 | ৩ |
| 1 | আ | 11 | গ | 21 | ড | 31 | ম | 41 | ৪ |
| 2 | ই/ঈ | 12 | ঘ | 22 | ঢ | 32 | ল | 42 | ৫ |
| 3 | উ/ঊ | 13 | ঙ | 23 | ণ/ন | 33 | শ/ষ/স | 43 | ৬ |
| 4 | র/ঋ/ড়/ঢ় | 14 | চ | 24 | ত | 34 | হ | 44 | ৭ |
| 5 | এ | 15 | ছ | 25 | থ | 35 | ং | 45 | ৮ |
| 6 | ঐ | 16 | জ/য | 26 | দ | 36 | ঁ | 46 | ৯ |
| 7 | ও | 17 | ঝ | 27 | ধ | 37 | ০ | | |
| 8 | ঔ | 18 | ঞ | 28 | প | 38 | ১ | | |
| 9 | ক | 19 | ট | 29 | ফ | 39 | ২ | | |

Photos of every sign: `assets/signs/sign_00.png` … `sign_46.png`, or "Learn the signs" in the web app.

---

## 5. Other commands

```powershell
# BdSL47 dataset → data/bdsl47_features.csv (start.py does this by itself if it is missing)
python prepare_bdsl47.py --download            # download + convert
python prepare_bdsl47.py --src data/bdsl47     # convert a copy you unzipped yourself

# copy the trained model to the web app (start.py does this by itself when the model is newer)
python export_web.py

# check the whole pipeline on the 47 example photos, no webcam needed (expect 42/47)
python check_photos.py

# word guessing demo (letters → Bangla words)
python words.py --demo

# personal model by hand (the app's "Update my model" does the same)
python personalize.py samples.json     # samples.json = [[sign id, 63 numbers], ...]
python personalize.py --forget         # delete the personal model

# run all automated tests (expect 45 passed; needs requirements-dev.txt; web tests are skipped without Node.js)
python -m pytest tests
```

---

## 6. Research (the paper)

Everything for the paper is in [research/](research/). The status of each step is in
[research/README.md](research/README.md). Every number in the paper comes from these scripts.

```powershell
python -m pip install -r requirements-research.txt   # once: adds matplotlib, rapidfuzz, scipy
python research/run_all.py                           # all experiments + tables + figures + paper check
                                                     # (about 4.5 hours; skips experiments already done)
python research/run_all.py --force                   # recompute everything from scratch

# one step at a time
python research/e1_protocols.py      # random split vs. unseen signers
python research/e2_ablation.py       # shape features, mirroring, left-handed test
python research/e3_confusions.py     # confused signs; same person vs. new person (needs E1)
python research/e4_words.py          # letters -> words for unseen signers
python research/e5_personal.py       # how many own samples help
python research/e6_speed.py          # speed and size
python research/e7_recordings.py     # near-copy samples: blocked split, one-person splits
python research/get_bsl48.py         # once: second dataset (BSL-Static-48 landmarks, ~30 MB)
python research/e8_second_dataset.py # same tests on BSL-Static-48 + across the two datasets
python research/e9_improve.py        # hand frame, augmentation, both datasets; confidence on new signers
python research/e10_budget.py        # more signers or more samples? + regularization check
python research/e11_picked_words.py  # learning a new user's signs from the words they pick
python research/benchmark.py         # signer-independent splits for both datasets (research/benchmark/)
python research/report.py            # results -> LaTeX numbers and tables (research/paper/generated/)
python research/figures.py           # results -> figures (research/paper/figures/)
python research/check_paper.py       # every number, reference and citation in the paper is defined
```

Needs the BdSL47 files in `data/bdsl47/` (`python prepare_bdsl47.py --download` once).
Results go to `research/results/*.json`.

**Compile the paper:** no LaTeX is installed on this PC. Run `python research/overleaf_zip.py`, then upload
`research/paper_overleaf.zip` to [Overleaf](https://www.overleaf.com) (*New Project → Upload Project*, or with the
Overleaf Workshop extension in VS Code), set the compiler to **XeLaTeX** (needed for the Bangla font), and compile.
Step-by-step for the extension: [research/README.md](research/README.md#compile-the-paper).

---

## 7. If something goes wrong

| Problem | Fix |
|---|---|
| Camera does not open | Close other apps that use the webcam (Zoom, Teams, Camera). Try `--camera 1`. In the browser, allow the camera (lock icon next to the address). |
| Signs never show / "hold still" all the time | Light on your hand, plain background, whole hand in view. Lower the confidence: `--min-conf 0.4` or Settings in the web app. |
| Wrong letters for your hand | Record your own samples (section 4). |
| ত and শ/ষ/স (or other fist signs) get mixed up | Normal: they look almost the same to the hand tracker. Keep spelling the whole word: the word guesser knows these look-alikes and picks the real word. Or tap the right word in the suggestions. |
| Numbers and letters get mixed up | `python app.py --digits-only`, or "Digits only" in the web app settings. |
| Speak is silent or the voice is wrong | Use Microsoft Edge, or install a Bangla voice in Windows (Settings → Time & language → Speech). |
| Listen does nothing | Use Chrome or Edge, allow the microphone, check the internet. |
| `start.bat` closes at once | Run `.\.venv\Scripts\python.exe start.py` in PowerShell to see the error. |
| Page stays on "Loading…" or says "Could not load" | Start it with `start.bat` / `start.py`. Opening `web/index.html` by double-click does not work. |
| `research/...py` says "No module named rapidfuzz" (or matplotlib) | `python -m pip install -r requirements-research.txt` |
| Paper does not compile on Overleaf (font error) | Set the compiler to **XeLaTeX**. Upload `research/paper_overleaf.zip` (it includes the `fonts/` folder). |

More details and test results: [PROJECT_STATUS.md](PROJECT_STATUS.md).
