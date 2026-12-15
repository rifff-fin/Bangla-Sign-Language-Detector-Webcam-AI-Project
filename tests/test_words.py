"""Word prediction: words.py and web/words.js must give the same answers."""
import json
import shutil
import subprocess

import pytest

import hand_utils as hu
import words
from conftest import ROOT

NODE = shutil.which("node")


@pytest.fixture(scope="module")
def wp():
    return words.WordPredictor()


def test_word_to_signs():
    assert words.word_to_signs("আমি") == (1, 31, 2)              # ি is spelled with the ই sign
    assert words.word_to_signs("ভালো") == (30, 1, 32, 7)         # ো -> ও sign
    assert words.word_to_signs("ক্ষমা") == (10, 31, 1)            # ক্ষ has its own sign
    assert words.word_to_signs("দুঃখিত") == (26, 3, 10, 2, 24)   # ঃ is not signed
    assert words.word_to_signs("নয়") == words.word_to_signs("নয়") == (23, 0)  # both ways of writing য়
    assert words.word_to_signs("abc") is None


def test_predictions(wp):
    assert wp.suggest(words.word_to_signs("আমি"))[0] == "আমি"
    assert wp.suggest(words.word_to_signs("ভালো"))[0] == "ভালো"
    assert "ধন্যবাদ" in wp.suggest(words.word_to_signs("ধন্যবাদ"))
    assert wp.best_exact((1, 31, 2)) == "আমি"
    assert "আমি" in wp.suggest((1, 31))                          # word not finished yet
    assert wp.suggest(()) == []


def test_close_words_when_a_sign_is_wrong_missing_or_extra(wp):
    ami = words.word_to_signs("আমি")                               # (1, 31, 2)
    assert wp.best_exact((1, 30, 2)) != "আমি"                      # ম read as ব/ভ: no exact match ...
    assert "আমি" in wp.suggest((1, 30, 2))                         # ... but it is suggested
    assert "আমি" in wp.suggest((1, 2))                             # a sign missed
    assert "আমি" in wp.suggest((1, 31, 31, 2))                     # a sign added (held twice)
    assert wp.suggest(ami)[0] == "আমি"                             # exact words still come first
    assert len(wp.suggest((1, 30, 2))) == 5 and len(set(wp.suggest((1, 30, 2)))) == 5


def test_edit_distance_and_closest(wp):
    assert words.edit_distance((1, 31, 2), (1, 31, 2)) == 0
    assert words.edit_distance((1, 30, 2), (1, 31, 2)) == 1
    assert words.edit_distance((1, 2), (1, 31, 2)) == 1
    assert words.edit_distance((), (1, 2)) == 2
    close = wp.closest((1, 30, 2), k=10)
    d = [words.edit_distance((1, 30, 2), words.word_to_signs(w)) for w in close]
    assert d == sorted(d)                                           # closest first
    brute = sorted((words.edit_distance((1, 30, 2), s), i) for i, (s, _, _) in enumerate(wp.entries))
    assert close == [wp.entries[i][1] for _, i in brute[:10]]      # same as checking every word
    assert "আমি" not in wp.closest((1, 30, 2), k=10, skip={"আমি"})


# typed ত (24) is really শ/ষ/স (33) 35% of the time; typed শ is almost always right
ALIKES = {"24": {"24": 0.6, "33": 0.35}, "33": {"33": 0.9, "24": 0.1}}


def test_look_alikes_let_a_common_word_win():
    plain = words.WordPredictor()
    smart = words.WordPredictor(look_alikes=ALIKES)
    she = words.word_to_signs("সে")                    # (33, 5): "he/she", very common
    typed = (24, 5)                                    # the camera read the স sign as ত
    assert plain.best_exact(typed) != "সে"
    assert smart.best_exact(typed) == "সে"             # common word with a look-alike wins
    assert smart.best_exact(she) == plain.best_exact(she)
    assert smart.best_exact(words.word_to_signs("তোকে")) == "তোকে"   # real ত words still win
    assert "সে" in smart.suggest(typed) and smart.suggest(()) == []
    assert smart.best_exact((1, 31, 2)) == "আমি"      # signs without look-alikes: unchanged


def test_raw_text():
    assert words.raw_text((33, 1), hu.load_labels()) == "শআ"


@pytest.mark.skipif(NODE is None, reason="Node.js not installed")
@pytest.mark.parametrize("alikes", [{}, ALIKES])
def test_js_words_match_python(alikes, tmp_path):
    wp = words.WordPredictor(look_alikes=alikes)
    queries = [list(words.word_to_signs(w)) for w in ("আমি", "ভালো", "কেমন", "পানি", "সাহায্য", "দুঃখিত", "সে", "তোকে")]
    queries += [[1], [33], [24], [1, 31], [30, 1], [24, 5], [24, 7, 9], [99]]
    queries += [[1, 30, 2], [1, 2], [1, 31, 31, 2], [30, 1, 32], [33, 33], [27, 23, 16, 30, 1]]   # errors
    script = tmp_path / "check.mjs"
    web = (ROOT / "web" / "words.js").as_uri()
    script.write_text(
        "import { readFileSync } from 'node:fs';\n"
        f"const m = await import('{web}');\n"
        f"const wp = new m.WordPredictor(readFileSync({json.dumps(str(words.WORDS_FILE))}, 'utf8'), {json.dumps(alikes)});\n"
        f"const qs = {json.dumps(queries)};\n"
        "const tests = ['আমি','ভালো','ক্ষমা','দুঃখিত','নয়','abc'];\n"
        "console.log(JSON.stringify({n: wp.entries.length, sugg: qs.map(q => wp.suggest(q)),"
        " best: qs.map(q => wp.bestExact(q)), signs: tests.map(t => m.wordToSigns(t))}));\n",
        encoding="utf-8")
    out = json.loads(subprocess.run([NODE, str(script)], capture_output=True, text=True,
                                    encoding="utf-8", check=True).stdout)
    assert out["n"] == len(wp.entries)
    assert out["sugg"] == [wp.suggest(q) for q in queries]
    assert out["best"] == [wp.best_exact(q) for q in queries]
    expect = [words.word_to_signs(t) for t in ("আমি", "ভালো", "ক্ষমা", "দুঃখিত", "নয়", "abc")]
    assert out["signs"] == [list(s) if s else None for s in expect]
