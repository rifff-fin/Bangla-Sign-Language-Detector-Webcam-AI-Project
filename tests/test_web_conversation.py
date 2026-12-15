"""Conversation logic of the web app (web/composer.js, web/custom.js), run in Node."""
import json
import shutil
import subprocess

import numpy as np
import pytest

import hand_utils as hu
import words
from conftest import FIXTURES, ROOT

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None or not (ROOT / "web" / "model.json").exists(),
                                reason="needs Node.js and web/model.json (python export_web.py)")


def _photo_features(label):
    lm = hu.create_landmarker()
    img = hu.read_image(FIXTURES / f"sign_{label:02d}.png")
    hand = hu.detect_hand(lm, img)
    lm.close()
    return hu.to_features(hu.landmarks_to_array(hand), 640, 480).tolist()


def _run(tmp_path, body, data):
    web = (ROOT / "web").as_uri()
    script = tmp_path / "run.mjs"
    script.write_text(
        "import { readFileSync } from 'node:fs';\n"
        f"const {{ WordPredictor }} = await import('{web}/words.js');\n"
        f"const {{ Composer, HoldTrigger, NoHandTimer }} = await import('{web}/composer.js');\n"
        f"const {{ CustomSigns }} = await import('{web}/custom.js');\n"
        f"const {{ LearnedSamples, MAX_LEARNED }} = await import('{web}/learn.js');\n"
        f"const model = JSON.parse(readFileSync({json.dumps(str(ROOT / 'web' / 'model.json'))}, 'utf8'));\n"
        f"const wp = new WordPredictor(readFileSync({json.dumps(str(words.WORDS_FILE))}, 'utf8'));\n"
        f"const data = {json.dumps(data, ensure_ascii=False)};\n"
        f"const out = {{}};\n{body}\nconsole.log(JSON.stringify(out));\n", encoding="utf-8")
    res = subprocess.run([NODE, str(script)], capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_composer_spells_words_digits_and_phrases(tmp_path):
    out = _run(tmp_path, """
      const c = new Composer(wp, model.labels);
      [1, 31, 2].forEach((s) => c.addSign(s));                 // আ ম ই
      out.preview = c.preview(); out.sugg = c.suggestions(3);
      c.commitWord();
      [39, 42].forEach((s) => c.addSign(s));                   // ২ ৫
      out.afterDigits = c.text;
      [30, 1, 32, 7].forEach((s) => c.addSign(s));             // ব/ভ আ ল ও -> ভালো
      out.msg1 = c.message();
      c.backspace(); out.afterBack = c.message();
      c.addSign(7);
      c.addText("ধন্যবাদ");
      out.msg2 = c.message();
      c.commitWord('ছবি');                                       // pick a suggestion with nothing pending
      out.taken = c.take(); out.empty = c.message();
      const c2 = new Composer(wp, model.labels);
      [33, 33].forEach((s) => c2.addSign(s));                  // no exact word -> plain letters or best word
      out.raw = c2.preview();
    """, {})
    assert out["preview"] == "আমি" and out["sugg"][0] == "আমি"
    assert out["afterDigits"] == "আমি ২৫"
    assert out["msg1"] == "আমি ২৫ ভালো"
    assert out["afterBack"] == "আমি ২৫ ভাল" or out["afterBack"].startswith("আমি ২৫ ")
    assert out["msg2"] == "আমি ২৫ ভালো ধন্যবাদ"
    assert out["taken"] == "আমি ২৫ ভালো ধন্যবাদ ছবি" and out["empty"] == ""
    assert out["raw"]


def test_hold_and_no_hand_timers(tmp_path):
    out = _run(tmp_path, """
      const h = new HoldTrigger(1.0); const fired = [];
      for (let i = 0; i <= 30; i++) { const f = h.update(i < 25 ? 38 : null, i * 0.1); if (f !== null) fired.push([f, i]); }
      out.fired = fired;
      const t = new NoHandTimer(); const ev = [];
      for (let i = 0; i <= 60; i++) for (const e of t.update(i < 10, i * 0.1, { wordAfter: 1.2, sendAfter: 4 })) ev.push([e, i]);
      out.events = ev;
      const t2 = new NoHandTimer(); out.off = t2.update(false, 0, { wordAfter: 0 }).concat(t2.update(false, 9, { wordAfter: 0 }));
    """, {})
    assert out["fired"] == [[38, 10]]                       # once, after 1.0 s
    assert out["events"] == [["word", 22], ["send", 50]]     # hand gone at t=1.0 -> 2.2 s, 5.0 s
    assert out["off"] == []


def test_taught_sign_matches_only_its_shape(tmp_path):
    f26, f38 = _photo_features(26), _photo_features(38)
    rng = np.random.default_rng(0)
    noisy = [list(np.array(f26) + rng.normal(0, 0.01, 63)) for _ in range(5)]
    out = _run(tmp_path, """
      const cs = new CustomSigns(model.scaler, []);
      const i = cs.add(" ধন্যবাদ ");
      data.noisy.forEach((f) => cs.addSample(i, f));
      out.same = cs.match(data.f26); out.other = cs.match(data.f38);
      const saved = JSON.parse(JSON.stringify(cs));
      const again = new CustomSigns(model.scaler, saved);
      out.reloaded = again.match(data.f26);
      out.count = saved[0].samples.length;
      out.bad = new CustomSigns(model.scaler, [null, {text: 1}]).signs.length;
    """, {"noisy": noisy, "f26": f26, "f38": f38})
    assert out["same"]["text"] == "ধন্যবাদ" and out["same"]["distance"] < 2
    assert out["other"] is None
    assert out["reloaded"]["text"] == "ধন্যবাদ" and out["count"] == 5
    assert out["bad"] == 0


def test_picked_words_label_the_spelled_samples(tmp_path):
    out = _run(tmp_path, """
      const got = [];
      const f = (k) => Array.from({ length: 63 }, (_, i) => k + i / 1000);
      const c = new Composer(wp, model.labels, (list) => got.push(list));
      [1, 30, 2].forEach((s, i) => c.addSign(s, f(i)));         // আমি with ম read as ব/ভ
      out.sugg = c.suggestions(5);
      c.commitWord('আমি');                                      // user picks the word they meant
      out.first = got[0].map((x) => [x.label, x.features[0]]);
      [30, 1, 32].forEach((s, i) => c.addSign(s, f(i)));        // ভাল ...
      c.commitWord('ভালো');                                     // ... picked word has 4 signs: unclear, skip
      [1, 31, 2].forEach((s) => c.addSign(s));                  // no hand numbers known
      c.commitWord('আমি');
      [1, 31, 2, 7].forEach((s, i) => c.addSign(s, f(i)));
      c.backspace();                                            // undo keeps signs and samples together
      c.commitWord('আমি');
      out.afterBack = got.length === 2 ? got[1].map((x) => [x.label, x.features[0]]) : null;
      [1, 31, 2].forEach((s, i) => c.addSign(s, f(i)));
      c.commitWord();                                           // not picked (hand lowered): nothing learned
      out.calls = got.length;
      out.text = c.text;
    """, {})
    assert "আমি" in out["sugg"]
    assert out["first"] == [[1, 0], [31, 1], [2, 2]]           # true signs of আমি, in order
    assert out["afterBack"] == [[1, 0], [31, 1], [2, 2]]
    assert out["calls"] == 2
    assert out["text"].startswith("আমি ভালো আমি আমি")


def test_learned_samples_store(tmp_path):
    out = _run(tmp_path, """
      const f = Array.from({ length: 63 }, (_, i) => i / 7);
      const bad = [[1, 2, 3], [99, ...f], ["x", ...f], [5, ...f.slice(1), NaN], null];
      const s = new LearnedSamples([[4, ...f], ...bad]);
      out.kept = s.count;
      s.add([{ features: f, label: 9 }, { features: f, label: 9 }]);
      out.count = s.count; out.signs = s.signs; out.rounded = s.toJSON()[1][2];
      const small = new LearnedSamples([], 3);
      for (let i = 0; i < 5; i++) small.add([{ features: f, label: i }]);
      out.newest = small.toJSON().map((r) => r[0]);
      const again = new LearnedSamples(JSON.parse(JSON.stringify(s)));
      out.reloaded = again.count; out.max = MAX_LEARNED;
      s.clear(); out.cleared = s.count;
    """, {})
    assert out["kept"] == 1 and out["count"] == 3 and out["signs"] == 2
    assert out["rounded"] == round(1 / 7, 4)
    assert out["newest"] == [2, 3, 4]                          # oldest dropped first
    assert out["reloaded"] == 3 and out["cleared"] == 0 and out["max"] >= 1000
