// Builds a message from signs: letters -> word prediction, digits -> numbers, whole words/phrases.
// No browser APIs here, so Node can test it (tests/test_web_conversation.py).
import { rawText } from "./words.js";

const BN_DIGIT = (id) => String.fromCharCode(0x09E6 + (id - 37));   // 37..46 -> ০..৯
const isDigitSign = (id) => id >= 37 && id <= 46;
const endsWithDigit = (s) => /[০-৯0-9]$/.test(s);

export class Composer {
  /** predictor: WordPredictor (words.js), labels: {id: "অ/য়", ...} */
  constructor(predictor, labels) {
    this.predictor = predictor;
    this.labels = labels;
    this.text = "";       // finished part of the message
    this.pending = [];    // letter signs of the word being spelled
    this.history = [];    // for undo of whole words
  }

  /** A sign was held long enough. */
  addSign(id) {
    if (isDigitSign(id)) {
      this.commitWord();
      if (this.text && !endsWithDigit(this.text) && !this.text.endsWith(" ")) this.text += " ";
      this._push(this.text + BN_DIGIT(id));
      return;
    }
    if (!this.pending.length && endsWithDigit(this.text)) this._push(this.text + " ");
    this.pending.push(id);
  }

  /** Insert a whole word or phrase (taught sign, phrase button). */
  addText(str) {
    this.commitWord();
    this._push(this.text + str.trim() + " ");
  }

  /** Words that match the letters spelled so far (exact first, then longer). */
  suggestions(k = 5) {
    return this.pending.length ? this.predictor.suggest(this.pending, k) : [];
  }

  /** What the current word will become: best dictionary word, else the plain letters. */
  preview() {
    if (!this.pending.length) return "";
    return this.predictor.bestExact(this.pending) || rawText(this.pending, this.labels);
  }

  /** Finish the current word. `choice` = a picked suggestion. */
  commitWord(choice = null) {
    if (!this.pending.length && !choice) return false;
    const word = choice || this.preview();
    this.pending = [];
    this._push(this.text + word + " ");
    return true;
  }

  backspace() {
    if (this.pending.length) { this.pending.pop(); return; }
    if (this.history.length) this.text = this.history.pop();
    else this.text = Array.from(this.text).slice(0, -1).join("");
  }

  clear() { this.text = ""; this.pending = []; this.history = []; }

  /** The whole message as it would be sent now. */
  message() { return (this.text + this.preview()).replace(/\s+/g, " ").trim(); }

  /** Send: returns the message and starts a new one. */
  take() {
    const msg = this.message();
    this.clear();
    return msg;
  }

  _push(newText) { this.history.push(this.text); this.text = newText; }
}

/** Fires once when the same id is held for `hold` seconds (like app.py WordBuilder). */
export class HoldTrigger {
  constructor(hold = 1.0) { this.hold = hold; this.current = null; this.since = 0; this.fired = false; }

  update(id, now) {
    if (id !== this.current) { this.current = id; this.since = now; this.fired = false; return null; }
    if (id !== null && !this.fired && now - this.since >= this.hold) { this.fired = true; return id; }
    return null;
  }

  progress(now) {
    if (this.current === null || this.fired) return 0;
    return Math.min((now - this.since) / this.hold, 1);
  }
}

/** Counts how long no hand has been seen; fires `onWordEnd` once, then `onSend` once. */
export class NoHandTimer {
  constructor() { this.since = null; this.wordDone = false; this.sendDone = false; }

  update(handSeen, now, { wordAfter = 1.2, sendAfter = 0 } = {}) {
    const events = [];
    if (handSeen) { this.since = null; this.wordDone = false; this.sendDone = false; return events; }
    if (this.since === null) this.since = now;
    const gone = now - this.since;
    if (wordAfter > 0 && !this.wordDone && gone >= wordAfter) { this.wordDone = true; events.push("word"); }
    if (sendAfter > 0 && !this.sendDone && gone >= sendAfter) { this.sendDone = true; events.push("send"); }
    return events;
  }
}
