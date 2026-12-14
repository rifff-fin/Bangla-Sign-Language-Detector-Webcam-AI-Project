// Word prediction for finger-spelling, like T9. Port of words.py (tests check both agree).
// Signs -> real Bangla words: আ + ম + ই -> আমি,  ব/ভ + আ + ল + ও -> ভালো.

const CHAR_SIGN = {
  "অ": 0, "আ": 1, "ই": 2, "ঈ": 2, "উ": 3, "ঊ": 3, "ঋ": 4, "এ": 5, "ঐ": 6, "ও": 7, "ঔ": 8,
  "া": 1, "ি": 2, "ী": 2, "ু": 3, "ূ": 3, "ৃ": 4, "ে": 5, "ৈ": 6, "ো": 7, "ৌ": 8,
  "ক": 9, "খ": 10, "গ": 11, "ঘ": 12, "ঙ": 13, "চ": 14, "ছ": 15, "জ": 16, "ঝ": 17, "ঞ": 18,
  "ট": 19, "ঠ": 20, "ড": 21, "ঢ": 22, "ণ": 23, "ত": 24, "থ": 25, "দ": 26, "ধ": 27, "ন": 23,
  "প": 28, "ফ": 29, "ব": 30, "ভ": 30, "ম": 31, "য": 16, "র": 4, "ল": 32, "শ": 33, "ষ": 33,
  "স": 33, "হ": 34, "ৎ": 24, "ং": 35, "ঁ": 36,
};
const MULTI = [["ক্ষ", 10], ["য়", 0], ["ড়", 4], ["ঢ়", 4]];
const SKIP = new Set(["্", "ঃ", "‌", "‍", "়"]);

/** "আমি" -> [1, 31, 2], or null if a letter cannot be signed. */
export function wordToSigns(word) {
  const w = word.normalize("NFC");
  const out = [];
  let i = 0;
  outer: while (i < w.length) {
    for (const [seq, sign] of MULTI) {
      if (w.startsWith(seq, i)) { out.push(sign); i += seq.length; continue outer; }
    }
    const ch = w[i];
    if (ch in CHAR_SIGN) out.push(CHAR_SIGN[ch]);
    else if (!SKIP.has(ch)) return null;
    i += 1;
  }
  return out.length ? out : null;
}

const key = (signs) => String.fromCharCode(...signs.map((s) => 65 + s));

export class WordPredictor {
  /** text = contents of assets/words_bn.txt ("word<TAB>count" lines, # = comment) */
  constructor(text, lookAlikes = {}) {
    this.entries = [];   // [key, word, count]
    this.setLookAlikes(lookAlikes);
    for (const line of text.split("\n")) {
      if (!line.trim() || line.startsWith("#")) continue;
      const [word, count] = line.replace(/\r$/, "").split("\t");
      const signs = wordToSigns(word);
      if (signs) this.entries.push([key(signs), word, Number(count)]);
    }
  }

  /** {typed: {really: rate}} from train.py (model.json "look_alikes"): typed ত is really শ 35%... */
  setLookAlikes(lookAlikes) {
    this.lookAlikes = new Map(Object.entries(lookAlikes || {}).map(([p, row]) =>
      [Number(p), new Map(Object.entries(row).map(([t, r]) => [65 + Number(t), Number(r)]))]));
  }

  /** [exact, longer]: [score, word] best first. score = how common the word is x how likely
   *  each typed sign really was that letter (1 when the sign has no look-alike). Same as words.py. */
  _ranked(signs) {
    const options = signs.map((p) => this.lookAlikes.get(p) || new Map([[65 + p, 1]]));
    const n = options.length, exact = [], longer = [];
    outer: for (const [s, w, c] of this.entries) {
      if (s.length < n) continue;
      let score = c;
      for (let i = 0; i < n; i++) {
        const rate = options[i].get(s.charCodeAt(i));
        if (rate === undefined) continue outer;
        score *= rate;
      }
      (s.length === n ? exact : longer).push([score, w]);
    }
    exact.sort((a, b) => b[0] - a[0]);     // stable: ties keep dictionary order
    longer.sort((a, b) => b[0] - a[0]);
    return [exact, longer];
  }

  /** Best k words: exact matches first, then longer words that start with these signs. */
  suggest(signs, k = 5) {
    if (!signs.length) return [];
    const [exact, longer] = this._ranked(signs);
    return [...exact.slice(0, k), ...longer.slice(0, Math.max(0, k - exact.length))].map(([, w]) => w);
  }

  /** The most likely word that is exactly these signs, or null. */
  bestExact(signs) {
    const [exact] = this._ranked(signs);
    return exact.length ? exact[0][1] : null;
  }
}

/** Signs -> plain letters (first letter of each sign), used when no word matches. */
export function rawText(signs, labels) {
  return signs.map((s) => (labels[s] || "").split("/")[0]).join("");
}
