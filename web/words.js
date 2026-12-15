// Word prediction for finger-spelling, like T9. Port of words.py (tests check both agree).
// Signs -> real Bangla words: আ + ম + ই -> আমি,  ব/ভ + আ + ল + ও -> ভালো. Also words one or two
// signs away (a sign read wrong, missed or added, or a word not finished yet).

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

/** Levenshtein distance between two sign keys (insert, delete or change a sign = 1). Same as words.py. */
export function editDistance(a, b) {
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)));
    }
    prev = cur;
  }
  return prev[b.length];
}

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
    this.byLength = new Map();   // number of signs -> entry indices, most common first
    this.entries.forEach(([s], i) => {
      if (!this.byLength.has(s.length)) this.byLength.set(s.length, []);
      this.byLength.get(s.length).push(i);
    });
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

  /** The k words whose signs are closest (edit distance), the more common word first on ties. */
  closest(signs, k = 5, skip = new Set()) {
    const q = key(signs), found = [];
    const longest = Math.max(0, ...this.byLength.keys());
    const order = (a, b) => a[0] - b[0] || a[1] - b[1];
    for (let gap = 0; gap <= Math.max(q.length, longest); gap++) {
      // words whose length differs by `gap` are at least `gap` away: stop once they cannot win
      if (found.length >= k && gap > found.sort(order)[k - 1][0]) break;
      for (const len of new Set([q.length - gap, q.length + gap])) {
        for (const i of this.byLength.get(len) || []) {
          const [s, w] = this.entries[i];
          if (!skip.has(w)) found.push([editDistance(q, s), i]);
        }
      }
    }
    return found.sort(order).slice(0, k).map(([, i]) => this.entries[i][1]);
  }

  /** Best k words: exact matches first (look-alike letters included), then the closest words
   *  by edit distance (a sign read wrong, missed or added, or a word still being spelled). */
  suggest(signs, k = 5) {
    if (!signs.length) return [];
    const [exact] = this._ranked(signs);
    const out = exact.slice(0, k).map(([, w]) => w);
    if (out.length < k) out.push(...this.closest(signs, k - out.length, new Set(out)));
    return out;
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
