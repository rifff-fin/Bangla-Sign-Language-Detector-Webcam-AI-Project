"""Word prediction for finger-spelling (works like T9 on old phones).

You spell a word sign by sign. Many signs stand for more than one letter (শ/ষ/স),
and vowel signs inside words (কার: া ি ু ...) are spelled with the vowel's sign
(আমি = আ + ম + ই). So a list of signs can mean several words. This module finds
the real Bangla words that match the signs, most common first, and also words that are
one or two signs away (a sign the camera read wrong, missed or added; or a word not
finished yet). This is the decoder evaluated in the research paper (research/e4_words.py).

    python words.py            # builds assets/words_bn.txt from a word-frequency list
    python words.py --demo     # shows a few predictions

web/words.js does the same in the browser (tests check both give the same answers).
"""
import argparse
import sys
import unicodedata
from pathlib import Path

import hand_utils as hu

WORDS_FILE = hu.ROOT / "assets" / "words_bn.txt"

# letter or কার -> sign id (labels.json). Letters that are not signed (্ ঃ ZWJ ZWNJ) are skipped.
CHAR_SIGN = {
    "অ": 0, "আ": 1, "ই": 2, "ঈ": 2, "উ": 3, "ঊ": 3, "ঋ": 4, "এ": 5, "ঐ": 6, "ও": 7, "ঔ": 8,
    "া": 1, "ি": 2, "ী": 2, "ু": 3, "ূ": 3, "ৃ": 4, "ে": 5, "ৈ": 6, "ো": 7, "ৌ": 8,
    "ক": 9, "খ": 10, "গ": 11, "ঘ": 12, "ঙ": 13, "চ": 14, "ছ": 15, "জ": 16, "ঝ": 17, "ঞ": 18,
    "ট": 19, "ঠ": 20, "ড": 21, "ঢ": 22, "ণ": 23, "ত": 24, "থ": 25, "দ": 26, "ধ": 27, "ন": 23,
    "প": 28, "ফ": 29, "ব": 30, "ভ": 30, "ম": 31, "য": 16, "র": 4, "ল": 32, "শ": 33, "ষ": 33,
    "স": 33, "হ": 34, "ৎ": 24, "ং": 35, "ঁ": 36,
}
MULTI = [("ক্ষ", 10), ("য়", 0), ("ড়", 4), ("ঢ়", 4)]    # checked before single letters
SKIP = {"্", "ঃ", "‌", "‍", "়"}
DIGIT_SIGNS = {chr(0x09E6 + d): 37 + d for d in range(10)}   # ০..৯ -> 37..46


def normalize(text):
    """One spelling for each letter (e.g. য় as য + ়), and joined vowel signs (ো ৌ)."""
    return unicodedata.normalize("NFC", text)


def word_to_signs(word):
    """'আমি' -> (1, 31, 2). None if the word has a letter that cannot be signed."""
    w, i, out = normalize(word), 0, []
    while i < len(w):
        for seq, sign in MULTI:
            if w.startswith(seq, i):
                out.append(sign)
                i += len(seq)
                break
        else:
            ch = w[i]
            if ch in CHAR_SIGN:
                out.append(CHAR_SIGN[ch])
            elif ch not in SKIP:
                return None
            i += 1
    return tuple(out) if out else None


def edit_distance(a, b):
    """Levenshtein distance between two sign sequences (insert, delete or change a sign = 1)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def raw_text(signs, labels):
    """Signs -> plain letters (first letter of each sign), used when no word matches."""
    return "".join(hu.typed_text(labels.get(s, "")) for s in signs)


class WordPredictor:
    """Finds dictionary words for a list of signs."""

    def __init__(self, path=WORDS_FILE, max_words=None, look_alikes=None):
        self.entries = []          # (signs, word, count)
        self.set_look_alikes(look_alikes or {})
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                word, count = line.rstrip("\n").split("\t")
                signs = word_to_signs(word)
                if signs:
                    self.entries.append((signs, word, int(count)))
                if max_words and len(self.entries) >= max_words:
                    break
        self.by_length = {}        # number of signs -> entry indices, most common first
        for i, (signs, _, _) in enumerate(self.entries):
            self.by_length.setdefault(len(signs), []).append(i)

    def set_look_alikes(self, look_alikes):
        """{typed: {really: rate}} from train.py: e.g. typed ত is really শ/ষ/স 35% of the time."""
        self.look_alikes = {int(p): {int(t): float(r) for t, r in row.items()}
                            for p, row in look_alikes.items()}

    def _ranked(self, signs):
        """-> (exact, longer): [(score, word)], best first. score = how common the word is x how
        likely each typed sign really was that letter (1 when the sign has no look-alike)."""
        options = [self.look_alikes.get(p, {p: 1.0}) for p in signs]
        n = len(options)
        exact, longer = [], []
        for s, w, c in self.entries:
            if len(s) < n:
                continue
            score = c
            for i in range(n):
                rate = options[i].get(s[i])
                if rate is None:
                    break
                score *= rate
            else:
                (exact if len(s) == n else longer).append((score, w))
        exact.sort(key=lambda t: -t[0])       # stable: ties keep dictionary order (same as JS)
        longer.sort(key=lambda t: -t[0])
        return exact, longer

    def closest(self, signs, k=5, skip=()):
        """The k words whose signs are closest to `signs` (edit distance), the more common word
        first when two are equally close. Words in `skip` are left out."""
        signs, found = tuple(signs), []
        longest = max(self.by_length, default=0)
        for gap in range(max(len(signs), longest) + 1):
            # words whose length differs by `gap` are at least `gap` away: stop once they cannot win
            if len(found) >= k and gap > sorted(found)[k - 1][0]:
                break
            for length in {len(signs) - gap, len(signs) + gap}:
                for i in self.by_length.get(length, ()):
                    if self.entries[i][1] not in skip:
                        found.append((edit_distance(signs, self.entries[i][0]), i))
        return [self.entries[i][1] for _, i in sorted(found)[:k]]

    def suggest(self, signs, k=5):
        """Best k words: words that are exactly these signs first (look-alike letters included),
        then the closest words by edit distance (a sign read wrong, missed or added, or a word
        still being spelled). Most likely first inside each group."""
        if not signs:
            return []
        exact, _ = self._ranked(tuple(signs))
        out = [w for _, w in exact[:k]]
        if len(out) < k:
            out += self.closest(signs, k - len(out), skip=set(out))
        return out

    def best_exact(self, signs):
        """The most likely word that is exactly these signs, or None."""
        exact, _ = self._ranked(tuple(signs))
        return exact[0][1] if exact else None


def build_word_list(src, out=WORDS_FILE, keep=30000, min_count=3):
    """Word-frequency file ('word count' per line) -> assets/words_bn.txt (only signable Bangla words)."""
    counts = {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            word, count = normalize(parts[0]), int(parts[1])
            if count < min_count or not all("ঀ" <= ch <= "৿" or ch in "‌‍" for ch in word):
                continue
            if any(ch in DIGIT_SIGNS for ch in word) or word_to_signs(word) is None:
                continue
            counts[word] = counts.get(word, 0) + count
    best = sorted(counts.items(), key=lambda t: -t[1])[:keep]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Bangla words + how often they appear in film subtitles (OpenSubtitles 2018).\n")
        f.write("# Source: github.com/hermitdave/FrequencyWords by Hermit Dave (bn_50k.txt; the word lists are\n")
        f.write("# licensed CC BY-SA 4.0, the FrequencyWords code MIT). This filtered list is shared under\n")
        f.write("# CC BY-SA 4.0 too: https://creativecommons.org/licenses/by-sa/4.0/ . Filtered to words\n")
        f.write("# that can be finger-spelled with BdSL47 signs. Format: word<TAB>count\n")
        for word, count in best:
            f.write(f"{word}\t{count}\n")
    return len(best)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", help="word-frequency file to build assets/words_bn.txt from")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args(argv)
    if args.build:
        print(f"Saved {build_word_list(Path(args.build))} words -> {WORDS_FILE}")
    if args.demo or not args.build:
        labels = hu.load_labels()
        wp = WordPredictor()
        for word in ("আমি", "ভালো", "ধন্যবাদ", "কেমন", "সাহায্য", "পানি"):
            signs = word_to_signs(word)
            names = " + ".join(hu.typed_text(labels[s]) for s in signs)
            print(f"{word:10s} is spelled {names:24s} -> suggestions: {', '.join(wp.suggest(signs))}")


if __name__ == "__main__":
    main()
