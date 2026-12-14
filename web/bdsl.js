// Pure logic shared by the web app, ported 1:1 from hand_utils.py and app.py.
// No browser APIs here, so Node can test it against Python (tests/test_web_export.py).

/** (21, [x, y, z]) points (0..1, already mirrored) -> 63 numbers. Same as hand_utils.to_features. */
export function toFeatures(points, width, height) {
  const p = points.map(([x, y, z]) => [x * width, y * height, z * width]);
  const [wx, wy, wz] = p[0];
  let scale = 1e-6;
  const out = [];
  for (const [x, y, z] of p) {
    const q = [x - wx, y - wy, z - wz];
    scale = Math.max(scale, Math.abs(q[0]), Math.abs(q[1]));
    out.push(...q);
  }
  return out.map((v) => v / scale);
}

// ---- extra hand-shape numbers: keep in sync with hand_utils.shape_features ----
const FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]];
const TIPS = [4, 8, 12, 16, 20];
const THUMB_TO = [5, 6, 9, 10, 13, 17];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.sqrt(dot(a, a));
const unit = (a) => { const n = norm(a) + 1e-6; return [a[0] / n, a[1] / n, a[2] / n]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** 63 numbers -> 63 numbers + joint angles + finger distances + hand direction. */
export function shapeFeatures(f) {
  const P = [];
  for (let i = 0; i < 21; i++) P.push([f[3 * i], f[3 * i + 1], f[3 * i + 2]]);
  const out = Array.from(f);
  for (const ch of FINGERS) {                       // bend of each finger joint (cosine)
    for (let j = 0; j + 2 < ch.length; j++) {
      out.push(dot(unit(sub(P[ch[j]], P[ch[j + 1]])), unit(sub(P[ch[j + 2]], P[ch[j + 1]]))));
    }
  }
  for (let k = 0; k + 1 < FINGERS.length; k++) {    // spread between neighbour fingers
    const a = FINGERS[k], b = FINGERS[k + 1];
    out.push(dot(unit(sub(P[a[2]], P[a[1]])), unit(sub(P[b[2]], P[b[1]]))));
  }
  const palm = norm(P[9]) + 1e-6;                    // wrist -> middle finger base
  for (let i = 0; i < TIPS.length; i++) {
    for (let j = i + 1; j < TIPS.length; j++) out.push(norm(sub(P[TIPS[i]], P[TIPS[j]])) / palm);
  }
  for (const t of TIPS) out.push(norm(P[t]) / palm);
  for (const k of THUMB_TO) out.push(norm(sub(P[4], P[k])) / palm);
  out.push(...unit(P[9]), ...unit(cross(P[5], P[17])));
  return out;
}

/** The exported scikit-learn network (StandardScaler + MLP, ReLU, softmax). */
export class Classifier {
  constructor(model) {
    if (model.format !== "bdsl-mlp-v1") throw new Error(`unknown model format ${model.format}`);
    this.m = model;
    this.useShape = model.features !== "raw63";
  }

  probs(features63) {
    let x = this.useShape ? shapeFeatures(features63) : Array.from(features63);
    if (x.length !== this.m.n_inputs) throw new Error(`expected ${this.m.n_inputs} inputs, got ${x.length}`);
    const { mean, scale } = this.m.scaler;
    x = x.map((v, i) => (v - mean[i]) / scale[i]);
    const layers = this.m.layers;
    layers.forEach(({ W, b }, li) => {
      const y = b.slice();
      for (let i = 0; i < x.length; i++) {
        const xi = x[i], row = W[i];
        if (xi === 0) continue;
        for (let j = 0; j < y.length; j++) y[j] += xi * row[j];
      }
      x = li < layers.length - 1 ? y.map((v) => (v > 0 ? v : 0)) : softmax(y);
    });
    return x;
  }

  /** -> [[signId, probability], ...] best first. `allowed` = Set of sign ids, or null. */
  top(features63, k = 3, allowed = null) {
    let p = this.probs(features63).map((v, i) => [this.m.classes[i], v]);
    if (allowed) {
      p = p.filter(([c]) => allowed.has(c));
      const total = p.reduce((s, [, v]) => s + v, 0);
      if (total > 0) p = p.map(([c, v]) => [c, v / total]);
    }
    return p.sort((a, b) => b[1] - a[1]).slice(0, k);
  }
}

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Trust a sign only when it wins most of the last few frames (same as app.py). */
export class SignSmoother {
  constructor({ window = 10, minVotes = 7, minConf = 0.6 } = {}) {
    this.window = window; this.minVotes = minVotes; this.minConf = minConf; this.history = [];
  }

  update(label, conf) {
    this.history.push([label, conf]);
    if (this.history.length > this.window) this.history.shift();
    const votes = new Map();
    for (const [l] of this.history) votes.set(l, (votes.get(l) || 0) + 1);
    let top = null, best = -1;
    for (const [l, n] of votes) if (n > best) { top = l; best = n; }   // first-seen wins ties, like Counter
    const confs = this.history.filter(([l]) => l === top).map(([, c]) => c);
    const avg = confs.reduce((a, b) => a + b, 0) / confs.length;
    return top !== null && best >= this.minVotes && avg >= this.minConf ? top : null;
  }
}

/** "শ/ষ/স" -> "শ": a sign shared by several letters types the first one. */
export const typedText = (label) => (label ? label.split("/")[0] : label);

/** Adds a letter when the same sign is held for `hold` seconds (same as app.py). */
export class WordBuilder {
  constructor({ hold = 1.0 } = {}) {
    this.hold = hold; this.text = ""; this.current = null; this.since = 0; this.added = false;
  }

  update(letter, now) {
    if (letter !== this.current) {
      this.current = letter; this.since = now; this.added = false;
    } else if (letter !== null && !this.added && now - this.since >= this.hold) {
      this.text += typedText(letter);
      this.added = true;
    }
  }

  progress(now) {
    if (this.current === null || this.added) return 0;
    return Math.min((now - this.since) / this.hold, 1);
  }
}
