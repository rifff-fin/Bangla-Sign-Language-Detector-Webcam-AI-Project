// "Teach your own sign": you show a hand shape a few times and give it a word or phrase
// (e.g. ধন্যবাদ). Later, when your hand looks close enough to one of your examples,
// that word is used. Nearest-example matching on the same hand-shape numbers as the model.
import { shapeFeatures } from "./bdsl.js";

export const DEFAULT_THRESHOLD = 5;   // measured on BdSL47: ~72% of frames caught, <1% false (see PROJECT_STATUS.md)

export class CustomSigns {
  /** scaler: {mean, scale} from model.json, so all numbers count equally. */
  constructor(scaler, saved = []) {
    this.scaler = scaler;
    this.signs = saved.filter((s) => s && typeof s.text === "string" && Array.isArray(s.samples));
    this.threshold = DEFAULT_THRESHOLD;
  }

  _vec(features63) {
    const { mean, scale } = this.scaler;
    return shapeFeatures(features63).map((v, i) => (v - mean[i]) / scale[i]);
  }

  /** Start a new sign, returns its index. */
  add(text) {
    this.signs.push({ text: text.trim(), samples: [] });
    return this.signs.length - 1;
  }

  addSample(index, features63) {
    this.signs[index].samples.push(Array.from(features63, (v) => Math.round(v * 1e5) / 1e5));
  }

  remove(index) { this.signs.splice(index, 1); }

  /** Closest taught sign within the threshold -> {index, text, distance}, else null. */
  match(features63) {
    if (!this.signs.some((s) => s.samples.length)) return null;
    const v = this._vec(features63);
    let best = null;
    this.signs.forEach((s, index) => {
      for (const sample of s.samples) {
        const u = this._cached(sample);
        let d = 0;
        for (let i = 0; i < v.length; i++) d += (v[i] - u[i]) ** 2;
        d = Math.sqrt(d);
        if (!best || d < best.distance) best = { index, text: s.text, distance: d };
      }
    });
    return best && best.distance <= this.threshold ? best : null;
  }

  _cached(sample) {
    if (!sample._v) Object.defineProperty(sample, "_v", { value: this._vec(sample), enumerable: false });
    return sample._v;
  }

  toJSON() { return this.signs.map(({ text, samples }) => ({ text, samples })); }
}
