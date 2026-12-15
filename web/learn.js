// Samples of the user's own hand, labelled by the words they picked from the suggestions
// (Composer onLearn). "Update my model" sends them to start.py, which retrains the model with
// them (personalize.py). No browser APIs here, so Node can test it.

export const MAX_LEARNED = 3000;   // newest kept; about 1 MB in the browser's storage
export const MIN_LEARNED = 20;     // letters needed before an update makes sense

const N = 63;
const valid = (r) => Array.isArray(r) && r.length === N + 1 && Number.isInteger(r[0]) && r[0] >= 0 && r[0] <= 46
  && r.every((v) => typeof v === "number" && Number.isFinite(v));

export class LearnedSamples {
  /** saved: [[label, f0, ..., f62], ...] from storage (anything else is dropped) */
  constructor(saved = [], max = MAX_LEARNED) {
    this.max = max;
    this.rows = (Array.isArray(saved) ? saved : []).filter(valid).slice(-max);
  }

  /** list: [{features: 63 numbers, label: sign id}] */
  add(list) {
    for (const { features, label } of list) {
      const row = [label, ...Array.from(features, (v) => Math.round(v * 1e4) / 1e4)];
      if (valid(row)) this.rows.push(row);
    }
    if (this.rows.length > this.max) this.rows.splice(0, this.rows.length - this.max);
  }

  get count() { return this.rows.length; }

  /** How many different signs are covered. */
  get signs() { return new Set(this.rows.map((r) => r[0])).size; }

  clear() { this.rows = []; }

  toJSON() { return this.rows; }
}
