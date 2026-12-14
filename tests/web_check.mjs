// Runs web/bdsl.js in Node on cases written by tests/test_web_export.py and prints the results as JSON.
// Usage: node tests/web_check.mjs <model.json> <cases.json>
import { readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const bdsl = await import(pathToFileURL(path.join(here, "..", "web", "bdsl.js")).href);

const model = JSON.parse(readFileSync(process.argv[2], "utf8"));
const cases = JSON.parse(readFileSync(process.argv[3], "utf8"));
const clf = new bdsl.Classifier(model);

const features = cases.points.map((p) => bdsl.toFeatures(p, cases.width, cases.height));
const shape = cases.f63.map((f) => bdsl.shapeFeatures(f));
const probs = cases.f63.map((f) => clf.probs(f));

// smoother + word builder on a scripted sequence (same script runs in Python)
const sm = new bdsl.SignSmoother({ window: 10, minVotes: 7, minConf: 0.6 });
const wb = new bdsl.WordBuilder({ hold: 1.0 });
const stable = [];
for (const [label, conf, t] of cases.sequence) {
  const s = sm.update(label, conf);
  stable.push(s);
  wb.update(s === null ? null : cases.labels[String(s)], t);
}
console.log(JSON.stringify({ features, shape, probs, stable, typed: wb.text }));
