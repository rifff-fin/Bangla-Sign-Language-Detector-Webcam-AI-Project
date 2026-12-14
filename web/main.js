// Web version of app.py: webcam -> MediaPipe hand points -> same features -> exported MLP.
import { FilesetResolver, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";
import { Classifier, SignSmoother, WordBuilder, toFeatures, typedText } from "./bdsl.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const HAND_MODELS = [
  "hand_landmarker.task",   // copied here by export_web.py
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
];
const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const DIGITS = new Set([37, 38, 39, 40, 41, 42, 43, 44, 45, 46]);

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
const ui = {
  letter: $("letter"), conf: $("conf"), hold: $("hold"), top3: $("top3"), typed: $("typed"),
  status: $("status"), overlay: $("overlay"), overlayText: $("overlay-text"),
  minConf: $("min-conf"), holdTime: $("hold-time"), digitsOnly: $("digits-only"), tracking: $("tracking"),
};

let landmarker = null, classifier = null, labels = {};
const smoother = new SignSmoother({ window: 10, minVotes: 7, minConf: 0.6 });
const words = new WordBuilder({ hold: 1.0 });

function setStatus(text, isError = false) {
  ui.status.textContent = text;
  ui.status.classList.toggle("err", isError);
}

// "IMAGE" = find the hand fresh in every frame, like the BdSL47 data was made (more accurate).
// "VIDEO" = follow the hand between frames (faster). Same choice as app.py --tracking.
async function createLandmarker(runningMode) {
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  let lastError;
  for (const path of HAND_MODELS) {
    for (const delegate of ["GPU", "CPU"]) {
      try {
        return await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: path, delegate },
          runningMode, numHands: 1,
          minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
        });
      } catch (err) { lastError = err; }
    }
  }
  throw lastError;
}

async function load() {
  try {
    setStatus("Loading sign model…");
    const data = await (await fetch("model.json")).json();
    classifier = new Classifier(data);
    labels = data.labels;
    buildChart(data);
    setStatus("Loading MediaPipe hand model…");
    landmarker = await createLandmarker(ui.tracking.checked ? "VIDEO" : "IMAGE");
    setStatus(`Ready. Model knows ${data.classes.length} signs. Press "Start camera".`);
  } catch (err) {
    setStatus(`Could not load: ${err.message}. Serve this folder over http (see README).`, true);
  }
}

function buildChart(data) {
  const chart = $("chart");
  for (const c of data.classes) {
    const fig = document.createElement("figure");
    const img = document.createElement("img");
    img.src = `signs/sign_${String(c).padStart(2, "0")}.jpg`;
    img.alt = `Sign ${c}`;
    img.loading = "lazy";
    const cap = document.createElement("figcaption");
    cap.className = "bn";
    cap.textContent = `${c} · ${data.labels[c]}`;
    fig.append(img, cap);
    chart.append(fig);
  }
}

async function startCamera() {
  if (!landmarker || !classifier) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
    ui.overlay.hidden = true;
    setStatus("Camera on. Show a sign.");
    requestAnimationFrame(loop);
  } catch (err) {
    ui.overlayText.textContent = `Camera not available: ${err.message}`;
    setStatus("Allow camera access in the browser and try again.", true);
  }
}

// The Python app mirrors each frame BEFORE MediaPipe looks for the hand. Do exactly the same:
// mirroring the points afterwards is NOT equal (MediaPipe's depth values differ), and the
// model was trained on points from mirrored frames.
const mirrored = document.createElement("canvas");
const mctx = mirrored.getContext("2d", { willReadFrequently: false });

let lastVideoTime = -1;
function loop() {
  if (landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const w = video.videoWidth, h = video.videoHeight;
    if (canvas.width !== w) { canvas.width = w; canvas.height = h; mirrored.width = w; mirrored.height = h; }
    mctx.setTransform(-1, 0, 0, 1, w, 0);
    mctx.drawImage(video, 0, 0, w, h);
    const result = ui.tracking.checked ? landmarker.detectForVideo(mirrored, performance.now())
                                       : landmarker.detect(mirrored);
    const hand = result.landmarks && result.landmarks[0];
    const points = hand ? hand.map((p) => [p.x, p.y, p.z]) : null;
    update(points, w, h);
  }
  requestAnimationFrame(loop);
}

function update(points, w, h) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  let label = null, conf = 0, top = [];
  if (points) {
    drawHand(points, w, h);
    const allowed = ui.digitsOnly.checked ? DIGITS : null;
    top = classifier.top(toFeatures(points, w, h), 3, allowed);
    [label, conf] = top[0];
  }
  smoother.minConf = Number(ui.minConf.value);
  words.hold = Number(ui.holdTime.value);
  const stable = smoother.update(label, conf);
  const letter = stable === null ? null : labels[stable];
  const now = performance.now() / 1000;
  const before = words.text;
  words.update(letter, now);
  if (words.text !== before) renderTyped();

  ui.letter.textContent = letter || "–";
  ui.conf.textContent = points ? `${Math.round(conf * 100)}% sure` : "no hand";
  ui.hold.style.width = `${Math.round(words.progress(now) * 100)}%`;
  ui.top3.replaceChildren(...top.map(([c, p]) => {
    const li = document.createElement("li");
    const a = document.createElement("span"); a.className = "bn"; a.textContent = labels[c];
    const b = document.createElement("span"); b.textContent = `${Math.round(p * 100)}%`;
    li.append(a, b);
    return li;
  }));
}

function drawHand(points, w, h) {
  const px = points.map(([x, y]) => [x * w, y * h]);
  ctx.lineWidth = Math.max(2, w / 300);
  ctx.strokeStyle = "#ffffff";
  for (const [a, b] of CONNECTIONS) {
    ctx.beginPath(); ctx.moveTo(...px[a]); ctx.lineTo(...px[b]); ctx.stroke();
  }
  ctx.fillStyle = "#ff8c00";
  for (const [x, y] of px) { ctx.beginPath(); ctx.arc(x, y, ctx.lineWidth * 2, 0, 2 * Math.PI); ctx.fill(); }
}

function renderTyped() { ui.typed.textContent = words.text; }
function addSpace() { words.text += " "; renderTyped(); }
function backspace() { words.text = Array.from(words.text).slice(0, -1).join(""); renderTyped(); }
function clearText() { words.text = ""; renderTyped(); }

function speak() {
  const text = words.text.trim();
  if (!text) return;
  const voice = speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith("bn"));
  if (!voice) { setStatus("No Bangla voice installed in this browser/OS, so it cannot speak.", true); return; }
  const u = new SpeechSynthesisUtterance(text);
  u.voice = voice; u.lang = voice.lang;
  speechSynthesis.speak(u);
}

$("start").addEventListener("click", startCamera);
$("btn-space").addEventListener("click", addSpace);
$("btn-back").addEventListener("click", backspace);
$("btn-clear").addEventListener("click", clearText);
$("btn-copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(words.text); setStatus("Copied."); }
  catch { setStatus("Copy failed: the browser blocked the clipboard.", true); }
});
$("btn-speak").addEventListener("click", speak);
ui.tracking.addEventListener("change", async () => {   // switch MediaPipe mode
  if (!landmarker) return;
  const old = landmarker;
  landmarker = null;
  old.close();
  landmarker = await createLandmarker(ui.tracking.checked ? "VIDEO" : "IMAGE");
});
for (const [input, out, fmt] of [[ui.minConf, "min-conf-val", (v) => `${Math.round(v * 100)}%`],
                                 [ui.holdTime, "hold-time-val", (v) => `${Number(v).toFixed(1)} s`]]) {
  const show = () => { $(out).textContent = fmt(input.value); };
  input.addEventListener("input", show); show();
}
// After a click, give focus back to the page, so SPACE types a space instead of pressing the button again.
for (const b of document.querySelectorAll("button")) b.addEventListener("click", () => b.blur());
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === " ") { e.preventDefault(); addSpace(); }
  else if (e.key === "Backspace") { e.preventDefault(); backspace(); }
  else if (e.key === "c" || e.key === "C") clearText();
});

load();
