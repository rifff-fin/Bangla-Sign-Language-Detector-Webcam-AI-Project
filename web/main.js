// BdSL conversation app: webcam -> MediaPipe hand points -> sign model (same as app.py)
// -> word prediction -> messages. The other person answers by voice (speech-to-text) or typing.
import { FilesetResolver, HandLandmarker } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs";
import { Classifier, SignSmoother, toFeatures } from "./bdsl.js";
import { WordPredictor } from "./words.js";
import { Composer, HoldTrigger, NoHandTimer } from "./composer.js";
import { CustomSigns } from "./custom.js";
import { DEFAULT_PHRASES } from "./phrases.js";
import { LearnedSamples, MIN_LEARNED } from "./learn.js";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const HAND_MODELS = [
  "hand_landmarker.task",   // copied here by export_web.py
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
];
const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const DIGITS = new Set([37, 38, 39, 40, 41, 42, 43, 44, 45, 46]);
const TEACH_COUNTDOWN = 3, TEACH_SECONDS = 2;

// ---------- small helpers ----------
const $ = (id) => document.getElementById(id);
const store = {   // per-browser memory; the app works without it (private windows etc.)
  get(key, fallback) {
    try { const v = localStorage.getItem(`bdsl.${key}`); return v === null ? fallback : JSON.parse(v); }
    catch { return fallback; }
  },
  set(key, value) { try { localStorage.setItem(`bdsl.${key}`, JSON.stringify(value)); } catch { /* ignore */ } },
};
const el = (tag, props = {}, ...children) => {
  const n = document.createElement(tag);
  Object.assign(n, props);
  n.append(...children);
  return n;
};
const fmtTime = (t) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
const mirrored = document.createElement("canvas"), mctx = mirrored.getContext("2d");

// ---------- settings ----------
const DEFAULTS = { minConf: 0.6, hold: 1.0, wordAfter: 1.2, sendAfter: 0, textSize: "1", voiceURI: "",
  listenLang: "bn-BD", digitsOnly: false, tracking: false, autoSpeak: false, sensitivity: 5, phraseGroup: 0,
  usePersonal: true, learnedAtUpdate: 0 };
const settings = { ...DEFAULTS, ...store.get("settings", {}) };
const saveSettings = () => store.set("settings", settings);

// ---------- state ----------
let landmarker = null, classifier = null, labels = {}, predictor = null, composer = null, customs = null;
let baseModel = null, personalModel = null, apiOk = false, training = false;
const learned = new LearnedSamples(store.get("learned", []));
let cameraOn = false, recording = null;
// After recording a sign, wait until the hand is lowered so the new sign is not typed at once.
let waitHandDown = false;
let chat = store.get("chat", []);
let myPhrases = store.get("myPhrases", []);
const smoother = new SignSmoother({ window: 10, minVotes: 7, minConf: settings.minConf });
const trigger = new HoldTrigger(settings.hold);
const noHand = new NoHandTimer();

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("err", isError);
}

// ---------- loading ----------
async function createLandmarker(runningMode) {
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  let lastError;
  for (const path of HAND_MODELS) {
    for (const delegate of ["GPU", "CPU"]) {
      try {
        return await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: path, delegate }, runningMode, numHands: 1,
          minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
        });
      } catch (err) { lastError = err; }
    }
  }
  throw lastError;
}

// The first detection is slow (the hand models start up), so do it once while loading
// with a sign photo. Then the camera reacts right away when it is switched on.
async function warmUp(lm) {
  try {
    const img = new Image();
    img.src = "signs/sign_01.jpg";
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.naturalWidth; c.height = img.naturalHeight;
    c.getContext("2d").drawImage(img, 0, 0);
    if (settings.tracking) lm.detectForVideo(c, performance.now()); else lm.detect(c);
  } catch { /* warming up is only a speed-up */ }
}

async function load() {
  try {
    setStatus("Loading sign model and dictionary…");
    const [modelRes, wordsRes] = await Promise.all([fetch("model.json"), fetch("words_bn.txt")]);
    if (!modelRes.ok) throw new Error("model.json not found (run: python export_web.py)");
    const data = await modelRes.json();
    baseModel = data;
    classifier = new Classifier(data);
    labels = data.labels;
    predictor = new WordPredictor(wordsRes.ok ? await wordsRes.text() : "", data.look_alikes);
    composer = new Composer(predictor, labels, onLearn);
    await loadPersonal();
    useModel();
    renderLearn();
    customs = new CustomSigns(data.scaler, store.get("customSigns", []));
    customs.threshold = settings.sensitivity;
    buildChart(data);
    renderComposer(); renderChat(); renderPhrases(); renderSigns();
    setStatus("Loading MediaPipe hand model…");
    landmarker = await createLandmarker(settings.tracking ? "VIDEO" : "IMAGE");
    setStatus("Starting the hand model…");
    await warmUp(landmarker);
    const mine = classifier.m.personal ? " Your personal model is in use." : "";
    setStatus(`Ready: ${data.classes.length} signs, ${predictor.entries.length.toLocaleString()} words.${mine} Press “Start camera”.`);
  } catch (err) {
    setStatus(`Could not load: ${err.message}. Start the app with: python start.py`, true);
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
    $("overlay").hidden = true;
    cameraOn = true;
    setStatus("Camera on. Show a sign and hold it still.");
    requestAnimationFrame(loop);
  } catch (err) {
    $("overlay-text").textContent = `Camera not available: ${err.message}`;
    setStatus("Allow camera access in the browser and try again.", true);
  }
}

// ---------- frame loop ----------
let lastVideoTime = -1;
function loop() {
  if (landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const w = video.videoWidth, h = video.videoHeight;
    if (canvas.width !== w) { canvas.width = mirrored.width = w; canvas.height = mirrored.height = h; }
    // Mirror BEFORE finding the hand, exactly like app.py (the model was trained that way).
    mctx.setTransform(-1, 0, 0, 1, w, 0);
    mctx.drawImage(video, 0, 0, w, h);
    const result = settings.tracking ? landmarker.detectForVideo(mirrored, performance.now())
                                     : landmarker.detect(mirrored);
    const hand = result.landmarks && result.landmarks[0];
    onFrame(hand ? hand.map((p) => [p.x, p.y, p.z]) : null, w, h, performance.now() / 1000);
  }
  requestAnimationFrame(loop);
}

function onFrame(points, w, h, now) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const features = points ? toFeatures(points, w, h) : null;
  if (points) drawHand(points, w, h);

  if (recording) { teachStep(features, now); return; }
  if (waitHandDown) {
    if (points) { trigger.update(null, now); showPill(null, 0, true, "lower your hand"); $("hold").style.width = "0%"; return; }
    waitHandDown = false;
  }

  let id = null, conf = 0;
  if (features) {
    const custom = settings.digitsOnly ? null : customs.match(features);
    if (custom) {
      id = `c${custom.index}`; conf = 1;
    } else {
      const [best] = classifier.top(features, 1, settings.digitsOnly ? DIGITS : null);
      [id, conf] = best;
    }
  }
  smoother.minConf = settings.minConf;
  trigger.hold = settings.hold;
  const stable = smoother.update(id, conf);
  const fired = trigger.update(stable, now);
  if (fired !== null) addSign(fired, features);

  for (const ev of noHand.update(Boolean(points), now, { wordAfter: settings.wordAfter, sendAfter: settings.sendAfter })) {
    if (ev === "word" && composer.commitWord()) renderComposer();
    if (ev === "send" && composer.message()) sendMine();
  }
  showPill(stable, conf, Boolean(points));
  $("hold").style.width = `${Math.round(trigger.progress(now) * 100)}%`;
}

function signText(id) {
  if (typeof id === "string") return customs.signs[Number(id.slice(1))]?.text ?? "";
  return labels[id] ?? "";
}

function addSign(id, features = null) {
  if (typeof id === "string") composer.addText(signText(id));
  else composer.addSign(id, features);
  renderComposer();
}

function showPill(stable, conf, handSeen, note = "hold still") {
  const pill = $("pill");
  if (stable !== null) {
    pill.hidden = false;
    $("pill-sign").textContent = signText(stable);
    $("pill-conf").textContent = typeof stable === "string" ? "my sign" : `${Math.round(conf * 100)}% sure`;
  } else if (handSeen) {
    pill.hidden = false;
    $("pill-sign").textContent = "…";
    $("pill-conf").textContent = note;
  } else {
    pill.hidden = true;
  }
}

function drawHand(points, w, h) {
  const px = points.map(([x, y]) => [x * w, y * h]);
  ctx.lineWidth = Math.max(2, w / 300);
  ctx.strokeStyle = "#ffffff";
  for (const [a, b] of CONNECTIONS) { ctx.beginPath(); ctx.moveTo(...px[a]); ctx.lineTo(...px[b]); ctx.stroke(); }
  ctx.fillStyle = recording ? "#ff4b3a" : "#ff8c00";
  for (const [x, y] of px) { ctx.beginPath(); ctx.arc(x, y, ctx.lineWidth * 2, 0, 2 * Math.PI); ctx.fill(); }
}

// ---------- composer ----------
function renderComposer() {
  const box = $("message");
  const text = composer ? composer.text : "", preview = composer ? composer.preview() : "";
  if (!text && !preview) {
    box.replaceChildren(el("span", { className: "placeholder", textContent: "Your message appears here. Sign a letter to start." }));
  } else {
    box.replaceChildren(document.createTextNode(text), el("span", { className: "preview", textContent: preview }));
  }
  const sugg = composer ? composer.suggestions(5) : [];
  $("suggestions").replaceChildren(...sugg.map((word, i) => {
    const b = el("button", { className: "chip", title: `Key ${i + 1}` }, el("kbd", { textContent: String(i + 1) }), word);
    b.addEventListener("click", () => pickSuggestion(i));
    return b;
  }));
}

function pickSuggestion(i) {
  const word = composer.suggestions(5)[i];
  if (word) { composer.commitWord(word); renderComposer(); }
}

function sendMine() {
  const msg = composer.take();
  renderComposer();
  if (!msg) return;
  addMessage("me", msg);
  if (settings.autoSpeak) speak(msg);
}

// ---------- conversation ----------
let interim = "";
function addMessage(who, text) {
  if (!text) return;
  chat.push({ who, text, t: Date.now() });
  chat = chat.slice(-200);
  store.set("chat", chat);
  renderChat();
}

function renderChat() {
  const log = $("log");
  const items = chat.map(({ who, text, t }) => {
    const sayBtn = el("button", { textContent: "🔊", title: "Speak", ariaLabel: "Speak this message" });
    sayBtn.addEventListener("click", () => speak(text));
    return el("div", { className: `bubble ${who}` },
      el("div", { className: "who" }, who === "me" ? "Me (signed)" : "Them", el("span", { textContent: fmtTime(t) }), sayBtn),
      el("div", { textContent: text }));
  });
  if (interim) items.push(el("div", { className: "bubble them interim", textContent: interim }));
  if (!items.length) {
    items.push(el("p", { className: "empty", textContent:
      "Messages appear here. Your signed messages on the right; the other person's spoken or typed words on the left, in big letters." }));
  }
  log.replaceChildren(...items);
  log.scrollTop = log.scrollHeight;
}

function sendReply() {
  const input = $("reply");
  addMessage("them", input.value.trim());
  input.value = "";
}

// ---------- speech out ----------
function voices() { return "speechSynthesis" in window ? speechSynthesis.getVoices() : []; }
function bestVoice() {
  const vs = voices();
  return vs.find((v) => v.voiceURI === settings.voiceURI)
    || vs.find((v) => /^bn[-_]BD/i.test(v.lang)) || vs.find((v) => /^bn/i.test(v.lang)) || null;
}
function fillVoices() {
  const vs = voices();
  const bn = vs.filter((v) => /^bn/i.test(v.lang)), other = vs.filter((v) => !/^bn/i.test(v.lang));
  const sel = $("voice");
  sel.replaceChildren(el("option", { value: "", textContent: bn.length ? "Automatic (Bangla)" : "No Bangla voice found" }),
    ...[...bn, ...other].map((v) => el("option", { value: v.voiceURI, textContent: `${v.name} (${v.lang})` })));
  sel.value = vs.some((v) => v.voiceURI === settings.voiceURI) ? settings.voiceURI : "";
}
let pausedForSpeech = false;
function speak(text) {
  if (!("speechSynthesis" in window)) { setStatus("This browser cannot speak.", true); return; }
  const v = bestVoice();
  if (!v) {
    setStatus("No Bangla voice found. Microsoft Edge has Bangla voices built in, or add Bangla speech in Windows Settings → Time & language → Speech.", true);
    return;
  }
  const u = new SpeechSynthesisUtterance(text);
  u.voice = v; u.lang = v.lang;
  // stop listening while speaking, so the app does not hear itself
  u.onstart = () => { if (listening && rec) { pausedForSpeech = true; rec.stop(); } };
  u.onend = u.onerror = () => { if (pausedForSpeech) { pausedForSpeech = false; startRecognition(); } };
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
}

// ---------- speech in (the other person talks) ----------
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null, listening = false;
function listenStatus(text, isError = false) {
  $("listen-status").textContent = text;
  $("listen-status").classList.toggle("err", isError);
}
function startRecognition() {
  if (!listening) return;
  rec = new SR();
  rec.lang = settings.listenLang;
  rec.continuous = true;
  rec.interimResults = true;
  rec.onresult = (e) => {
    interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) addMessage("them", r[0].transcript.trim());
      else interim += r[0].transcript;
    }
    renderChat();
  };
  rec.onerror = (e) => {
    if (e.error === "not-allowed" || e.error === "service-not-allowed") {
      listening = false; updateListenButton();
      listenStatus("Microphone or speech service blocked. Allow the microphone, or let the other person type.", true);
    } else if (e.error !== "no-speech" && e.error !== "aborted") {
      listenStatus(`Listening problem: ${e.error}`, true);
    }
  };
  rec.onend = () => {
    interim = ""; renderChat();
    if (listening && !pausedForSpeech) { try { rec.start(); } catch { /* already running */ } }
  };
  try { rec.start(); } catch { /* already running */ }
}
function toggleListen() {
  if (!SR) { listenStatus("Listening needs Google Chrome or Microsoft Edge. The other person can type instead.", true); return; }
  listening = !listening;
  updateListenButton();
  if (listening) {
    listenStatus("Listening… the other person can speak now (uses the browser's online speech service).");
    startRecognition();
  } else {
    if (rec) rec.stop();
    listenStatus("");
  }
}
function updateListenButton() {
  $("btn-listen").classList.toggle("on", listening);
  $("btn-listen").setAttribute("aria-pressed", String(listening));
  $("btn-listen").textContent = listening ? "⏹ Stop" : "🎤 Listen";
}

// ---------- phrases ----------
function phraseGroups() { return [...DEFAULT_PHRASES, { group: "আমার", items: myPhrases, mine: true }]; }
function renderPhrases() {
  const groups = phraseGroups();
  settings.phraseGroup = Math.min(settings.phraseGroup, groups.length - 1);
  $("phrase-groups").replaceChildren(...groups.map((g, i) => {
    const b = el("button", { textContent: g.group, className: i === settings.phraseGroup ? "on" : "" });
    b.addEventListener("click", () => { settings.phraseGroup = i; saveSettings(); renderPhrases(); });
    return b;
  }));
  const g = groups[settings.phraseGroup];
  const chips = g.items.map((p, i) => {
    const b = el("button", { className: "chip", textContent: p, title: "Add to my message" });
    b.addEventListener("click", () => { composer.addText(p); renderComposer(); });
    if (!g.mine) return b;
    const del = el("button", { className: "chip", textContent: "×", title: `Delete “${p}”`, ariaLabel: `Delete ${p}` });
    del.addEventListener("click", () => { myPhrases.splice(i, 1); store.set("myPhrases", myPhrases); renderPhrases(); });
    return el("span", { style: "display:inline-flex;gap:2px" }, b, del);
  });
  if (!chips.length) chips.push(el("span", { className: "hint", textContent: "Add your own phrases below." }));
  $("phrases").replaceChildren(...chips);
}
function addPhrase() {
  const input = $("new-phrase"), text = input.value.trim();
  if (!text) return;
  myPhrases.push(text);
  store.set("myPhrases", myPhrases);
  input.value = "";
  settings.phraseGroup = phraseGroups().length - 1;
  saveSettings();
  renderPhrases();
}

// ---------- my signs (teach) ----------
function renderSigns() {
  const list = $("signs-list");
  list.replaceChildren(...customs.signs.map((s, i) => {
    const more = el("button", { textContent: "+ Record more" });
    more.addEventListener("click", () => startTeach(i));
    const del = el("button", { textContent: "Delete" });
    del.addEventListener("click", () => { customs.remove(i); saveSigns(); renderSigns(); });
    return el("li", {}, el("span", { className: "t", textContent: s.text }),
      el("span", { className: "n", textContent: `${s.samples.length} examples` }), more, del);
  }));
}
function saveSigns() { store.set("customSigns", customs.toJSON()); }

function startTeach(index = null) {
  if (!cameraOn) { setStatus("Start the camera first, then record your sign.", true); return; }
  if (recording) return;
  if (index === null) {
    const text = $("teach-text").value.trim();
    if (!text) { setStatus("Write the word for your sign first.", true); $("teach-text").focus(); return; }
    index = customs.signs.findIndex((s) => s.text === text);
    if (index < 0) index = customs.add(text);
    $("teach-text").value = "";
  }
  recording = { index, t0: performance.now() / 1000, count: 0, before: customs.signs[index].samples.length };
  trigger.update(null, 0);
}

function teachStep(features, now) {
  const t = now - recording.t0, banner = $("rec-banner");
  banner.hidden = false;
  $("hold").style.width = "0%";
  if (t < TEACH_COUNTDOWN) {
    banner.textContent = `Get ready: show your sign… ${Math.ceil(TEACH_COUNTDOWN - t)}`;
  } else if (t < TEACH_COUNTDOWN + TEACH_SECONDS) {
    banner.textContent = features ? "● Recording, hold still" : "● Recording: no hand seen!";
    if (features) { customs.addSample(recording.index, features); recording.count += 1; }
    $("hold").style.width = `${Math.round(((t - TEACH_COUNTDOWN) / TEACH_SECONDS) * 100)}%`;
  } else {
    const s = customs.signs[recording.index];
    banner.hidden = true;
    if (recording.count < 5) {
      s.samples.length = recording.before;
      if (!s.samples.length) customs.remove(recording.index);
      setStatus("No hand was seen while recording. Try again with your hand fully in view.", true);
    } else {
      setStatus(`Saved ${recording.count} examples for “${s.text}”. Lower your hand, then show that sign to add the word.`);
    }
    recording = null;
    waitHandDown = true;
    saveSigns();
    renderSigns();
  }
}

// ---------- learn from my words (personal model) ----------
function onLearn(list) {
  learned.add(list);
  store.set("learned", learned.toJSON());
  renderLearn();
}

async function loadPersonal() {
  try {
    const st = await fetch("api/personalize");
    apiOk = st.ok && (st.headers.get("content-type") || "").includes("json");
    if (apiOk && (await st.json()).state !== "ready") { personalModel = null; return; }   // none yet
    const res = await fetch("personal_model.json");
    personalModel = res.ok ? await res.json() : null;
    if (personalModel && personalModel.format !== "bdsl-mlp-v1") personalModel = null;
  } catch { personalModel = null; }
}

function useModel() {
  const data = settings.usePersonal && personalModel ? personalModel : baseModel;
  if (data) classifier = new Classifier(data);
}

function renderLearn() {
  const fresh = Math.max(0, learned.count - settings.learnedAtUpdate);
  $("learn-count").textContent = learned.count
    ? `Saved from your words: ${learned.count} letters of ${learned.signs} signs (${fresh} new since the last update).`
    : "Nothing saved yet. Spell a word and pick it from the suggestions.";
  const info = personalModel && personalModel.personal;
  $("learn-model").textContent = info
    ? `Personal model: trained ${info.date} with ${info.own_samples} of your letters${settings.usePersonal ? " (in use)" : ""}.`
    : "No personal model yet: the app uses the model trained on other people.";
  $("use-personal").checked = settings.usePersonal && !!personalModel;
  $("use-personal").disabled = !personalModel;
  $("btn-learn").disabled = training || !apiOk || learned.count < MIN_LEARNED;
  $("btn-learn").textContent = training ? "Training…" : "Update my model";
  if (!apiOk) learnStatus("Updating needs the app started with: python start.py");
  else if (!training && learned.count < MIN_LEARNED) learnStatus(`Pick at least ${MIN_LEARNED} letters' worth of words first.`);
}
function learnStatus(text, isError = false) {
  $("learn-status").textContent = text;
  $("learn-status").classList.toggle("err", isError);
}

async function updateModel() {
  if (training || !apiOk || learned.count < MIN_LEARNED) return;
  training = true; renderLearn();
  learnStatus("Training your personal model on this computer. This takes a few minutes; you can keep using the app.");
  try {
    const res = await fetch("api/personalize", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ samples: learned.toJSON() }) });
    let st = await res.json();
    if (!res.ok && res.status !== 409) throw new Error(st.error || res.statusText);
    while (st.state === "training") {
      await new Promise((r) => setTimeout(r, 2000));
      st = await (await fetch("api/personalize")).json();
    }
    if (st.state !== "ready") throw new Error(st.message || "training failed");
    await loadPersonal();
    settings.usePersonal = true;
    settings.learnedAtUpdate = learned.count;
    saveSettings();
    useModel();
    learnStatus("Your personal model is ready and in use.");
  } catch (err) {
    learnStatus(`Could not update: ${err.message}`, true);
  } finally {
    training = false; renderLearn();
  }
}

async function forgetLearned() {
  if (training) return;
  if (!confirm("Forget the letters saved from your words and delete your personal model?")) return;
  learned.clear();
  store.set("learned", []);
  settings.learnedAtUpdate = 0; saveSettings();
  if (apiOk) { try { await fetch("api/personalize", { method: "DELETE" }); } catch { /* offline */ } }
  personalModel = null;
  useModel();
  renderLearn();
  learnStatus("Forgotten. The app uses the model trained on other people again.");
}

// ---------- chart ----------
function buildChart(data) {
  $("chart").replaceChildren(...data.classes.map((c) => el("figure", {},
    el("img", { src: `signs/sign_${String(c).padStart(2, "0")}.jpg`, alt: `Sign ${c}`, loading: "lazy" }),
    el("figcaption", { textContent: `${c} · ${data.labels[c]}` }))));
}

// ---------- settings UI ----------
function bindRange(id, key, fmt, after = () => {}) {
  const input = $(id), out = $(`${id}-val`);
  input.value = settings[key];
  const show = () => { out.textContent = fmt(Number(input.value)); };
  input.addEventListener("input", () => { settings[key] = Number(input.value); show(); saveSettings(); after(); });
  show();
}
bindRange("min-conf", "minConf", (v) => `${Math.round(v * 100)}%`);
bindRange("hold-time", "hold", (v) => `${v.toFixed(1)} s`);
bindRange("word-after", "wordAfter", (v) => (v ? `${v.toFixed(1)} s` : "off"));
bindRange("send-after", "sendAfter", (v) => (v ? `${v.toFixed(1)} s` : "off"));
bindRange("sensitivity", "sensitivity", (v) => (v <= 4 ? `strict (${v})` : v >= 7 ? `loose (${v})` : `normal (${v})`),
  () => { if (customs) customs.threshold = settings.sensitivity; });

function applyTextSize() { document.documentElement.style.setProperty("--text-scale", settings.textSize); }
$("text-size").value = settings.textSize;
$("text-size").addEventListener("change", (e) => { settings.textSize = e.target.value; applyTextSize(); saveSettings(); });
applyTextSize();
$("listen-lang").value = settings.listenLang;
$("listen-lang").addEventListener("change", (e) => {
  settings.listenLang = e.target.value; saveSettings();
  if (listening && rec) rec.stop();   // restarts with the new language
});
$("voice").addEventListener("change", (e) => { settings.voiceURI = e.target.value; saveSettings(); });
for (const key of ["digitsOnly", "tracking"]) {
  const box = $(key === "digitsOnly" ? "digits-only" : "tracking");
  box.checked = settings[key];
  box.addEventListener("change", async () => {
    settings[key] = box.checked; saveSettings();
    if (key === "tracking" && landmarker) {
      const old = landmarker; landmarker = null; old.close();
      const fresh = await createLandmarker(settings.tracking ? "VIDEO" : "IMAGE");
      await warmUp(fresh);
      landmarker = fresh;
    }
  });
}
function updateAutoSpeak() {
  $("btn-autospeak").classList.toggle("on", settings.autoSpeak);
  $("btn-autospeak").setAttribute("aria-pressed", String(settings.autoSpeak));
}
updateAutoSpeak();
if ("speechSynthesis" in window) { fillVoices(); speechSynthesis.addEventListener("voiceschanged", fillVoices); }

// ---------- buttons + keys ----------
const on = (id, fn) => $(id).addEventListener("click", () => { if (composer) fn(); });
$("start").addEventListener("click", startCamera);
on("btn-next", () => { composer.commitWord(); renderComposer(); });
on("btn-undo", () => { composer.backspace(); renderComposer(); });
on("btn-clear", () => { composer.clear(); renderComposer(); });
on("btn-send", sendMine);
on("btn-speak-msg", () => speak(composer.message()));
on("btn-autospeak", () => { settings.autoSpeak = !settings.autoSpeak; saveSettings(); updateAutoSpeak(); });
on("btn-clear-chat", () => { chat = []; store.set("chat", chat); renderChat(); });
on("btn-listen", toggleListen);
on("btn-reply", sendReply);
on("btn-add-phrase", addPhrase);
on("btn-teach", () => startTeach());
on("btn-learn", updateModel);
on("btn-forget", forgetLearned);
$("use-personal").addEventListener("change", (e) => {
  settings.usePersonal = e.target.checked; saveSettings(); useModel(); renderLearn();
});
on("btn-help", () => {
  const help = $("help"), open = help.hidden;
  help.hidden = !open;
  $("btn-help").setAttribute("aria-expanded", String(open));
});
// After a click, give focus back to the page, so Space/Enter act on the message, not the button again.
document.addEventListener("click", (e) => { if (e.target.closest("button")) e.target.closest("button").blur(); });

document.addEventListener("keydown", (e) => {
  const tag = e.target.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") {
    if (e.key === "Enter") {
      if (e.target.id === "reply") sendReply();
      else if (e.target.id === "new-phrase") addPhrase();
      else if (e.target.id === "teach-text") startTeach();
    }
    return;
  }
  if (!composer || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === " ") { e.preventDefault(); composer.commitWord(); renderComposer(); }
  else if (e.key === "Enter") { e.preventDefault(); sendMine(); }
  else if (e.key === "Backspace") { e.preventDefault(); composer.backspace(); renderComposer(); }
  else if (e.key === "Escape") { composer.clear(); renderComposer(); }
  else if (/^[1-5]$/.test(e.key)) pickSuggestion(Number(e.key) - 1);
});

renderChat();
load();
