"use strict";
/* Vesper console: hands-free voice call + live clinic dashboard. No build step, no deps. */

const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem("vesper." + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("vesper." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

const S = {
  ws: null, inCall: false, sessionId: null, ready: null,
  mode: store.get("mode", "handsfree"),
  serverState: "offline", handoff: false, userSpeaking: false, pttHeld: false,
  bubble: null, bubbleText: "", gotDelta: false, nextBinaryIsAudio: false,
  doctors: {}, health: null, dash: null, dashRetry: 0, dayISO: null, today: null,
  knownBookings: new Set(), firstSnapshot: true,
  staff: null, turnSentences: [], deskSession: null,
  prefs: { voice: store.get("voice", ""), rate: store.get("rate", 1), sens: store.get("sens", 3), adminKey: store.get("adminKey", "") },
};

/* ------------------------------------------------------------------ helpers */

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
function toast(msg, kind = "") {
  const t = el("div", "toast " + kind, msg);
  $("toasts").appendChild(t);
  setTimeout(() => t.remove(), kind === "err" ? 7000 : 3500);
}
function banner(msg, kind = "") {
  const b = $("banner");
  if (!msg) { b.hidden = true; return; }
  b.textContent = msg; b.className = "banner " + kind; b.hidden = false;
}
function fmtMs(v) {
  if (v === null || v === undefined) return "–";
  return v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(2)} s`;
}
function addDays(iso, n) {
  const d = new Date(iso + "T12:00:00"); d.setDate(d.getDate() + n);
  return d.toISOString().slice(0, 10);
}
function fmtDate(iso) {
  if (!iso) return "";
  if (S.today && iso === S.today) return "Today";
  if (S.today && iso === addDays(S.today, 1)) return "Tomorrow";
  return new Date(iso + "T12:00:00").toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" });
}
function fmtTime(hm) {
  if (!hm) return "";
  const [h, m] = hm.split(":").map(Number);
  return `${((h + 11) % 12) + 1}:${String(m).padStart(2, "0")} ${h < 12 ? "AM" : "PM"}`;
}
const STAGE_RE = /\[[^\]]*\]|\((?=[^()]*\b(?:wait|waiting|pause|reply|response|respond|user|caller|silence|note|end of|listening)\b)[^()]*\)/gi;
function clean(text) { return text.replace(STAGE_RE, "").replace(/[*_`#]+/g, "").replace(/\s{2,}/g, " "); }
function initials(name) { return (name || "?").split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase(); }
function docName(id) { return S.doctors[id]?.name || id || "doctor"; }
function adminHeaders() { return S.prefs.adminKey ? { "X-Admin-Key": S.prefs.adminKey } : {}; }

/* ------------------------------------------------------------- call visuals */

function render() {
  let state = "offline", title = "Ready when you are", sub = "Start a call and speak naturally";
  if (S.inCall) {
    if (S.staff === "joined") { state = Speech.speaking ? "speaking" : S.userSpeaking ? "listening" : "handoff"; title = Speech.speaking ? "Clinic staff is speaking" : S.userSpeaking ? "Listening…" : "You're talking with clinic staff"; sub = "A person from the clinic is on the call"; }
    else if (S.staff === "waiting") { state = S.userSpeaking ? "listening" : "handoff"; title = "Connecting you to clinic staff…"; sub = "Please stay on the line"; }
    else if (S.userSpeaking) { state = "listening"; title = "Listening…"; sub = S.mode === "ptt" ? "Release to send" : "Pause when you're done"; }
    else if (Speech.speaking) { state = "speaking"; title = `${S.agentName || "Ava"} is speaking`; sub = S.mode === "handsfree" ? "Just start talking to interrupt" : "Hold to talk to interrupt"; }
    else if (S.serverState === "transcribing") { state = "thinking"; title = "Got it…"; sub = "Turning your words into text"; }
    else if (S.serverState === "thinking") { state = "thinking"; title = "Thinking…"; sub = "Checking the clinic's schedule"; }
    else if (!S.ready?.done) { state = "thinking"; title = "Connecting…"; sub = ""; }
    else { state = "idle"; title = S.mode === "handsfree" ? "Your turn, go ahead" : "Hold the button and talk"; sub = Mic.active ? "Speak naturally, I'm listening" : "Mic is off, type below"; }
  }
  $("orb").dataset.state = state;
  $("statusTitle").textContent = title;
  $("statusSub").textContent = sub;
}

function setLevel(level) {
  $("meterFill").style.width = `${Math.min(100, level * 100)}%`;
  $("orb").style.setProperty("--level", S.userSpeaking ? level.toFixed(3) : "0");
}

/* ----------------------------------------------------------------- speech out */

const Speech = {
  pending: 0, audio: [], playing: null, voices: [],
  get speaking() { return this.pending > 0 || !!this.playing || this.audio.length > 0; },

  loadVoices() {
    this.voices = speechSynthesis.getVoices().filter((v) => /^en/i.test(v.lang));
    const sel = $("voiceSelect");
    sel.innerHTML = "";
    if (!this.voices.length) { sel.appendChild(el("option", "", "No English voice found (using default)")); return; }
    const best = this.best();
    for (const v of this.voices) {
      const o = el("option", "", `${v.name} · ${v.lang}${v.localService ? "" : " · online"}`);
      o.value = v.name;
      if (v.name === (S.prefs.voice || best?.name)) o.selected = true;
      sel.appendChild(o);
    }
  },
  best() {
    // Natural-sounding voices first: Google's in Chrome, then Apple's premium ones.
    const prefer = [/google uk english female/i, /google us english/i, /samantha|ava|serena|karen|daniel/i, /natural|neural/i];
    for (const re of prefer) { const v = this.voices.find((x) => re.test(x.name)); if (v) return v; }
    return this.voices.find((v) => v.lang === "en-US") || this.voices[0];
  },
  say(text) {
    if (!("speechSynthesis" in window)) return;
    const u = new SpeechSynthesisUtterance(text);
    const voice = this.voices.find((v) => v.name === S.prefs.voice) || this.best();
    if (voice) { u.voice = voice; u.lang = voice.lang; } else { u.lang = "en-US"; }
    u.rate = Number(S.prefs.rate) || 1;
    this.pending++;
    const done = () => { this.pending = Math.max(0, this.pending - 1); render(); };
    u.onend = done; u.onerror = done;
    speechSynthesis.resume();
    speechSynthesis.speak(u);
    render();
  },
  playWav(buf) {
    this.audio.push(new Blob([buf], { type: "audio/wav" }));
    this.next();
  },
  next() {
    if (this.playing || !this.audio.length) { render(); return; }
    const url = URL.createObjectURL(this.audio.shift());
    this.playing = new Audio(url);
    const end = () => { URL.revokeObjectURL(url); this.playing = null; this.next(); };
    this.playing.onended = end; this.playing.onerror = end;
    this.playing.play().catch(end);
    render();
  },
  stop() {
    this.audio = [];
    if (this.playing) { this.playing.pause(); this.playing = null; }
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    this.pending = 0;
    render();
  },
};

/* ------------------------------------------------- mic capture + voice detection */

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(1024); this.n = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch) for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === this.buf.length) { this.port.postMessage(this.buf.slice(0)); this.n = 0; }
    }
    return true;
  }
}
registerProcessor("vesper-capture", Capture);`;

const SENS_MULT = [0, 4.5, 3.6, 2.8, 2.2, 1.7];
const SENS_MIN = [0, 0.02, 0.014, 0.009, 0.006, 0.004];
const SENS_NAME = ["", "Low", "Below normal", "Normal", "High", "Very high"];

const Mic = {
  active: false, ctx: null, stream: null, nodes: [],
  vad: { speaking: false, voiced: 0, silent: 0, dur: 0, floor: 0.004, chunks: [], preroll: [], prerollMs: 0 },

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    const src = this.ctx.createMediaStreamSource(this.stream);
    const mute = this.ctx.createGain(); mute.gain.value = 0;
    let node;
    if (this.ctx.audioWorklet) {
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
      await this.ctx.audioWorklet.addModule(url);
      node = new AudioWorkletNode(this.ctx, "vesper-capture");
      node.port.onmessage = (e) => this.onFrame(e.data);
    } else {
      node = this.ctx.createScriptProcessor(2048, 1, 1);
      node.onaudioprocess = (e) => this.onFrame(new Float32Array(e.inputBuffer.getChannelData(0)));
    }
    src.connect(node); node.connect(mute); mute.connect(this.ctx.destination);
    this.nodes = [src, node, mute];
    this.active = true;
  },

  stop() {
    this.active = false;
    this.nodes.forEach((n) => { try { n.disconnect(); } catch { /* already gone */ } });
    this.stream?.getTracks().forEach((t) => t.stop());
    this.ctx?.close().catch(() => {});
    this.ctx = null; this.stream = null; this.nodes = [];
    Object.assign(this.vad, { speaking: false, voiced: 0, silent: 0, dur: 0, chunks: [], preroll: [], prerollMs: 0 });
    S.userSpeaking = false; setLevel(0);
  },

  onFrame(f32) {
    if (!this.ctx) return;
    let sum = 0;
    for (let i = 0; i < f32.length; i++) sum += f32[i] * f32[i];
    const rms = Math.sqrt(sum / f32.length);
    const ms = (f32.length / this.ctx.sampleRate) * 1000;
    setLevel(Math.min(1, rms * 14));
    if (!S.inCall) return;

    if (S.mode === "ptt") {
      if (S.pttHeld) { this.vad.chunks.push(f32); this.vad.dur += ms; }
      return;
    }

    const v = this.vad, sens = Number(S.prefs.sens) || 3;
    let thr = Math.max(v.floor * SENS_MULT[sens], SENS_MIN[sens]);
    if (Speech.speaking) thr *= 2.2; // echo guard: the agent's own voice leaks into the mic

    if (!v.speaking) {
      v.preroll.push(f32); v.prerollMs += ms;
      while (v.prerollMs > 400 && v.preroll.length > 1) { v.preroll.shift(); v.prerollMs -= ms; }
      if (rms > thr) v.voiced += ms;
      else { v.voiced = 0; v.floor = Math.min(0.05, v.floor * 0.97 + rms * 0.03); }
      if (v.voiced >= (Speech.speaking ? 260 : 140)) this.begin();
    } else {
      v.chunks.push(f32); v.dur += ms;
      v.silent = rms < thr * 0.65 ? v.silent + ms : 0;
      if (v.silent >= 800 || v.dur > 15000) this.end();
    }
  },

  begin() {
    const v = this.vad;
    v.speaking = true; v.chunks = v.preroll.slice(); v.dur = v.prerollMs; v.silent = 0;
    v.preroll = []; v.prerollMs = 0; v.voiced = 0;
    bargeIn();
    S.userSpeaking = true; render();
  },

  end(force = false) {
    const v = this.vad;
    const speechMs = v.dur - v.silent;
    const chunks = v.chunks;
    v.speaking = false; v.chunks = []; v.dur = 0; v.silent = 0;
    S.userSpeaking = false; render();
    if (!force && speechMs < 350) return; // a click or a cough
    if (!chunks.length || !this.ctx) return;
    sendUtterance(encodeWav(chunks, this.ctx.sampleRate));
  },
};

function encodeWav(chunks, inRate, outRate = 16000) {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const ratio = inRate / outRate;
  const outLen = Math.floor(total / ratio);
  const pcm = new Int16Array(outLen);
  let ci = 0, off = 0, pos = 0;
  const next = () => { while (ci < chunks.length && off >= chunks[ci].length) { ci++; off = 0; } return ci < chunks.length ? chunks[ci][off++] : 0; };
  for (let i = 0; i < outLen; i++) {
    const end = (i + 1) * ratio; let acc = 0, n = 0;
    while (pos < end) { acc += next(); n++; pos++; }
    const s = Math.max(-1, Math.min(1, n ? acc / n : 0));
    pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const buf = new ArrayBuffer(44 + pcm.byteLength), dv = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => dv.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); dv.setUint32(4, 36 + pcm.byteLength, true); w(8, "WAVE"); w(12, "fmt ");
  dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
  dv.setUint32(24, outRate, true); dv.setUint32(28, outRate * 2, true); dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true); w(36, "data"); dv.setUint32(40, pcm.byteLength, true);
  new Int16Array(buf, 44).set(pcm);
  return buf;
}

/* ----------------------------------------------------------------- transcript */

function hideEmpty() { $("emptyHint")?.remove(); }
function scrollDown() { const t = $("transcript"); t.scrollTop = t.scrollHeight; }

function addMsg(role, text) {
  hideEmpty();
  const m = el("div", "msg " + role);
  m.appendChild(el("div", "who", role === "caller" ? "You" : role === "staff" ? "Clinic staff" : (S.agentName || "Ava")));
  m.appendChild(el("div", "bubble", text));
  $("transcript").appendChild(m); scrollDown();
  return m;
}
function addEvent(kind, strong, rest = "") {
  hideEmpty();
  const e = el("div", "event " + kind);
  e.appendChild(el("span", "dot"));
  const span = el("span");
  if (strong) span.appendChild(el("b", "", strong));
  if (rest) span.appendChild(document.createTextNode(" " + rest));
  e.appendChild(span);
  $("transcript").appendChild(e); scrollDown();
}
function agentBubble() {
  if (!S.bubble) { S.bubble = addMsg("agent", ""); S.bubble.classList.add("streaming"); S.bubbleText = ""; }
  return S.bubble;
}
function appendAgent(text) {
  const b = agentBubble();
  S.bubbleText += text;
  b.querySelector(".bubble").textContent = clean(S.bubbleText).trim();
  scrollDown();
}
function finishBubble(cut = false) {
  if (!S.bubble) { S.turnSentences = []; return; }
  if (!cut && S.turnSentences.length) {
    // Show exactly what was spoken (the server strips anything that shouldn't be said).
    S.bubbleText = S.turnSentences.join(" ");
    S.bubble.querySelector(".bubble").textContent = S.bubbleText;
  }
  S.turnSentences = [];
  S.bubble.classList.remove("streaming");
  if (cut) S.bubble.classList.add("cut");
  if (!S.bubbleText.trim() && !cut) S.bubble.remove();
  S.bubble = null; S.bubbleText = "";
}
function addLatency(m) {
  const row = el("div", "latency");
  const chip = (label, v, goodBelow) => {
    if (v === null || v === undefined) return;
    const c = el("span", v < goodBelow ? "good" : v > goodBelow * 2.5 ? "slow" : "", `${label} ${fmtMs(v)}`);
    row.appendChild(c);
  };
  if (m.provider) row.appendChild(el("span", "", m.provider));
  chip("stt", m.stt_ms, 600);
  chip("first words", m.first_sentence_ms, 900);
  chip("total", m.total_ms, 2500);
  $("transcript").appendChild(row); scrollDown();
}

function describeTool(name, argsRaw, r) {
  let a = {};
  try { a = JSON.parse(argsRaw || "{}"); } catch { /* model sent bad JSON; result says so */ }
  if (r?.error) return ["warn", "Tool error:", `${name.replaceAll("_", " ")} · ${r.error}`];
  switch (name) {
    case "list_doctors": return ["", "Looked up doctors", `${r.doctors?.length ?? 0} available`];
    case "check_availability": {
      const n = r.free_times?.length ?? 0;
      const first = n ? ` · first ${fmtTime(r.free_times[0])}` : "";
      return ["", `Checked ${docName(a.doctor_id)}`, `${fmtDate(a.date)} → ${n} free slot${n === 1 ? "" : "s"}${first}`];
    }
    case "book_appointment": return ["ok", `Booked #${r.booking_id}`, `${r.doctor} · ${fmtDate(r.date)} · ${fmtTime(r.time)}`];
    case "cancel_appointment": return ["ok", `Cancelled #${r.booking_id}`, ""];
    case "handoff_to_human": return null; // the handoff event itself shows this
    case "search_knowledge": {
      if (!r.found) return ["warn", "Knowledge base:", `nothing relevant for “${a.query ?? ""}” — no guessing`];
      const srcs = [...new Set((r.passages || []).map((p) => p.source))];
      return ["", "Searched knowledge base", `${srcs.join(" · ")}`];
    }
    default: return ["", name, ""];
  }
}

/* ----------------------------------------------------------------- websocket */

function wsURL(path) { return (location.protocol === "https:" ? "wss://" : "ws://") + location.host + path; }

function connectCall() {
  let resolveReady;
  S.ready = new Promise((r) => { resolveReady = r; });
  S.ready.done = false;
  const ws = new WebSocket(wsURL("/ws/call"));
  ws.binaryType = "arraybuffer";
  S.ws = ws;
  const ping = setInterval(() => ws.readyState === 1 && ws.send(JSON.stringify({ type: "ping" })), 20000);

  ws.onmessage = (msg) => {
    if (msg.data instanceof ArrayBuffer) { Speech.playWav(msg.data); return; }
    const e = JSON.parse(msg.data);
    if (["agent_delta", "agent_text", "turn_metrics", "error", "interrupted", "handoff"].includes(e.type)
        || (e.type === "transcript" && !e.text)) gotReply();
    switch (e.type) {
      case "ready":
        S.sessionId = e.session_id; S.agentName = e.agent_name;
        S.ready.done = true; resolveReady(); break;
      case "state":
        S.serverState = e.state; break;
      case "turn_start":
        finishBubble(); S.gotDelta = false; break;
      case "transcript":
        if (e.text) addMsg("caller", e.text);
        else if (e.dropped === "noise" && S.mode === "ptt") addEvent("", "Didn't catch that,", "please try again");
        break;
      case "agent_delta":
        S.gotDelta = true; appendAgent(e.text); break;
      case "agent_text":
        S.turnSentences.push(e.text);
        if (!S.gotDelta) appendAgent((S.bubbleText ? " " : "") + e.text);
        if (S.health?.tts === "none") Speech.say(e.text);
        break;
      case "tool": {
        const d = describeTool(e.name, e.arguments, e.result);
        if (d) addEvent(...d);
        break;
      }
      case "interrupted":
        Speech.stop(); finishBubble(true); break;
      case "handoff":
        S.staff = "waiting";
        addEvent("warn", "Transferring to clinic staff", e.reason === "llm_unavailable" ? "AI models unreachable" : e.reason);
        if (e.reason === "llm_unavailable") banner("All AI models are unreachable right now (see the log or run a system check). Staff can take this call from the Staff desk.", "error");
        break;
      case "staff_joined":
        S.staff = "joined"; Speech.stop(); finishBubble();
        addEvent("ok", "Clinic staff joined the call", ""); break;
      case "staff_text":
        finishBubble(); addMsg("staff", e.text);
        if (S.health?.tts === "none") Speech.say(e.text);
        break;
      case "staff_left":
        S.staff = null; banner("");
        addEvent("", `${S.agentName || "Ava"} is back on the call`, ""); break;
      case "turn_metrics":
        finishBubble(); addLatency(e); break;
      case "error":
        if (["stt_failed", "llm_failed"].includes(e.code)) { banner(e.message, "error"); runDiagnostics(); }
        else toast(e.message, "err");
        break;
    }
    render();
  };
  const connectTimer = setTimeout(() => {
    if (!S.ready.done && S.ws === ws) {
      banner("Couldn't connect the call. Is the server still running in your terminal? Then reload this page.", "error");
    }
  }, 6000);
  ws.onclose = () => {
    clearTimeout(connectTimer);
    clearInterval(ping);
    if (S.inCall && S.ws === ws) { toast("Call disconnected", "err"); endCall(); }
  };
  ws.onerror = () => { if (!S.ready.done) toast("Could not reach the Vesper server", "err"); };
}

function send(obj) { if (S.ws?.readyState === 1) S.ws.send(JSON.stringify(obj)); }

let replyTimer = null;
function expectReply(seconds = 25) {
  clearTimeout(replyTimer);
  if (S.staff) return; // a person answers at their own pace
  replyTimer = setTimeout(() => {
    if (!S.inCall) return;
    banner(`No reply after ${seconds} seconds. Running a system check to find out why…`, "error");
    runDiagnostics();
  }, seconds * 1000);
}
function gotReply() { clearTimeout(replyTimer); }

function bargeIn() {
  if (Speech.speaking || S.serverState === "thinking" || S.bubble) {
    Speech.stop(); send({ type: "interrupt" });
  }
}

function sendUtterance(wav) {
  if (S.ws?.readyState !== 1) return;
  S.ws.send(wav);
  send({ type: "end_of_utterance", filename: "utterance.wav" });
  expectReply();
  S.serverState = "transcribing"; render();
}

function sendText(text) {
  text = text.trim();
  if (!text || S.ws?.readyState !== 1) return;
  bargeIn();
  addMsg("caller", text);
  send({ type: "text", text });
  expectReply();
}

async function startCall() {
  if (S.inCall) return;
  S.inCall = true; S.staff = null; S.serverState = "idle";
  banner(""); hideEmpty();
  const btn = $("callBtn");
  btn.classList.replace("primary", "danger"); btn.querySelector("span").textContent = "End call";
  $("textInput").disabled = false; $("sendBtn").disabled = false;
  render();
  try {
    await Mic.start();
  } catch (err) {
    toast("Microphone unavailable, so this call is text only. " + (err?.message || ""), "err");
  }
  connectCall();
  addEvent("", "Call started", new Date().toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit" }));
  render();
  return S.ready;
}

function endCall() {
  if (!S.inCall) return;
  S.inCall = false;
  gotReply();
  const ws = S.ws; S.ws = null; ws?.close();
  Mic.stop(); Speech.stop(); finishBubble();
  S.serverState = "offline";
  const btn = $("callBtn");
  btn.classList.replace("danger", "primary"); btn.querySelector("span").textContent = "Start call";
  $("textInput").disabled = true; $("sendBtn").disabled = true;
  addEvent("", "Call ended", "");
  render();
}

/* ------------------------------------------------------------- system check */

let diagRunning = false;
async function runDiagnostics() {
  if (diagRunning) return;
  diagRunning = true;
  const box = $("diag");
  box.hidden = false; box.innerHTML = "";
  const head = el("div", "diag-head");
  head.appendChild(el("b", "", "System check"));
  const close = el("button", "", "×"); close.title = "Close"; close.onclick = () => { box.hidden = true; };
  head.appendChild(close);
  box.appendChild(head);
  const ul = el("ul"); box.appendChild(ul);
  ul.appendChild(el("li", "run", "Testing each model and the speech-to-text key (takes a few seconds)…"));
  try {
    const r = await fetch("/api/diagnostics", { headers: adminHeaders() });
    if (r.status === 401) throw new Error("Admin key needed: add it in Settings.");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const d = await r.json();
    ul.innerHTML = "";
    ul.appendChild(el("li", d.ok ? "ok" : "bad", d.summary));
    for (const p of d.providers) {
      const li = el("li", p.chat?.ok ? (p.tools?.ok ? "ok" : "bad") : "bad");
      const span = el("span");
      span.appendChild(el("b", "", `${p.name} `)); span.appendChild(el("code", "", p.model));
      const parts = [];
      if (p.chat) parts.push(p.chat.ok ? `chat ok (${fmtMs(p.chat.ms)})` : p.chat.detail);
      if (p.tools) parts.push(p.tools.ok ? `tool calling ok` : p.tools.detail);
      span.appendChild(document.createTextNode(" · " + parts.join(" · ")));
      li.appendChild(span); ul.appendChild(li);
    }
    const stt = d.speech_to_text;
    const li = el("li", stt.ok ? "ok" : "bad");
    const span = el("span"); span.appendChild(el("b", "", "speech-to-text ")); span.appendChild(document.createTextNode("· " + stt.detail));
    li.appendChild(span); ul.appendChild(li);
  } catch (err) {
    ul.innerHTML = ""; ul.appendChild(el("li", "bad", "System check failed: " + err.message));
  } finally {
    diagRunning = false;
  }
}

/* ----------------------------------------------------------------- dashboard */

function connectDashboard() {
  const q = S.prefs.adminKey ? `?key=${encodeURIComponent(S.prefs.adminKey)}` : "";
  const ws = new WebSocket(wsURL("/ws/dashboard" + q));
  S.dash = ws;
  ws.onopen = () => { S.dashRetry = 0; };
  ws.onmessage = (msg) => {
    const e = JSON.parse(msg.data);
    if (e.type === "snapshot") { applySnapshot(e); return; }
    if (e.type === "staff_error") { toast(e.message, "err"); return; }
    if (e.type === "transcript" && e.session_id === S.deskSession) addDeskLine(e);
    addActivity(e);
    if (e.type === "booking_created") toast(`New booking: ${e.booking.patient_name} with ${e.doctor}, ${fmtDate(e.booking.date)} ${fmtTime(e.booking.time)}`, "ok");
  };
  ws.onclose = (ev) => {
    if (S.dash !== ws) return;
    if (ev.code === 4401) {
      $("schedule").innerHTML = "";
      $("schedule").appendChild(el("div", "muted pad", "This server needs an admin key. Add it in Settings to see the schedule."));
      return;
    }
    const wait = Math.min(10000, 800 * 2 ** S.dashRetry++);
    setTimeout(connectDashboard, wait);
  };
}

function staffSend(cmd) {
  if (S.dash?.readyState === 1) S.dash.send(JSON.stringify(cmd));
  else toast("Dashboard is reconnecting, try again in a second", "err");
}

function addDeskLine(line) {
  const box = $("deskLines");
  const who = { caller: "Caller", agent: S.agentName || "Ava", staff: "You", system: "" }[line.speaker] ?? line.speaker;
  const d = el("div", "dl " + line.speaker);
  if (who) d.appendChild(el("b", "", who));
  d.appendChild(document.createTextNode(line.text));
  box.appendChild(d); box.scrollTop = box.scrollHeight;
}

function renderDesk(queue) {
  const desk = $("desk");
  const joined = queue.find((q) => q.session_id === S.deskSession && q.state === "joined");
  if (S.deskSession && !joined) { S.deskSession = null; $("deskCall").hidden = true; }
  desk.hidden = queue.length === 0;
  const waiting = queue.filter((q) => q.state === "waiting");
  $("deskCount").textContent = joined ? "On a call" : `${waiting.length} waiting`;
  const box = $("deskQueue");
  box.innerHTML = "";
  for (const q of queue) {
    if (q.session_id === S.deskSession) continue;
    const item = el("div", "q-item");
    const info = el("div");
    const mins = Math.max(0, Math.round((Date.now() / 1000 - q.since) / 60));
    info.appendChild(el("b", "", q.state === "joined" ? "Call with another staff member" : `Caller waiting · ${mins ? mins + " min" : "just now"}`));
    info.appendChild(el("div", "muted", `Reason: ${q.reason === "llm_unavailable" ? "AI models unreachable" : q.reason}`));
    const last = [...q.transcript].reverse().find((l) => l.speaker === "caller");
    if (last) info.appendChild(el("div", "last", `“${last.text}”`));
    item.appendChild(info);
    if (q.state === "waiting") {
      const join = el("button", "btn primary", "Join call");
      join.onclick = () => {
        S.deskSession = q.session_id;
        $("deskLines").innerHTML = "";
        q.transcript.forEach(addDeskLine);
        $("deskCall").hidden = false;
        staffSend({ type: "staff_join", session_id: q.session_id });
        setTimeout(() => $("deskInput").focus(), 50);
      };
      item.appendChild(join);
    }
    box.appendChild(item);
  }
}

const ACT_ICONS = { knowledge_search: "📚", staff_update: "🧑‍⚕️", call_started: "📞", call_ended: "⏹", tool: "🛠", booking_created: "✅", booking_cancelled: "✖", handoff: "🙋", transcript: "💬", turn_metrics: "⏱" };

function addActivity(e) {
  let strong = "", rest = "";
  const who = e.session_id ? `call ${e.session_id.slice(0, 4)}` : "";
  switch (e.type) {
    case "call_started": strong = "Call started"; rest = who; break;
    case "call_ended": strong = "Call ended"; rest = who + (e.handed_off ? " · handed off" : ""); break;
    case "transcript": if (e.speaker === "system") return;
      strong = { caller: "Caller:", staff: "Staff:" }[e.speaker] || `${S.agentName || "Ava"}:`; rest = e.text; break;
    case "tool": if (["book_appointment", "cancel_appointment", "search_knowledge"].includes(e.name)) return;
      strong = e.name.replaceAll("_", " "); rest = e.result?.error ? `error · ${e.result.error}` : (e.result?.free_times ? `${e.result.free_times.length} free slots` : ""); break;
    case "booking_created": strong = `Booked #${e.booking.id}`; rest = `${e.booking.patient_name} · ${e.doctor} · ${fmtDate(e.booking.date)} ${fmtTime(e.booking.time)}`; break;
    case "booking_cancelled": strong = `Cancelled #${e.booking_id}`; break;
    case "knowledge_search": strong = e.grounded ? "Knowledge search" : "Knowledge search · no answer";
      rest = `“${e.query}”${e.sources?.length ? " → " + e.sources.join(", ") : ""} · ${fmtMs(e.latency_ms)}`; break;
    case "handoff": strong = "Handoff to staff"; rest = e.reason === "llm_unavailable" ? "AI models unreachable" : e.reason; break;
    case "staff_update": strong = { waiting: "Caller waiting for staff", joined: "Staff joined a call", released: "Call handed back to agent", ended: "Waiting caller hung up" }[e.state] || "Staff desk"; break;
    case "turn_metrics": strong = `Reply in ${fmtMs(e.first_sentence_ms)}`; rest = e.provider || ""; break;
    default: return;
  }
  const ul = $("activity");
  ul.querySelector(".pad")?.remove();
  const li = el("li", "a");
  const t = new Date((e.ts || Date.now() / 1000) * 1000);
  li.appendChild(el("time", "", t.toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })));
  li.appendChild(el("span", "ic", ACT_ICONS[e.type] || "•"));
  const txt = el("span", "t"); txt.appendChild(el("b", "", strong));
  if (rest) txt.appendChild(el("span", "", " " + rest));
  txt.title = `${strong} ${rest}`;
  li.appendChild(txt);
  ul.prepend(li);
  while (ul.children.length > 60) ul.lastChild.remove();
}

function applySnapshot(s) {
  S.today = s.date;
  if (!S.dayISO) { S.dayISO = s.date; $("dayPicker").value = s.date; }
  $("clinicName").textContent = s.clinic_name + " · voice receptionist";
  renderProviders(s.providers);
  renderMetrics(s.metrics, s.live_calls);
  renderDesk(s.staff_queue || []);
  const fresh = renderBookings(s.bookings);
  if (S.dayISO === s.date) renderSchedule(s.schedule, fresh);
  else loadSchedule(S.dayISO, fresh);
  S.firstSnapshot = false;
}

async function loadSchedule(day, fresh = new Set()) {
  try {
    const r = await fetch(`/api/schedule?day=${day}`, { headers: adminHeaders() });
    if (!r.ok) throw new Error(r.status === 401 ? "Admin key needed (Settings)" : `HTTP ${r.status}`);
    renderSchedule((await r.json()).schedule, fresh);
  } catch (err) {
    $("schedule").innerHTML = ""; $("schedule").appendChild(el("div", "muted pad", "Couldn't load schedule: " + err.message));
  }
}

function renderSchedule(schedule, fresh = new Set()) {
  const root = $("schedule");
  root.innerHTML = "";
  if (!schedule?.length || !schedule[0].slots.length) {
    root.appendChild(el("div", "muted pad", "Clinic closed on this day.")); return;
  }
  const n = schedule[0].slots.length;
  const grid = el("div", "sched-grid");
  grid.style.gridTemplateColumns = `150px repeat(${n}, minmax(24px, 1fr))`;
  grid.appendChild(el("div"));
  for (const s of schedule[0].slots) grid.appendChild(el("div", "sched-head", s.time.endsWith(":00") ? s.time.slice(0, 2) : ""));
  for (const row of schedule) {
    const d = el("div", "doc");
    d.appendChild(el("b", "", row.doctor.name)); d.appendChild(el("span", "", row.doctor.specialty));
    grid.appendChild(d);
    for (const s of row.slots) {
      const c = el("div", "cell " + s.status, s.status === "booked" ? initials(s.patient) : "");
      c.title = s.status === "booked"
        ? `${row.doctor.name} · ${fmtTime(s.time)} · ${s.patient} (#${s.booking_id})`
        : `${row.doctor.name} · ${fmtTime(s.time)} · ${s.status}`;
      if (s.booking_id && fresh.has(s.booking_id)) c.classList.add("flash");
      grid.appendChild(c);
    }
  }
  root.appendChild(grid);
}

function renderBookings(list) {
  const ul = $("bookings"), fresh = new Set();
  ul.innerHTML = "";
  const sorted = [...(list || [])].sort((a, b) => b.created_at.localeCompare(a.created_at));
  $("bookingCount").textContent = sorted.length ? `${sorted.filter((b) => b.status === "booked").length} active` : "";
  if (!sorted.length) { ul.appendChild(el("li", "muted pad", "No bookings yet. Book one on a call.")); return fresh; }
  for (const b of sorted.slice(0, 30)) {
    const isNew = !S.firstSnapshot && !S.knownBookings.has(b.id);
    if (isNew) fresh.add(b.id);
    S.knownBookings.add(b.id);
    const li = el("li", "item" + (isNew ? " new" : "") + (b.status !== "booked" ? " cancelled" : ""));
    li.appendChild(el("div", "avatar", initials(b.patient_name)));
    const main = el("div", "b-main");
    main.appendChild(el("b", "", b.patient_name));
    main.appendChild(el("span", "", `${docName(b.doctor_id)} · ${fmtDate(b.date)}, ${fmtTime(b.time)}`));
    li.appendChild(main);
    li.appendChild(el("div", "b-id", `#${b.id}`));
    ul.appendChild(li);
  }
  return fresh;
}

function renderMetrics(m, live) {
  const lat = m?.latency || {}, c = m?.counters || {};
  const first = lat.first_sentence_ms, stt = lat.stt_ms;
  $("mFirst").textContent = first ? fmtMs(first.p50_ms) : "–";
  $("mFirstP95").textContent = first ? `p95 ${fmtMs(first.p95_ms)} · ${first.count} turns` : "no turns yet";
  $("mStt").textContent = stt ? fmtMs(stt.p50_ms) : "–";
  $("mSttP95").textContent = stt ? `p95 ${fmtMs(stt.p95_ms)}` : "no voice turns yet";
  $("mTurns").textContent = c.turns || 0;
  $("mBarge").textContent = `${c.barge_ins || 0} interruptions`;
  $("mLive").textContent = (live || []).length;
  $("mHandoff").textContent = `${c.handoffs || 0} handoffs`;
}

function renderProviders(list) {
  const box = $("providers");
  box.innerHTML = "";
  for (const p of list || []) {
    const pill = el("span", "pill" + (p.available ? "" : " down"));
    pill.appendChild(el("i")); pill.appendChild(document.createTextNode(p.name));
    pill.title = p.available ? "Available" : "Cooling down after errors or rate limits";
    box.appendChild(pill);
  }
  if (S.health && !S.health.voice_input) {
    const pill = el("span", "pill down"); pill.appendChild(el("i")); pill.appendChild(document.createTextNode("voice input off"));
    pill.title = "Set GROQ_API_KEY to enable speech-to-text"; box.appendChild(pill);
  }
}

/* ----------------------------------------------------------------- wiring */

function setMode(mode) {
  S.mode = mode; store.set("mode", mode);
  document.querySelectorAll(".seg").forEach((b) => {
    const on = b.dataset.mode === mode;
    b.classList.toggle("active", on); b.setAttribute("aria-checked", String(on));
  });
  $("pttBtn").hidden = mode !== "ptt";
  render();
}

function pttDown() {
  if (!S.inCall || S.mode !== "ptt" || S.pttHeld || !Mic.active) return;
  bargeIn();
  S.pttHeld = true; S.userSpeaking = true;
  Mic.vad.chunks = []; Mic.vad.dur = 0;
  $("pttBtn").classList.add("holding"); render();
}
function pttUp() {
  if (!S.pttHeld) return;
  S.pttHeld = false;
  $("pttBtn").classList.remove("holding");
  Mic.vad.silent = 0;
  Mic.end();
}

function init() {
  setMode(S.mode);
  $("callBtn").onclick = () => (S.inCall ? endCall() : startCall());
  document.querySelectorAll(".seg").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
  const ptt = $("pttBtn");
  ptt.addEventListener("pointerdown", pttDown);
  ptt.addEventListener("pointerup", pttUp);
  ptt.addEventListener("pointerleave", pttUp);
  // Space is the push-to-talk key. Browsers also use Space to press whatever button has
  // focus (e.g. "End call" right after you clicked it), so swallow it everywhere except
  // text fields, and drop focus from buttons after mouse clicks.
  const typing = () => ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space" || typing()) return;
    e.preventDefault(); e.stopPropagation();
    if (!e.repeat) pttDown();
  }, true);
  document.addEventListener("keyup", (e) => {
    if (e.code !== "Space" || typing()) return;
    e.preventDefault(); e.stopPropagation();
    pttUp();
  }, true);
  document.addEventListener("click", (e) => {
    const b = e.target.closest?.("button");
    if (b && e.detail > 0) b.blur(); // mouse click, not keyboard
  });

  $("composer").onsubmit = (e) => { e.preventDefault(); sendText($("textInput").value); $("textInput").value = ""; };
  document.querySelectorAll(".suggestion").forEach((chip) => (chip.onclick = async () => {
    const text = chip.textContent;
    if (!S.inCall) { await startCall(); await S.ready; await new Promise((r) => setTimeout(r, 400)); }
    sendText(text);
  }));

  document.querySelectorAll("#dayTabs .tab").forEach((t) => (t.onclick = () => {
    if (!S.today) return;
    document.querySelectorAll("#dayTabs .tab").forEach((x) => x.classList.toggle("active", x === t));
    S.dayISO = addDays(S.today, Number(t.dataset.offset));
    $("dayPicker").value = S.dayISO;
    loadSchedule(S.dayISO);
  }));
  $("dayPicker").onchange = (e) => {
    if (!e.target.value) return;
    S.dayISO = e.target.value;
    document.querySelectorAll("#dayTabs .tab").forEach((x) => x.classList.toggle("active", addDays(S.today, Number(x.dataset.offset)) === S.dayISO));
    loadSchedule(S.dayISO);
  };

  // settings
  $("deskReply").onsubmit = (e) => {
    e.preventDefault();
    const text = $("deskInput").value.trim();
    if (!text || !S.deskSession) return;
    staffSend({ type: "staff_say", session_id: S.deskSession, text });
    $("deskInput").value = "";
  };
  document.querySelectorAll(".chip.quick").forEach((c) => (c.onclick = () => {
    if (S.deskSession) staffSend({ type: "staff_say", session_id: S.deskSession, text: c.textContent });
  }));
  $("deskRelease").onclick = () => {
    if (!S.deskSession) return;
    staffSend({ type: "staff_release", session_id: S.deskSession });
    S.deskSession = null; $("deskCall").hidden = true;
  };
  $("openSettings").onclick = () => $("settings").showModal();
  $("runDiag").onclick = () => { $("settings").close(); runDiagnostics(); };
  $("rate").value = S.prefs.rate; $("rateLabel").textContent = `${Number(S.prefs.rate).toFixed(2)}×`;
  $("sens").value = S.prefs.sens; $("sensLabel").textContent = SENS_NAME[S.prefs.sens];
  $("adminKey").value = S.prefs.adminKey;
  $("voiceSelect").onchange = (e) => { S.prefs.voice = e.target.value; store.set("voice", e.target.value); };
  $("rate").oninput = (e) => { S.prefs.rate = Number(e.target.value); store.set("rate", S.prefs.rate); $("rateLabel").textContent = `${S.prefs.rate.toFixed(2)}×`; };
  $("sens").oninput = (e) => { S.prefs.sens = Number(e.target.value); store.set("sens", S.prefs.sens); $("sensLabel").textContent = SENS_NAME[S.prefs.sens]; };
  $("adminKey").onchange = (e) => {
    S.prefs.adminKey = e.target.value.trim(); store.set("adminKey", S.prefs.adminKey);
    const old = S.dash; S.dash = null; old?.close(); connectDashboard();
  };

  if ("speechSynthesis" in window) {
    Speech.loadVoices();
    speechSynthesis.onvoiceschanged = () => Speech.loadVoices();
  }

  Promise.all([
    fetch("/health").then((r) => r.json()).then((h) => { S.health = h; renderProviders(h.llm_providers); }),
    fetch("/api/doctors").then((r) => r.json()).then((d) => { for (const doc of d.doctors) S.doctors[doc.id] = doc; }),
  ]).catch(() => toast("Could not reach the Vesper server", "err")).finally(connectDashboard);

  setInterval(render, 500); // keeps speaking/idle state honest when speech events are flaky
  render();
}

init();
