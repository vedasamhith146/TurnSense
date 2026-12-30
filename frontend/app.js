/* TurnSense V2 — Real-Time WebSocket Mic Streaming, Scenario Replay & Benchmark Explorer */

const state = {
  ws: null,
  recording: false,
  audioCtx: null,
  mediaStream: null,
  processor: null,
  recognition: null,
  history: [],          // rolling 120 points for timeline canvas
  rmsHistory: [],       // rolling 120 points for waveform canvas
  replayTimer: null,
  activeScenarioId: null,
  benchmarksLoaded: false,
  insightsLoaded: false,
};

// --- Tab Navigation ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    document.getElementById(`tab-${target}`).classList.add("active");
    if (target === "benchmarks" && !state.benchmarksLoaded) loadBenchmarks();
    if (target === "insights") loadInsights();
  });
});

// --- Health & Initial Boot ---
async function boot() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    document.getElementById("healthText").textContent =
      `Engine Ready • v${h.version} • ${h.config.sample_rate / 1000}kHz`;
  } catch {
    document.getElementById("healthText").textContent = "Server Offline";
  }

  await loadScenarios();
  await loadRealClips();
  drawTimeline();
  drawWaveform();
}

async function loadRealClips() {
  try {
    const res = await fetch("/api/v3/real-clips");
    if (!res.ok) return;
    const clips = await res.json();
    const container = document.getElementById("realClipButtons");
    if (!clips.length) {
      document.getElementById("realClipsBar").style.display = "none";
      return;
    }
    const filter = document.getElementById("clipSet");
    if (!clips.some(c => c.id.startsWith("panel_"))) filter.value = "original";
    filter.onchange = () => {
      clipRequest++;
      container.replaceChildren();
      document.getElementById("v3ClipVerdict").classList.add("hidden");
      const active = clips.filter(c => filter.value === "original" ? !c.id.startsWith("panel_")
        : c.id.startsWith("panel_") && c.language === filter.value);
      active.forEach((c,index) => {
        const btn = document.createElement("button");
        btn.className = "pill-btn";
        const tag = c.expected_complete ? "Complete" : "Incomplete";
        btn.textContent = (index+1) + " · " + c.language.toUpperCase() + " · " + tag + " · " + (c.duration_ms/1000).toFixed(1) + " s";
        btn.addEventListener("click", () => runRealClipV3(c,btn).catch(() => {
          document.getElementById("v3ClipVerdict").textContent = "Unable to analyze this clip.";
        }));
        container.appendChild(btn);
      });
    };
    filter.onchange();
  } catch (e) { console.warn("Demo clips unavailable",e); }
}

let clipRequest = 0;
async function runRealClipV3(clip, btnEl) {
  stopMicIfRunning();
  stopScenarioReplay();
  document.querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");

  const requestId = ++clipRequest;
  const verdict = document.getElementById("v3ClipVerdict");
  verdict.classList.remove("hidden");
  verdict.textContent = "Running Whisper-Tiny + DSP V3...";

  const player = document.getElementById("scenarioAudioPlayer");
  player.src = clip.audio_url;
  player.currentTime = 0;
  player.play().catch(() => {});

  const res = await fetch(`/api/v3/real-clips/${clip.id}/analyze`, { method: "POST" });
  const data = await res.json();
  if (requestId !== clipRequest) return;
  if (!res.ok) { verdict.textContent = data.detail || "Clip analysis unavailable"; return; }
  const v3 = data.v3;
  const expected = clip.expected_complete ? "COMPLETE" : "HOLD";
  const matched = v3.ai_should_respond === clip.expected_complete;
  verdict.textContent =
    `V3: ${(v3.p_complete * 100).toFixed(1)}% (${v3.ai_should_respond ? "TRIGGER" : "HOLD"}) • ` +
    `True: ${expected} ${matched ? "✓" : "✗"} • ` +
    `Gate ${Math.round(v3.whisper_gate * 100)}% Whisper / ${Math.round(v3.dsp_gate * 100)}% DSP • ${v3.inference_ms}ms`;

  document.getElementById("scenarioNoteBadge").textContent = `Real Audio • ${clip.language.toUpperCase()} (${clip.dataset})`;
  document.getElementById("scenarioDesc").textContent =
    `Recorded clip from Pipecat Smart Turn v3.2 (${clip.duration_ms}ms). Ground truth: ${expected}. TurnSense V3 scored P(complete)=${(v3.p_complete * 100).toFixed(1)}% on ${v3.device} in ${v3.inference_ms}ms.`;
  document.getElementById("pCompleteVal").textContent = `${(v3.p_complete * 100).toFixed(1)}%`;
  document.getElementById("pContinueVal").textContent = `${(v3.p_continue * 100).toFixed(1)}%`;
  document.getElementById("pCompleteBar").style.width = `${(v3.p_complete * 100).toFixed(1)}%`;
  document.getElementById("pContinueBar").style.width = `${(v3.p_continue * 100).toFixed(1)}%`;
  document.getElementById("inferenceMs").textContent = Number(v3.inference_ms).toFixed(1);
  document.getElementById("silenceMs").textContent = Math.round(v3.trailing_silence_ms);

  const badge = document.getElementById("decisionBadge");
  badge.className = "decision-badge " + (v3.ai_should_respond ? "state-trigger" : "state-hold");
  badge.textContent = v3.ai_should_respond ? "V3: TRIGGER AI RESPONSE" : "V3: HOLD — SPEAKER THINKING";
}

async function loadScenarios() {
  const res = await fetch("/api/scenarios");
  const scenarios = await res.json();
  const container = document.getElementById("scenarioButtons");
  container.innerHTML = "";
  scenarios.forEach((sc) => {
    const btn = document.createElement("button");
    btn.className = "pill-btn";
    btn.textContent = sc.title.length > 34 ? sc.title.slice(0, 34) + "…" : sc.title;
    btn.title = sc.description;
    btn.addEventListener("click", () => runScenarioReplay(sc.id, btn));
    container.appendChild(btn);
  });
}

function stopScenarioReplay() {
  if (state.replayTimer) {
    clearInterval(state.replayTimer);
    state.replayTimer = null;
  }
  const player = document.getElementById("scenarioAudioPlayer");
  if (player) { player.pause(); player.currentTime = 0; }
  document.getElementById("stopReplayBtn").classList.add("hidden");
}

// --- Scenario Synchronized Audio + Telemetry Replay ---
async function runScenarioReplay(scenarioId, btnEl) {
  stopMicIfRunning();
  stopScenarioReplay();

  document.querySelectorAll(".pill-btn").forEach((b) => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
  state.activeScenarioId = scenarioId;
  state.history = [];
  state.rmsHistory = [];
  document.getElementById("stopReplayBtn").classList.remove("hidden");

  const res = await fetch(`/api/scenarios/${scenarioId}/simulate`, { method: "POST" });
  const data = await res.json();

  document.getElementById("scenarioDesc").textContent = data.scenario.description;
  document.getElementById("scenarioNoteBadge").textContent = `${data.scenario.language} • ${data.scenario.domain}`;
  const scorecard = document.getElementById("scenarioScorecard");
  const aiBox = document.getElementById("aiReplyBox");
  const ghostBox = document.getElementById("ghostInterruptBox");
  scorecard.classList.add("hidden");
  aiBox.classList.add("hidden");
  ghostBox.classList.add("hidden");

  // Play real synthesized prosodic WAV audio
  const player = document.getElementById("scenarioAudioPlayer");
  player.src = data.scenario.audio_url;
  player.currentTime = 0;
  player.play().catch(() => {});

  const timeline = data.timeline;
  let idx = 0;
  let ghostShown = false;
  let aiShown = false;
  const stepMs = 60;

  state.replayTimer = setInterval(() => {
    if (idx >= timeline.length) {
      stopScenarioReplay();
      const pi = data.premature_interruptions;
      scorecard.classList.remove("hidden");
      scorecard.innerHTML =
        `<strong>Scenario Verdict:</strong> Premature Interruptions — ` +
        `<strong>TurnSense V2: ${pi["TurnSense V2"]}</strong> | ` +
        `Fixed 500ms: ${pi["Fixed Silence (500ms)"]} | ` +
        `Fixed 800ms: ${pi["Fixed Silence (800ms)"]} | ` +
        `Fixed 1200ms: ${pi["Fixed Silence (1200ms)"]}`;
      if (!aiShown && data.scenario.ai_reply) {
        aiBox.classList.remove("hidden");
        aiBox.innerHTML = `<strong>TurnSense V2 AI Response:</strong> ${data.scenario.ai_reply}`;
      }
      return;
    }
    const frame = timeline[idx++];
    renderLiveFrame(frame, frame.expected_complete);

    // Show Fixed 800ms premature interruption ghost live during hesitation
    if (!ghostShown && frame.expected_complete === false && data.scenario.fixed_interrupt_ghost) {
      const f800 = (frame.baselines || []).find((b) => b.threshold_ms === 800);
      if (f800 && f800.triggered) {
        ghostShown = true;
        ghostBox.classList.remove("hidden");
        ghostBox.innerHTML = `<strong>Fixed 800ms Interrupted Here:</strong> ${data.scenario.fixed_interrupt_ghost}`;
      }
    }

    // Show AI reply the exact moment TurnSense V2 triggers on the completed turn
    if (!aiShown && frame.expected_complete === true && frame.turn.ai_should_respond && data.scenario.ai_reply) {
      aiShown = true;
      aiBox.classList.remove("hidden");
      aiBox.innerHTML = `<strong>TurnSense V2 AI Response (${Math.round(frame.turn.trigger_latency_ms || 0)}ms):</strong> ${data.scenario.ai_reply}`;
    }
  }, stepMs);
}

document.getElementById("stopReplayBtn").addEventListener("click", stopScenarioReplay);

// --- Real WAV File Upload Analyzer ---
document.getElementById("analyzeWavBtn").addEventListener("click", async () => {
  const fileInput = document.getElementById("wavFileInput");
  if (!fileInput.files || !fileInput.files.length) {
    alert("Please select a 16-bit PCM .wav file first.");
    return;
  }
  stopMicIfRunning();
  stopScenarioReplay();
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("transcript", document.getElementById("wavTranscriptInput").value || "");
  const res = await fetch("/api/analyze-wav", { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json();
    alert("WAV analysis error: " + (err.detail || res.statusText));
    return;
  }
  const data = await res.json();
  state.history = [];
  state.rmsHistory = [];
  document.getElementById("scenarioNoteBadge").textContent = `WAV: ${data.filename}`;
  document.getElementById("scenarioDesc").textContent =
    `Analyzed ${data.filename} (${data.original_sample_rate} Hz, ${Math.round(data.duration_ms)} ms) through StreamingVAD + TurnSense V2.`;
  (data.timeline || []).forEach((f) => renderLiveFrame(f, null));
  if (data.v3_whisper) showSnapshot(data.v3_whisper, "V3 · uploaded audio");
  else snapshotResult.textContent = data.v3_error || "V3 unavailable";
});

// --- Live Microphone Streaming over WebSocket ---
function downsampleTo16k(float32Buffer, inputRate) {
  if (inputRate === 16000) return float32Buffer;
  const ratio = inputRate / 16000;
  const outLen = Math.floor(float32Buffer.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    out[i] = float32Buffer[Math.floor(i * ratio)];
  }
  return out;
}

function floatToPCM16(float32) {
  const buf = new ArrayBuffer(float32.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buf;
}

const snapshotBtn = document.getElementById("snapshotBtn");
const snapshotResult = document.getElementById("snapshotResult");
function showSnapshot(pred, label) {
  snapshotResult.textContent = label + " · " + (pred.ai_should_respond ? "Speak" : "Wait")
    + " · " + (100 * pred.p_complete).toFixed(1) + "% complete"
    + " · Threshold " + (100 * pred.threshold).toFixed(0) + "%"
    + (pred.models_agree ? "" : " · Models disagree");
}
snapshotBtn.addEventListener("click", () => {
  if (state.ws?.readyState !== WebSocket.OPEN) return;
  snapshotBtn.disabled = true;
  snapshotResult.textContent = "Checking the latest audio with Whisper…";
  state.ws.send(JSON.stringify({type: "snapshot"}));
});
async function startMic() {
  clipRequest++;
  document.getElementById("v3ClipVerdict").classList.add("hidden");
  if (state.replayTimer) {
    clearInterval(state.replayTimer);
    state.replayTimer = null;
  }
  state.history = [];
  state.rmsHistory = [];

  const proto = location.protocol === "https:" ? "wss" : "ws";
  state.ws = new WebSocket(`${proto}://${location.host}/ws/stream`);

  state.ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (evt.currentTarget !== state.ws) return;
    if (msg.type === "v3_snapshot" || msg.type === "v3_error") {
      snapshotBtn.disabled = !state.recording;
      if (msg.payload) showSnapshot(msg.payload, "V3 · " + (msg.samples / 16000).toFixed(1) + " s");
      else snapshotResult.textContent = msg.detail;
    }
    if (msg.type === "telemetry") {
      renderLiveFrame(msg.payload, null);
    }
  };

  await new Promise((resolve, reject) => {
    state.ws.onopen = resolve;
    state.ws.onerror = reject;
  });

  state.mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
  });
  state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const src = state.audioCtx.createMediaStreamSource(state.mediaStream);
  state.processor = state.audioCtx.createScriptProcessor(2048, 1, 1);

  state.processor.onaudioprocess = (e) => {
    if (!state.recording || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    const mono = e.inputBuffer.getChannelData(0);
    const ds = downsampleTo16k(mono, state.audioCtx.sampleRate);
    state.ws.send(floatToPCM16(ds));
  };

  src.connect(state.processor);
  state.processor.connect(state.audioCtx.destination);

  // Start Web Speech API live transcription if supported by browser
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRec) {
    state.recognition = new SpeechRec();
    state.recognition.continuous = true;
    state.recognition.interimResults = true;
    state.recognition.lang = document.getElementById("asrLangSelect").value;
    state.recognition.onresult = (event) => {
      let text = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        text += event.results[i][0].transcript;
      }
      const trimmed = text.trim();
      document.getElementById("liveTranscriptInput").value = trimmed;
      if (state.ws && state.ws.readyState === WebSocket.OPEN) {
        state.ws.send(JSON.stringify({ type: "transcript", text: trimmed }));
      }
    };
    try {
      state.recognition.start();
    } catch {}
  }

  state.recording = true;
  snapshotBtn.disabled = false;
  snapshotResult.textContent = "V2 is live. Choose Check last 8 s for a V3 prediction.";
  state.ws.onclose = (evt) => {
    if (evt.currentTarget === state.ws && state.recording) {
      stopMicIfRunning();
      snapshotResult.textContent = "Stream disconnected. Start the microphone to reconnect.";
    }
  };
  const btn = document.getElementById("micToggleBtn");
  btn.classList.add("recording");
  btn.innerHTML = `<span class="icon">■</span> Stop Microphone`;
}

function stopMicIfRunning() {
  if (!state.recording && !state.ws && !state.mediaStream) return;
  snapshotBtn.disabled = true;
  snapshotResult.textContent = "Microphone stopped.";
  state.recording = false;
  if (state.recognition) {
    try { state.recognition.stop(); } catch {}
    state.recognition = null;
  }
  if (state.processor) { state.processor.disconnect(); state.processor = null; }
  if (state.mediaStream) { state.mediaStream.getTracks().forEach((t) => t.stop()); state.mediaStream = null; }
  if (state.audioCtx) { state.audioCtx.close(); state.audioCtx = null; }
  if (state.ws) { state.ws.close(); state.ws = null; }

  const btn = document.getElementById("micToggleBtn");
  btn.classList.remove("recording");
  btn.innerHTML = `<span class="icon">●</span> Start Live Microphone`;
}

document.getElementById("micToggleBtn").addEventListener("click", () => {
  if (state.recording) stopMicIfRunning();
  else startMic().catch((err) => { stopMicIfRunning(); alert("Microphone error: " + err.message); });
});

document.getElementById("resetTurnBtn").addEventListener("click", () => {
  snapshotResult.textContent = "Turn cleared.";
  snapshotBtn.disabled = !state.recording;
  document.getElementById("v3ClipVerdict").classList.add("hidden");
  state.history = [];
  state.rmsHistory = [];
  document.getElementById("liveTranscriptInput").value = "";
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "reset" }));
  }
  drawTimeline();
  drawWaveform();
});

// Send manual transcript edits over WebSocket in live mode
document.getElementById("liveTranscriptInput").addEventListener("input", (e) => {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "transcript", text: e.target.value }));
  }
});

// --- Render Live Frame Telemetry ---
function renderLiveFrame(frame, expectedComplete) {
  const { vad, turn, baselines, transcript } = frame;

  document.getElementById("liveTranscriptInput").value = transcript || "";
  document.getElementById("silenceMs").textContent = Math.round(vad.silence_duration_ms);
  document.getElementById("inferenceMs").textContent = Number(turn.inference_ms).toFixed(2);

  // Decision badge
  const badge = document.getElementById("decisionBadge");
  badge.className = "decision-badge";
  if (turn.decision === "SPEAKING") {
    badge.classList.add("state-speaking");
    badge.textContent = "SPEAKING — LISTENING";
  } else if (turn.decision === "TRIGGER_AI_RESPONSE" || turn.ai_should_respond) {
    badge.classList.add("state-trigger");
    const lat = turn.trigger_latency_ms != null ? ` (${Math.round(turn.trigger_latency_ms)}ms)` : "";
    badge.textContent = `TRIGGER AI RESPONSE${lat}`;
  } else if (turn.decision === "HOLD_THINKING") {
    badge.classList.add("state-hold");
    badge.textContent = "HOLD — SPEAKER THINKING";
  } else {
    badge.classList.add("state-idle");
    badge.textContent = "UNCERTAIN — MONITORING";
  }

  // Probabilities
  const pc = Math.round(turn.p_complete * 1000) / 10;
  const pcont = Math.round(turn.p_continue * 1000) / 10;
  document.getElementById("pCompleteVal").textContent = `${pc.toFixed(1)}%`;
  document.getElementById("pContinueVal").textContent = `${pcont.toFixed(1)}%`;
  document.getElementById("pCompleteBar").style.width = `${pc}%`;
  document.getElementById("pContinueBar").style.width = `${pcont}%`;

  // Neural Gate
  const acPct = Math.round(turn.acoustic_gate * 100);
  const lingPct = 100 - acPct;
  document.getElementById("acGatePct").textContent = `${acPct}%`;
  document.getElementById("lingGatePct").textContent = `${lingPct}%`;
  document.getElementById("acGateFill").style.width = `${acPct}%`;
  document.getElementById("lingGateFill").style.width = `${lingPct}%`;

  // Linguistic cue chips
  const chips = document.getElementById("cueChips");
  chips.innerHTML = (turn.linguistic_cues || [])
    .slice(0, 4)
    .map((c) => `<span class="cue-chip">${c}</span>`)
    .join("");

  // Side-by-side baseline comparison
  const setTag = (id, triggered, latMs, isBadInterrupt) => {
    const el = document.getElementById(id);
    el.className = "status-tag";
    if (triggered) {
      el.classList.add(isBadInterrupt ? "tag-bad" : "tag-trigger");
      el.textContent = isBadInterrupt
        ? `INTERRUPTED (${Math.round(latMs || 0)}ms)`
        : `TRIGGERED (${Math.round(latMs || 0)}ms)`;
    } else {
      el.classList.add("tag-hold");
      el.textContent = "HOLDING";
    }
  };

  const isHesitation = expectedComplete === false;
  setTag("compV2State", turn.ai_should_respond, turn.trigger_latency_ms, isHesitation && turn.ai_should_respond);

  const bMap = {};
  (baselines || []).forEach((b) => (bMap[b.threshold_ms] = b));
  if (bMap[500]) setTag("comp500State", bMap[500].triggered, bMap[500].trigger_latency_ms, isHesitation && bMap[500].triggered);
  if (bMap[800]) setTag("comp800State", bMap[800].triggered, bMap[800].trigger_latency_ms, isHesitation && bMap[800].triggered);
  if (bMap[1200]) setTag("comp1200State", bMap[1200].triggered, bMap[1200].trigger_latency_ms, isHesitation && bMap[1200].triggered);

  // Reasons list
  const rList = document.getElementById("reasonsList");
  rList.innerHTML = (turn.top_reasons || [])
    .map(
      (r) =>
        `<li><span>${r.signal}</span><span class="dir-badge dir-${r.direction}">${r.direction}</span></li>`
    )
    .join("");

  // Append to rolling canvas history
  state.history.push({
    pV2: turn.p_complete,
    pV1: turn.p_complete_v1,
    isSpeech: vad.is_speech,
    triggered: turn.ai_should_respond,
  });
  state.rmsHistory.push({ rms: vad.rms, isSpeech: vad.is_speech });
  if (state.history.length > 110) state.history.shift();
  if (state.rmsHistory.length > 110) state.rmsHistory.shift();

  drawTimeline();
  drawWaveform();
}

// --- Canvas Renderers ---
function drawTimeline() {
  const canvas = document.getElementById("timelineCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75].forEach((yFrac) => {
    const y = H - yFrac * H;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  });

  // Trigger threshold line (0.68)
  const yThresh = H - 0.68 * H;
  ctx.strokeStyle = "rgba(245, 158, 11, 0.7)";
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(0, yThresh);
  ctx.lineTo(W, yThresh);
  ctx.stroke();
  ctx.setLineDash([]);

  const pts = state.history;
  if (pts.length < 2) return;
  const dx = W / 110;

  // VAD speech shading
  pts.forEach((p, i) => {
    if (p.isSpeech) {
      ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
      ctx.fillRect(i * dx, 0, dx + 0.5, H);
    }
    if (p.triggered) {
      ctx.fillStyle = "rgba(34, 197, 94, 0.18)";
      ctx.fillRect(i * dx, 0, 2, H);
    }
  });

  // V1 curve
  ctx.strokeStyle = "rgba(129, 140, 248, 0.75)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = i * dx;
    const y = H - p.pV1 * (H - 12) - 6;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // V2 curve
  ctx.strokeStyle = "#22c55e";
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = i * dx;
    const y = H - p.pV2 * (H - 12) - 6;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawWaveform() {
  const canvas = document.getElementById("waveformCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pts = state.rmsHistory;
  const barW = W / 110;

  pts.forEach((p, i) => {
    const norm = Math.min(1.0, p.rms * 4.5);
    const barH = Math.max(3, norm * (H - 8));
    ctx.fillStyle = p.isSpeech ? "#38bdf8" : "#334155";
    ctx.fillRect(i * barW, (H - barH) / 2, Math.max(2, barW - 2), barH);
  });
}

// --- Quick What-If Stateless Evaluator ---
document.getElementById("evalSilence").addEventListener("input", (e) => {
  document.getElementById("evalSilenceLabel").textContent = e.target.value;
});

document.getElementById("runEvalBtn").addEventListener("click", async () => {
  const payload = {
    transcript: document.getElementById("evalText").value,
    silence_duration_ms: Number(document.getElementById("evalSilence").value),
    speech_duration_ms: 1400,
    contour: document.getElementById("evalContour").value,
    terminal_lengthening: document.getElementById("evalContour").value === "flat_hesitation",
  };
  const res = await fetch("/api/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const out = await res.json();
  document.getElementById("scenarioNoteBadge").textContent = "What-If Evaluation";
  renderLiveFrame(out, null);
});

// --- Benchmarks Tab ---
async function loadBenchmarks() {
  const res = await fetch("/api/benchmarks");
  const b = await res.json();
  state.benchmarksLoaded = true;

  const v2 = b.models.find((m) => m.model.includes("Calibrated Ensemble"));
  const f800 = b.models.find((m) => m.model.includes("800ms"));
  const f1200 = b.models.find((m) => m.model.includes("1200ms"));
  const latSaved = Math.round(f1200.mean_response_latency_ms - v2.mean_response_latency_ms);

  document.getElementById("benchMeta").textContent =
    `Held-Out Test N=${b.test_set_size} • CPU p50=${b.inference_latency_profile.p50_ms}ms • p95=${b.inference_latency_profile.p95_ms}ms`;

  document.getElementById("benchmarkKpis").innerHTML = `
    <div class="kpi-card">
      <span class="eyebrow">PREMATURE INTERRUPTIONS (PIR)</span>
      <div class="kpi-val good">${v2.premature_interruption_rate_pct}%</div>
      <div class="kpi-sub">vs ${f800.premature_interruption_rate_pct}% on Fixed 800ms</div>
    </div>
    <div class="kpi-card">
      <span class="eyebrow">MISSED ENDPOINTS (MER)</span>
      <div class="kpi-val good">${v2.missed_endpoint_rate_pct}%</div>
      <div class="kpi-sub">vs ${f1200.missed_endpoint_rate_pct}% on Fixed 1200ms</div>
    </div>
    <div class="kpi-card">
      <span class="eyebrow">TURN-END F1 / ROC-AUC</span>
      <div class="kpi-val">${v2.f1_pct}%</div>
      <div class="kpi-sub">ROC-AUC ${v2.roc_auc} • ECE ${v2.ece}</div>
    </div>
    <div class="kpi-card">
      <span class="eyebrow">RESPONSE LATENCY</span>
      <div class="kpi-val good">${v2.mean_response_latency_ms} ms</div>
      <div class="kpi-sub">${latSaved} ms faster than Fixed 1200ms</div>
    </div>
  `;

  const tbody = document.querySelector("#benchmarkTable tbody");
  tbody.innerHTML = b.models
    .map((m) => {
      const cls = m.model.includes("Calibrated")
        ? "row-highlight"
        : m.model.includes("V1")
        ? "row-v1"
        : "";
      return `
        <tr class="${cls}">
          <td>${m.model}</td>
          <td>${m.premature_interruption_rate_pct}%</td>
          <td>${m.missed_endpoint_rate_pct}%</td>
          <td><strong>${m.f1_pct}%</strong></td>
          <td>${m.roc_auc}</td>
          <td>${m.ece}</td>
          <td>${m.mean_response_latency_ms} ms</td>
        </tr>`;
    })
    .join("");

  // Archetype breakdown bars
  const archBox = document.getElementById("archetypeBars");
  archBox.innerHTML = Object.entries(b.archetype_breakdown)
    .map(
      ([name, d]) => `
      <div class="arch-bar-group">
        <div class="arch-bar-label">
          <strong>${name.replaceAll("_", " ")}</strong>
          <span class="mono-small">n=${d.count}</span>
        </div>
        <div class="mini-bar-row">
          <span style="width:74px">TurnSense V2</span>
          <div class="mini-track"><div class="mini-fill-v2" style="width:${d.turnsense_v2_acc_pct}%"></div></div>
          <span style="width:48px;text-align:right">${d.turnsense_v2_acc_pct}%</span>
        </div>
        <div class="mini-bar-row">
          <span style="width:74px">Fixed 800ms</span>
          <div class="mini-track"><div class="mini-fill-f800" style="width:${d.fixed_800ms_acc_pct}%"></div></div>
          <span style="width:48px;text-align:right">${d.fixed_800ms_acc_pct}%</span>
        </div>
      </div>`
    )
    .join("");

  // Language & Gate analysis
  const lb = b.language_breakdown;
  const ga = b.neural_gate_analysis;
  document.getElementById("langAndGateBox").innerHTML = `
    <div class="arch-box">
      <div class="arch-item">
        <strong>Hinglish (n=${lb.hinglish.count})</strong>
        TurnSense V2 F1: <strong>${lb.hinglish.turnsense_v2.f1_pct}%</strong> (PIR ${lb.hinglish.turnsense_v2.premature_interruption_rate_pct}%) vs Fixed 800ms F1: ${lb.hinglish.fixed_800ms.f1_pct}%
      </div>
      <div class="arch-item">
        <strong>English (n=${lb.english.count})</strong>
        TurnSense V2 F1: <strong>${lb.english.turnsense_v2.f1_pct}%</strong> (PIR ${lb.english.turnsense_v2.premature_interruption_rate_pct}%) vs Fixed 800ms F1: ${lb.english.fixed_800ms.f1_pct}%
      </div>
      <div class="arch-item">
        <strong>Dynamic Neural Gate Adaptation</strong>
        With Transcript: ${Math.round(ga.with_transcript.mean_acoustic_gate * 100)}% Acoustic / ${Math.round(ga.with_transcript.mean_linguistic_gate * 100)}% Linguistic<br/>
        ASR Dropout (empty text, n=${ga.asr_dropout_empty_transcript.count}): ${Math.round(ga.asr_dropout_empty_transcript.mean_acoustic_gate * 100)}% Acoustic / ${Math.round(ga.asr_dropout_empty_transcript.mean_linguistic_gate * 100)}% Linguistic
      </div>
    </div>`;

  drawCalibrationCurve(b.calibration_curve_v2);
  loadOodAndAdversarial();
  loadV3Benchmarks();
}

async function loadV3Benchmarks() {
  try {
    const res = await fetch("/api/v3/benchmarks");
    if (!res.ok) return;
    const v = await res.json();
    document.getElementById("verifiedResults").textContent = (v.replays || []).map(r => {
      const model = r.models[0];
      const label = r.evaluation === "original" ? "Replayed test subset" : "Disjoint replication";
      return label + " · " + r.n + " clips (" + r.synthetic_tags + " tagged synthetic) · F1 " +
        model.f1_pct + "% · ROC-AUC " + model.roc_auc;
    }).join("   /   ");
    const v3 = v.models.find((m) => m.model.includes("Calibrated Real-Speech"));
    const f800 = v.models.find((m) => m.model.includes("800ms"));
    document.getElementById("v3BenchMeta").textContent =
      `Saved Pipecat test subset (N=${v.n_test_official}) • ${v.device.toUpperCase()} p50=${v.end_to_end_latency_ms.p50}ms`;
    document.getElementById("v3BenchmarkKpis").innerHTML = `
      <div class="kpi-card">
        <span class="eyebrow">CLIP F1 / AUC</span>
        <div class="kpi-val good">${v3.f1_pct}%</div>
        <div class="kpi-sub">ROC-AUC ${v3.roc_auc} · 800 ms baseline F1 ${f800.f1_pct}%</div>
      </div>
      <div class="kpi-card">
        <span class="eyebrow">EARLY / MISSED</span>
        <div class="kpi-val good">${v3.premature_interruption_rate_pct}% / ${v3.missed_endpoint_rate_pct}%</div>
        <div class="kpi-sub">ECE ${v3.ece} • Brier ${v3.brier_score}</div>
      </div>
      <div class="kpi-card">
        <span class="eyebrow">WHISPER / DSP GATE</span>
        <div class="kpi-val">${Math.round(v.mean_gates.whisper_speech_gate * 100)}% / ${Math.round(v.mean_gates.dsp_prosody_gate * 100)}%</div>
        <div class="kpi-sub">Whisper and acoustic feature weights</div>
      </div>
      <div class="kpi-card">
        <span class="eyebrow">END-TO-END LATENCY</span>
        <div class="kpi-val good">${v.end_to_end_latency_ms.p50} ms</div>
        <div class="kpi-sub">p95 ${v.end_to_end_latency_ms.p95} ms (${v.device.toUpperCase()})</div>
      </div>
    `;
    const tbody = document.querySelector("#v3BenchmarkTable tbody");
    tbody.innerHTML = v.models
      .map((m) => {
        const cls = m.model.includes("Calibrated") ? "row-highlight" : "";
        return `
          <tr class="${cls}">
            <td>${m.model}</td>
            <td>${m.premature_interruption_rate_pct}%</td>
            <td>${m.missed_endpoint_rate_pct}%</td>
            <td><strong>${m.f1_pct}%</strong></td>
            <td>${m.roc_auc}</td>
            <td>${m.ece}</td>
            <td>${m.brier_score}</td>
          </tr>`;
      })
      .join("");
  } catch {}
}

async function loadOodAndAdversarial() {
  try {
    const res = await fetch("/api/ood-adversarial");
    if (!res.ok) return;
    const d = await res.json();
    const o = d.ood_real_dsp;
    const f = d.fast_mode_latency;
    document.getElementById("oodSummaryStrip").innerHTML = `
      <div class="kpi-card">
        <span class="eyebrow">OOD UNSEEN-TEMPLATE F1</span>
        <div class="kpi-val good">${o.turnsense_v2_f1_pct}%</div>
        <div class="kpi-sub">vs ${o.fixed_800ms_f1_pct}% Fixed 800ms (N=${o.n_samples})</div>
      </div>
      <div class="kpi-card">
        <span class="eyebrow">OOD REAL-DSP PIR / MER</span>
        <div class="kpi-val good">${o.turnsense_v2_pir_pct}% / ${o.turnsense_v2_mer_pct}%</div>
        <div class="kpi-sub">ROC-AUC ${o.turnsense_v2_auc} (zero train/serve skew)</div>
      </div>
      <div class="kpi-card">
        <span class="eyebrow">ADVERSARIAL STRESS SUITE</span>
        <div class="kpi-val good">${d.adversarial_passed} / ${d.adversarial_total}</div>
        <div class="kpi-sub">Devanagari, 8dB noise, ASR dropout, self-repair</div>
      </div>
      <div class="kpi-card">
        <span class="eyebrow">PRODUCTION FAST-MODE CPU</span>
        <div class="kpi-val">${f.p50_ms} ms</div>
        <div class="kpi-sub">p95 ${f.p95_ms} ms • ${f.throughput_inf_per_sec} inf/s</div>
      </div>
    `;
    const tbody = document.querySelector("#adversarialTable tbody");
    tbody.innerHTML = (d.adversarial_cases || [])
      .map(
        (c) => `
        <tr class="${c.passed ? "" : "row-v1"}">
          <td><strong>${c.case}</strong></td>
          <td>${c.transcript}</td>
          <td>${Math.round(c.silence_ms)}ms</td>
          <td>${c.expected}</td>
          <td>${c.predicted}</td>
          <td>${(c.p_complete * 100).toFixed(0)}%</td>
          <td>${Math.round(c.acoustic_gate * 100)}A / ${Math.round(c.linguistic_gate * 100)}L</td>
          <td><span class="status-tag ${c.passed ? "tag-trigger" : "tag-bad"}">${c.passed ? "PASS" : "FAIL"}</span></td>
        </tr>`
      )
      .join("");
  } catch {}
}

function drawCalibrationCurve(bins) {
  const canvas = document.getElementById("calibrationCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = 24;

  // Perfect calibration diagonal
  ctx.strokeStyle = "#475569";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad, H - pad);
  ctx.lineTo(W - pad, pad);
  ctx.stroke();
  ctx.setLineDash([]);

  if (!bins || bins.length === 0) return;
  ctx.strokeStyle = "#22c55e";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  bins.forEach((pt, i) => {
    const x = pad + pt.mean_predicted * (W - 2 * pad);
    const y = H - pad - pt.empirical_rate * (H - 2 * pad);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#38bdf8";
  bins.forEach((pt) => {
    const x = pad + pt.mean_predicted * (W - 2 * pad);
    const y = H - pad - pt.empirical_rate * (H - 2 * pad);
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  });
}

// --- Model Insights & Telemetry Tab ---
async function loadInsights() {
  const res = await fetch("/api/model-insights");
  const data = await res.json();
  state.insightsLoaded = true;

  const arch = data.architecture;
  const tm = data.training_meta;
  document.getElementById("archDetails").innerHTML = `
    <div class="arch-item"><strong>${arch.name}</strong>Trained on ${tm.device_used || "cpu"} in ${tm.training_time_sec || 0}s • Best Neural Val Loss: ${tm.best_neural_val_loss || "—"}</div>
    <div class="arch-item"><strong>Branch 1 (Neural):</strong>${arch.branches[0]}</div>
    <div class="arch-item"><strong>Branch 2 (GBDT):</strong>${arch.branches[1]}</div>
    <div class="arch-item"><strong>Calibration &amp; State Machine:</strong>${arch.calibration} + ${arch.post_processing}</div>
  `;

  const f = data.features;
  document.getElementById("featureCatalog").innerHTML = `
    <div>
      <strong>18 Acoustic &amp; Prosodic Features</strong>
      <div class="feat-tags">${f.acoustic_names.map((n) => `<span class="feat-tag">${n}</span>`).join("")}</div>
    </div>
    <div>
      <strong>22 Hinglish &amp; English Syntactic Features (+ ${f.char_ngram_svd_dims} Char-Ngram SVD dims)</strong>
      <div class="feat-tags">${f.linguistic_names.map((n) => `<span class="feat-tag">${n}</span>`).join("")}</div>
    </div>
  `;

  drawTrainingCurve(tm.train_history || []);

  const tbody = document.querySelector("#telemetryTable tbody");
  const recent = (data.telemetry && data.telemetry.recent) || [];
  tbody.innerHTML = recent.length
    ? recent
        .map(
          (r) => `
          <tr>
            <td>${r.source}</td>
            <td>${r.transcript || "<em>(empty)</em>"}</td>
            <td>${Math.round(r.silence_ms)}</td>
            <td>${(r.p_complete_v2 * 100).toFixed(1)}%</td>
            <td>${Math.round(r.acoustic_gate * 100)}/${Math.round(r.linguistic_gate * 100)}</td>
            <td><strong>${r.decision}</strong></td>
            <td>${Number(r.inference_ms).toFixed(2)}</td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="7" style="text-align:center;color:var(--muted)">No telemetry events recorded yet.</td></tr>`;
}

function drawTrainingCurve(hist) {
  const canvas = document.getElementById("trainingCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!hist.length) return;
  const pad = 20;
  const maxLoss = Math.max(...hist.map((h) => Math.max(h.train_loss, h.val_loss)), 0.5);

  const plot = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    hist.forEach((h, i) => {
      const x = pad + (i / Math.max(hist.length - 1, 1)) * (W - 2 * pad);
      const y = H - pad - (h[key] / maxLoss) * (H - 2 * pad);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  plot("train_loss", "#38bdf8");
  plot("val_loss", "#22c55e");
}

document.getElementById("refreshTelemetryBtn").addEventListener("click", loadInsights);

boot();
