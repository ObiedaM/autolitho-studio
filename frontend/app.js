const state = {
  layouts: [],
  paramBounds: {},
  selectedLayoutId: "m1_193i_45nm",
  engineMode: "local",
  serverOnline: false,
  lastOptResult: null,
  lastSimResult: null,
  viewMode: "best",
  busy: false,
  // Interactive Mask Drawing Canvas
  drawTool: 1, // +1 chrome, -1 mousebite cutout
  drawnRects: [],
  dragging: false,
  dragStart: null,
  dragCurrent: null,
  // Compact compare, terminal, experimental PTY & batch/exposure state
  uiMode: "simple",
  layoutTab: "samples",
  exposurePresets: [],
  activeBatchId: null,
  batchPollTimer: null,
  lastCompactData: null,
  terminalOpen: false,
  notifyEnabled: true,
  pendingTemplateSlo: "",
  serverSyncInfo: null,
  autoPullAttempted: false,
  consoleSource: null,
  ptySocket: null,
};

const RECIPE_LABELS = {
  edge_bias_nm: "Edge Bias",
  serif_size_nm: "Serif Size",
  serif_offset_nm: "Serif Offset",
  hammerhead_ext_nm: "Hammer Ext",
  hammerhead_flare_nm: "Hammer Flare",
  mousebite_size_nm: "Mousebite Size",
  mousebite_offset_nm: "Mousebite Off",
  sraf_width_nm: "SRAF Width",
  sraf_shift_nm: "SRAF Shift",
};

const $ = (id) => document.getElementById(id);

const escHtml = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const safeClassToken = (s) => String(s ?? "").replace(/[^A-Za-z0-9_-]/g, "");

const safeRelUrl = (u) => {
  const s = String(u ?? "").trim();
  return s.startsWith("/") && !s.startsWith("//") ? escHtml(s) : "#";
};

function fmtDeltaPct(v, d = 1) {
  if (v == null || v === "") return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (Math.abs(n) < 0.5 * 10 ** -d) return `${(0).toFixed(d)}%`;
  return `${n > 0 ? "−" : "+"}${Math.abs(n).toFixed(d)}%`;
}

async function apiFetch(url, options = {}) {
  const isForm = options.body instanceof FormData;
  const headers = isForm ? {} : { "Content-Type": "application/json" };
  const res = await fetch(url, { headers, ...options });
  const txt = await res.text();
  let data = {};
  if (txt) {
    try {
      data = JSON.parse(txt);
    } catch (_) {
      data = { detail: txt.slice(0, 200) };
    }
  }
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function setBusy(busy, message, isError = false) {
  state.busy = busy;
  const bar = $("opBar");
  const dot = $("opDot");
  bar.classList.remove("busy", "error");
  if (busy) {
    bar.classList.add("busy");
    dot.className = "status-dot dot-warn";
  } else if (isError) {
    bar.classList.add("error");
    dot.className = "status-dot dot-err";
  } else {
    dot.className = "status-dot dot-ok";
  }
  if (message) $("opMessage").textContent = message;
  $("viewportGrid").classList.toggle("loading", busy);
  ["btnRunOptimize", "btnRunSelfImprove", "btnSimManual", "btnApplyOptics"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = busy;
  });
}

function switchView(viewName) {
  const railGroup = {
    studio: "studio",
    data: "studio",
    batch: "batch",
    compact: "compact",
    evolution: "compact",
    ssh: "ssh",
    experimental: "ssh",
    projects: "ssh",
  }[viewName] || viewName;
  document.querySelectorAll(".rail-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === railGroup));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
  state.activeView = viewName;
  saveUserPrefs();
  if (viewName === "data") drawCanvas();
  if (viewName === "projects") loadProjectsList();
  if (viewName === "compact") populateCompactLayoutSelect();
  if (viewName === "batch") {
    renderBatchChecklist();
    loadBatchArchive();
    updateBatchExposureBadge();
    updateSuggestedBatchIters();
  }
}

function setUiMode(mode) {
  state.uiMode = mode === "advanced" ? "advanced" : "simple";
  document.body.classList.toggle("simple-mode", state.uiMode === "simple");
  if ($("btnModeSimple")) $("btnModeSimple").classList.toggle("active", state.uiMode === "simple");
  if ($("btnModeAdvanced")) $("btnModeAdvanced").classList.toggle("active", state.uiMode === "advanced");
  if (state.uiMode === "simple") {
    switchView("studio");
    toggleTerminal(false);
  }
  saveUserPrefs();
}

function setEngineMode(mode) {
  state.engineMode = mode;
  $("btnEngineLocal").classList.toggle("active", mode === "local");
  $("btnEngineSlitho").classList.toggle("active", mode === "slitho");
  updateSuggestedWorkIters();
  saveUserPrefs();
  if (mode === "slitho" && !state.serverOnline) {
    setBusy(false, "S-Litho selected — configure or verify SSH in Server if off-campus.");
    showOfflineToast("S-Litho server is currently disconnected. Switch to Local Optical mode?", null);
    probeServer();
  } else if (mode === "local") {
    hideOfflineToast();
  }
}

let _pendingOfflineRetry = null;
function showOfflineToast(message, retryFn = null) {
  const t = $("offlineToast");
  if (!t) return;
  _pendingOfflineRetry = retryFn;
  if ($("offlineToastText")) $("offlineToastText").textContent = message;
  if ($("btnToastSwitchLocal")) {
    $("btnToastSwitchLocal").textContent = retryFn ? "Switch to Local & Run" : "Switch to Local Optical";
  }
  t.classList.remove("hidden");
}

function hideOfflineToast() {
  _pendingOfflineRetry = null;
  $("offlineToast")?.classList.add("hidden");
}

const PREFS_KEY = "autolitho_prefs_v66";
let _restoringPrefs = false;
let _prefsSyncTimer = null;

function collectUserPrefs() {
  return {
    uiMode: state.uiMode,
    activeView: state.activeView || "studio",
    engineMode: state.engineMode,
    selectedLayoutId: state.selectedLayoutId,
    layoutTab: state.layoutTab,
    solver: $("solverSelect")?.value || "agentic_opc",
    iterations: $("iterInput")?.value || "12",
    packSize: $("packInput")?.value || "6",
    usePlaybook: Boolean($("chkPlaybook")?.checked),
    slithoSignoff: Boolean($("chkSlithoSignoff")?.checked),
    optics: {
      wavelength_nm: $("optWavelength")?.value,
      na: $("optNA")?.value,
      immersion_index: $("optImmersion")?.value,
      source_type: $("optSourceType")?.value,
      sigma_outer: $("optSigmaOut")?.value,
      sigma_inner: $("optSigmaIn")?.value,
      pole_angle_deg: $("optPoleAngle")?.value,
      source_rotation_deg: $("optSourceRot")?.value,
      polarization: $("optPolarization")?.value,
      dose_nominal: $("optDose")?.value,
      defocus_delta_nm: $("optDefocus")?.value,
      dose_delta_pct: $("optDoseDelta")?.value,
      window_nm: $("optWindow")?.value,
      epe_spec_nm: $("optEpeSpec")?.value,
      template_slo: $("optTemplateSlo")?.value || state.pendingTemplateSlo || "",
    },
    batchIters: $("batchItersInput")?.value || "60",
    batchHours: $("batchHoursInput")?.value || "8",
    batchEngine: $("batchEngineSelect")?.value || "local",
    batchEvalCornersMode: $("batchEvalCornersMode")?.value || "full_3corner",
    batchSolvers: Array.from(document.querySelectorAll(".batch-solver-chk:checked")).map((c) => c.value),
    batchAutoExposure: Boolean($("batchAutoExposure")?.checked),
    batchUsePlaybook: Boolean($("batchUsePlaybook")?.checked),
    autoPullCompleted: Boolean($("chkAutoPullCompleted")?.checked),
    notifyEnabled: Boolean(state.notifyEnabled),
  };
}

function saveUserPrefs() {
  if (_restoringPrefs) return;
  try {
    const prefs = collectUserPrefs();
    localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
    if (_prefsSyncTimer) clearTimeout(_prefsSyncTimer);
    _prefsSyncTimer = setTimeout(() => {
      fetch("/api/preferences", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(prefs),
      }).catch(() => {});
    }, 180);
  } catch (_) {}
}

async function restoreUserPrefs(prefData = null) {
  let p = null;
  if (prefData && prefData.prefs && typeof prefData.prefs === "object") {
    p = prefData.prefs;
  } else {
    try {
      const resp = await fetch("/api/preferences");
      if (resp.ok) {
        const data = await resp.json();
        if (data && data.prefs && typeof data.prefs === "object") p = data.prefs;
      }
    } catch (_) {}
  }
  if (!p) {
    try {
      const raw =
        localStorage.getItem(PREFS_KEY) ||
        localStorage.getItem("autolitho_prefs_v65") ||
        localStorage.getItem("autolitho_prefs_v64") ||
        localStorage.getItem("autolitho_prefs_v63");
      if (raw) p = JSON.parse(raw);
    } catch (_) {}
  }
  if (!p) return null;
  try {
    _restoringPrefs = true;
    if (p.layoutTab) state.layoutTab = p.layoutTab;
    if (p.selectedLayoutId && state.layouts.some((l) => l.id === p.selectedLayoutId)) {
      state.selectedLayoutId = p.selectedLayoutId;
    }
    if (p.solver && $("solverSelect")) {
      $("solverSelect").value = p.solver;
      $("packWrap")?.classList.toggle("hidden", p.solver !== "gwo_opc" && p.solver !== "smo_gwo");
      $("signoffWrap")?.classList.toggle("hidden", p.solver !== "gradient_ilt" && p.solver !== "openilt_github");
    }
    if (p.iterations && $("iterInput")) $("iterInput").value = p.iterations;
    if (p.packSize && $("packInput")) $("packInput").value = p.packSize;
    if (typeof p.usePlaybook === "boolean" && $("chkPlaybook")) $("chkPlaybook").checked = p.usePlaybook;
    if (typeof p.slithoSignoff === "boolean" && $("chkSlithoSignoff")) $("chkSlithoSignoff").checked = p.slithoSignoff;
    if (p.batchIters && $("batchItersInput")) $("batchItersInput").value = p.batchIters;
    if (p.batchHours && $("batchHoursInput")) $("batchHoursInput").value = p.batchHours;
    if (p.batchEngine && $("batchEngineSelect")) $("batchEngineSelect").value = p.batchEngine;
    if (p.batchEvalCornersMode && $("batchEvalCornersMode")) $("batchEvalCornersMode").value = p.batchEvalCornersMode;
    if (Array.isArray(p.batchSolvers) && p.batchSolvers.length) {
      const selSet = new Set(p.batchSolvers);
      document.querySelectorAll(".batch-solver-chk").forEach((c) => { c.checked = selSet.has(c.value); });
    }
    if (typeof p.batchAutoExposure === "boolean" && $("batchAutoExposure")) $("batchAutoExposure").checked = p.batchAutoExposure;
    if (typeof p.batchUsePlaybook === "boolean" && $("batchUsePlaybook")) $("batchUsePlaybook").checked = p.batchUsePlaybook;
    if (typeof p.autoPullCompleted === "boolean" && $("chkAutoPullCompleted")) $("chkAutoPullCompleted").checked = p.autoPullCompleted;
    if (typeof p.notifyEnabled === "boolean") applyNotifyToggleUI(p.notifyEnabled);
    if (p.optics) {
      const o = p.optics;
      if (o.wavelength_nm && $("optWavelength")) $("optWavelength").value = o.wavelength_nm;
      if (o.na && $("optNA")) $("optNA").value = o.na;
      if (o.immersion_index && $("optImmersion")) $("optImmersion").value = o.immersion_index;
      if (o.source_type && $("optSourceType")) $("optSourceType").value = o.source_type;
      if (o.sigma_outer && $("optSigmaOut")) $("optSigmaOut").value = o.sigma_outer;
      if (o.sigma_inner != null && $("optSigmaIn")) $("optSigmaIn").value = o.sigma_inner;
      if (o.pole_angle_deg && $("optPoleAngle")) $("optPoleAngle").value = o.pole_angle_deg;
      if (o.source_rotation_deg != null && $("optSourceRot")) $("optSourceRot").value = o.source_rotation_deg;
      if (o.polarization && $("optPolarization")) $("optPolarization").value = o.polarization;
      if (o.dose_nominal && $("optDose")) $("optDose").value = o.dose_nominal;
      if (o.defocus_delta_nm != null && $("optDefocus")) $("optDefocus").value = o.defocus_delta_nm;
      if (o.dose_delta_pct != null && $("optDoseDelta")) $("optDoseDelta").value = o.dose_delta_pct;
      if (o.window_nm && $("optWindow")) $("optWindow").value = o.window_nm;
      if (o.epe_spec_nm && $("optEpeSpec")) $("optEpeSpec").value = o.epe_spec_nm;
      if (o.template_slo) {
        state.pendingTemplateSlo = o.template_slo;
        if ($("optTemplateSlo")) $("optTemplateSlo").value = o.template_slo;
      }
    }
    if (p.engineMode === "local" || p.engineMode === "slitho") {
      state.engineMode = p.engineMode;
      $("btnEngineLocal")?.classList.toggle("active", p.engineMode === "local");
      $("btnEngineSlitho")?.classList.toggle("active", p.engineMode === "slitho");
    }
    if (p.uiMode === "advanced") {
      setUiMode("advanced");
      if (p.activeView && p.activeView !== "studio") switchView(p.activeView);
    }
    _restoringPrefs = false;
    return p;
  } catch (_) {
    _restoringPrefs = false;
    return null;
  }
}

function applyNotifyToggleUI(enabled) {
  state.notifyEnabled = Boolean(enabled);
  const btn = $("btnToggleNotify");
  if (!btn) return;
  btn.classList.toggle("active", state.notifyEnabled);
  btn.style.color = state.notifyEnabled ? "#fcd34d" : "";
  btn.style.borderColor = state.notifyEnabled ? "rgba(229,160,13,0.45)" : "";
  btn.title = state.notifyEnabled
    ? "Completion Alert (Chime + Windows Notification): ON — click to mute"
    : "Completion Alert (Chime + Windows Notification): OFF — click to enable";
  $("notifyIconOn")?.classList.toggle("hidden", !state.notifyEnabled);
  $("notifyIconOff")?.classList.toggle("hidden", state.notifyEnabled);
}

function playCompletionChime() {
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    const ctx = new AC();
    const now = ctx.currentTime;
    [[587.33, 0.0, 0.16], [880.0, 0.13, 0.28]].forEach(([freq, delay, dur]) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + delay);
      gain.gain.setValueAtTime(0.0001, now + delay);
      gain.gain.exponentialRampToValueAtTime(0.11, now + delay + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + delay + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + dur + 0.02);
    });
    setTimeout(() => ctx.close().catch(() => {}), 700);
  } catch (_) {}
}

function notifyRunFinished(title, message) {
  if (!state.notifyEnabled) return;
  playCompletionChime();
  fetch("/api/notify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, message }),
  }).catch(() => {});
  try {
    if ("Notification" in window && Notification.permission === "granted") {
      new Notification(title, { body: message });
    }
  } catch (_) {}
}

function toggleManualOpcDock(forceOpen = null) {
  const dock = $("manualOpcDock");
  if (!dock) return;
  const open = forceOpen === null ? dock.classList.toggle("hidden") === false : Boolean(forceOpen);
  if (forceOpen !== null) dock.classList.toggle("hidden", !open);
  $("btnToggleManualOpc")?.classList.toggle("active", open);
}

/* ---------------- SERVER SSH & TELEMETRY ---------------- */

function updateTelemetryUI(info) {
  const online = Boolean(info && info.connected && info.slitho_ready);
  state.serverOnline = online;
  if (online) hideOfflineToast();

  $("serverDot").className = "status-dot " + (online ? "dot-ok" : "dot-warn");
  $("slithoDot").className = "status-dot " + (online ? "dot-ok" : "dot-muted");
  $("serverStatusLabel").textContent = online
    ? `${info.host} · ${info.cpu_cores || 64}c`
    : "Local Mode";
  if ($("serverStatusBtn")) {
    $("serverStatusBtn").title = online
      ? `Connected: ${info.username || ""}@${info.host} (${info.cpu_cores || 64} cores · ${info.latency_ms} ms)`
      : "Off-Campus / Local Mode — click to configure SSH Server";
  }

  $("telState").textContent = online ? "CONNECTED" : (info?.error ? `DISCONNECTED (${info.error.slice(0, 60)})` : "OFFLINE");
  $("telHost").textContent = info?.host || $("sshHost").value || "—";
  if ($("telFp")) $("telFp").textContent = info?.host_fingerprint || "Not verified yet";
  $("telUser").textContent = info?.username || $("sshUser").value || "—";
  $("telHw").textContent = info?.cpu_cores ? `${info.cpu_cores} cores · ${info.ram_available} / ${info.ram_total}` : "—";
  $("telSlitho").textContent = info?.slitho_ready ? `READY (${info.slitho_version || "Y-2026.06"})` : "Not detected";
  if ($("telOpenilt")) $("telOpenilt").textContent = info?.openilt_ready ? "READY (PyTorch CPU 32T)" : "Check local / server";
  $("telWorker").textContent = info?.worker_ready ? "DEPLOYED (~/autolitho/worker)" : "Not deployed — click Auto-Setup";
  $("telLatency").textContent = info?.latency_ms ? `${info.latency_ms} ms` : "—";
}

async function loadSshConfig() {
  try {
    const cfg = await apiFetch("/api/ssh/config");
    $("sshHost").value = cfg.host || "";
    $("sshPort").value = cfg.port || 22;
    $("sshUser").value = cfg.username || "";
    $("sshAuthMethod").value = cfg.auth_method || "password";
    $("sshKeyPath").value = cfg.key_path || "";
    $("sshSlithoPy").value = cfg.slitho_python || "/opt/synopsys/slitho/Y-2026.06/bin/slitho_python3";
    $("sshOmp").value = cfg.omp_threads || 8;
    $("sshRes").value = cfg.resolution_xy_nm || 40;
    syncSshAuthVisibility();
  } catch (_) {}
}

function syncSshAuthVisibility() {
  const isPass = $("sshAuthMethod").value === "password";
  $("sshPasswordGroup").classList.toggle("hidden", !isPass);
  $("sshKeyGroup").classList.toggle("hidden", isPass);
}

function readSshForm() {
  const pwd = $("sshPassword").value;
  return {
    host: $("sshHost").value.trim(),
    port: parseInt($("sshPort").value || "22", 10),
    username: $("sshUser").value.trim(),
    auth_method: $("sshAuthMethod").value,
    password: pwd ? pwd : null,
    key_path: $("sshKeyPath").value.trim() || null,
    slitho_python: $("sshSlithoPy").value.trim() || null,
    omp_threads: parseInt($("sshOmp").value || "8", 10),
    resolution_xy_nm: parseFloat($("sshRes").value || "40"),
  };
}

function updateSyncStatusUI(syncInfo) {
  state.serverSyncInfo = syncInfo || null;
  const connected = Boolean(syncInfo && (syncInfo.connected || syncInfo.ok || syncInfo.remote_hash8));
  const synced = Boolean(syncInfo && syncInfo.synced);
  const hash8 = String(syncInfo?.local_hash8 || "").slice(0, 8);
  const changed = Array.isArray(syncInfo?.changed_files) ? syncInfo.changed_files : [];
  const mode = String(syncInfo?.remote_python_mode || "unknown");
  const verShort = String(syncInfo?.version || "6.6.0").split(".").slice(0, 2).join(".");

  const badgeText = !connected
    ? (hash8 ? `Offline · Local (v${verShort} · ${hash8})` : "Sync Status: Offline")
    : synced
    ? `Synced (v${verShort} · ${hash8})`
    : "Server Outdated — Sync";
  const badgeCls = !connected ? "sync-badge sync-muted mono" : (synced ? "sync-badge sync-ok mono" : "sync-badge sync-warn mono");
  const badgeTitle = !connected
    ? (syncInfo?.error ? `Offline: ${syncInfo.error}` : "Connect to campus server to check SHA-256 sync status")
    : synced
    ? `Server ~/autolitho/core & workers match local SHA-256 (${hash8})`
    : `${changed.length} file(s) differ on server (${changed.slice(0, 5).join(", ")}${changed.length > 5 ? "…" : ""}) — click to sync now`;

  ["serverSyncBadge", "batchSyncBadge"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.className = badgeCls;
    el.textContent = badgeText;
    el.title = badgeTitle;
  });

  const parityText = mode === "full_parity"
    ? "Mode A · Full Parity (NumPy+SciPy)"
    : (mode === "stdlib_fallback" ? "Mode B · Stdlib Fallback" : "—");
  const parityCls = mode === "full_parity" ? "sync-badge sync-ok mono" : "sync-badge sync-warn mono";
  ["serverParityPill", "batchParityBadge"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    if (connected && (mode === "full_parity" || mode === "stdlib_fallback")) {
      el.classList.remove("hidden");
      el.className = parityCls;
      el.textContent = parityText;
      el.title = mode === "full_parity"
        ? `Desktop-identical backend.* solvers running on ${syncInfo?.remote_parity_python || "Linux Python"}`
        : "Pure-stdlib Mode B active (click Bootstrap Linux NumPy Venv for Mode A Full Parity)";
    } else {
      el.classList.add("hidden");
    }
  });

  if ($("telSync")) {
    $("telSync").textContent = !connected
      ? "Offline"
      : synced
      ? `SYNCED v${syncInfo.version || "6.6.0"} (${hash8})`
      : `OUTDATED (${changed.length} changed · local ${hash8})`;
  }
  if ($("telParity")) {
    $("telParity").textContent = !connected
      ? "—"
      : mode === "full_parity"
      ? `Full Parity (NumPy+SciPy · ${syncInfo.remote_parity_python || "python3"})`
      : `Stdlib Fallback (has_numpy=${Boolean(syncInfo.has_numpy)}, has_scipy=${Boolean(syncInfo.has_scipy)})`;
  }
}

async function checkServerSyncStatus() {
  try {
    const st = await apiFetch("/api/server/sync-status");
    updateSyncStatusUI(st);
    return st;
  } catch (err) {
    updateSyncStatusUI({ connected: false, synced: false, error: err.message });
    return null;
  }
}

async function syncServerCoreNow(bootstrapVenv = false) {
  const btns = [$("btnSyncServerCore"), $("btnBootstrapServerVenv"), $("btnBatchSyncNow")].filter(Boolean);
  btns.forEach((b) => (b.disabled = true));
  const label = bootstrapVenv ? "Syncing v6.6 core & bootstrapping ~/autolitho/venv (NumPy/SciPy)…" : "Delta-syncing AutoLitho v6.6 core & workers to campus server…";
  if ($("sshFeedback")) {
    $("sshFeedback").className = "feedback-box mono muted-xs";
    $("sshFeedback").textContent = label;
  }
  if ($("batchFormMsg")) $("batchFormMsg").textContent = label;
  try {
    const res = await apiFetch("/api/server/sync", {
      method: "POST",
      body: JSON.stringify({ force: false, bootstrap_venv: Boolean(bootstrapVenv) }),
    });
    updateSyncStatusUI({ ...res, connected: true });
    const upCnt = (res.uploaded_files || []).length;
    const skipCnt = (res.skipped_files || []).length;
    const venvTxt = res.venv_note ? ` · ${res.venv_note}` : "";
    const summary = `Server synced to v${res.version} (${res.local_hash8}): ${upCnt} uploaded, ${skipCnt} up-to-date, mode=${res.remote_python_mode} (${res.elapsed_sec}s)${venvTxt}`;
    if ($("sshFeedback")) {
      $("sshFeedback").className = res.ok ? "feedback-box mono ok" : "feedback-box mono err";
      $("sshFeedback").textContent = summary;
    }
    if ($("batchFormMsg")) $("batchFormMsg").textContent = summary;
    return res;
  } catch (err) {
    const errMsg = `Server sync failed: ${err.message}`;
    if ($("sshFeedback")) {
      $("sshFeedback").className = "feedback-box mono err";
      $("sshFeedback").textContent = errMsg;
    }
    if ($("batchFormMsg")) $("batchFormMsg").textContent = errMsg;
    return null;
  } finally {
    btns.forEach((b) => (b.disabled = false));
  }
}

async function probeServer() {
  $("serverStatusLabel").textContent = "Probing SSH…";
  try {
    const info = await apiFetch("/api/server/status");
    updateTelemetryUI(info);
    if (info.connected) {
      refreshTemplates();
      checkServerSyncStatus();
      checkRemoteServerBatches({ silent: true, allowAutoPull: true });
    } else {
      updateSyncStatusUI({ connected: false, synced: false, error: info.error || "Offline" });
    }
  } catch (err) {
    updateTelemetryUI({ connected: false, error: err.message });
    updateSyncStatusUI({ connected: false, synced: false, error: err.message });
  }
}

async function runSshBootstrap() {
  const fb = $("sshFeedback");
  fb.className = "feedback-box mono muted-xs";
  fb.textContent = "Connecting via Paramiko SSH, uploading headless S-Litho worker & syncing v6.6 core…";
  $("btnSshBootstrap").disabled = true;
  try {
    const res = await apiFetch("/api/ssh/bootstrap", {
      method: "POST",
      body: JSON.stringify(readSshForm()),
    });
    updateTelemetryUI(res);
    if (res.sync) updateSyncStatusUI({ ...res.sync, connected: true });
    else await checkServerSyncStatus();
    const syncPart = res.sync?.synced
      ? ` · Synced v${res.sync.version || "6.6.0"} (${res.sync.local_hash8 || ""}) [${res.sync.remote_python_mode || "ready"}]`
      : (res.sync?.error ? ` · Sync warning: ${res.sync.error}` : "");
    fb.className = "feedback-box mono ok";
    fb.textContent = `Connected to ${res.host} as ${res.username}. Deployed & compiled ${res.remote_worker_path} (${res.slitho_python_version}) in ${res.latency_ms} ms${syncPart}.`;
    await refreshTemplates();
    checkRemoteServerBatches({ silent: true, allowAutoPull: true });
  } catch (err) {
    fb.className = "feedback-box mono err";
    fb.textContent = `Bootstrap failed: ${err.message}`;
  } finally {
    $("btnSshBootstrap").disabled = false;
  }
}

async function runSshTestOnly() {
  const fb = $("sshFeedback");
  fb.className = "feedback-box mono muted-xs";
  fb.textContent = "Saving credentials and testing SSH reachability…";
  if ($("btnSshTest")) $("btnSshTest").disabled = true;
  try {
    await apiFetch("/api/ssh/configure", { method: "POST", body: JSON.stringify(readSshForm()) });
    const info = await apiFetch("/api/server/status");
    updateTelemetryUI(info);
    if (info.connected) {
      fb.className = "feedback-box mono ok";
      fb.textContent = `Connected to ${info.host} (${info.cpu_cores} cores, ${info.ram_available} free, ${info.latency_ms} ms).`;
      await refreshTemplates();
      await checkServerSyncStatus();
      checkRemoteServerBatches({ silent: true, allowAutoPull: true });
    } else {
      updateSyncStatusUI({ connected: false, synced: false, error: info.error || "unreachable" });
      fb.className = "feedback-box mono err";
      fb.textContent = `Connection failed: ${info.error || "unreachable"}`;
    }
  } catch (err) {
    fb.className = "feedback-box mono err";
    fb.textContent = `Error: ${err.message}`;
  } finally {
    if ($("btnSshTest")) $("btnSshTest").disabled = false;
  }
}

async function refreshTemplates() {
  try {
    const data = await apiFetch("/api/server/templates");
    const list = data.templates || [];
    $("tmplCount").textContent = `${list.length} found`;
    const sel = $("optTemplateSlo");
    const curVal = sel.value || state.pendingTemplateSlo || "";
    sel.innerHTML = `<option value="">Auto-Match (.slo by Wavelength)</option>`;
    for (const t of list) {
      const opt = document.createElement("option");
      opt.value = t.path;
      opt.textContent = `${t.name} (${t.source})`;
      sel.appendChild(opt);
    }
    if (curVal && list.some((t) => t.path === curVal)) {
      sel.value = curVal;
      state.pendingTemplateSlo = "";
    }

    const host = $("templateList");
    if (!list.length) {
      host.innerHTML = `<div class="empty-state">No .slo templates found on server.</div>`;
      return;
    }
    host.innerHTML = list
      .map(
        (t) => `
        <div class="ledger-row" style="cursor:pointer" data-slo="${escHtml(t.path)}">
          <div class="ledger-top">
            <span class="ledger-act mono">${escHtml(t.name)}</span>
            <span class="ledger-tag tag-ok">${escHtml(t.source)}</span>
          </div>
          <div class="ledger-nums">${escHtml(t.path)}</div>
        </div>`
      )
      .join("");
    host.querySelectorAll("[data-slo]").forEach((row) => {
      row.onclick = () => {
        $("optTemplateSlo").value = row.dataset.slo;
        state.pendingTemplateSlo = "";
        saveUserPrefs();
        $("sshFeedback").className = "feedback-box mono ok";
        $("sshFeedback").textContent = `Selected S-Litho template: ${row.dataset.slo}`;
      };
    });
  } catch (_) {}
}

/* ---------------- LAYOUT LIBRARY & OPTICS ---------------- */

function getSelectedLayoutObj() {
  return state.layouts.find((l) => l.id === state.selectedLayoutId) || state.layouts[0];
}

function syncOpticsInputsFromLayout(lay) {
  if (!lay) return;
  $("optWavelength").value = lay.wavelength_nm;
  $("optNA").value = lay.na;
  $("optDose").value = lay.dose_nominal;
  $("optDefocus").value = lay.defocus_delta_nm;
  $("optWindow").value = lay.window_nm;
  $("optEpeSpec").value = lay.epe_spec_nm;
  if ($("optSourceType")) $("optSourceType").value = lay.source_type || "conventional";
  if ($("optSigmaOut")) $("optSigmaOut").value = lay.sigma_outer ?? 0.65;
  if ($("optSigmaIn")) $("optSigmaIn").value = lay.sigma_inner ?? 0.35;
  if ($("optPoleAngle")) $("optPoleAngle").value = lay.pole_angle_deg ?? 45;
  if ($("optSourceRot")) $("optSourceRot").value = lay.source_rotation_deg ?? 0;
  if ($("optPolarization")) $("optPolarization").value = lay.polarization || "unpolarized";
  if ($("optImmersion")) $("optImmersion").value = lay.immersion_index ?? 1.0;
  if ($("optDoseDelta")) $("optDoseDelta").value = lay.dose_delta_pct ?? 8;
  refreshExposureLabels();
  drawPupilCanvas();
  updateScaleBars(lay.window_nm);
  $("gdsOpticsNote").value = `${lay.wavelength_nm} nm · NA ${Number(lay.na).toFixed(2)}`;
}

function readOpticsOverride() {
  return {
    wavelength_nm: parseFloat($("optWavelength").value || "405"),
    na: parseFloat($("optNA").value || "0.4"),
    dose_nominal: parseFloat($("optDose").value || "45"),
    defocus_delta_nm: parseFloat($("optDefocus").value || "250"),
    dose_delta_pct: parseFloat($("optDoseDelta")?.value || "8"),
    window_nm: parseFloat($("optWindow").value || "3200"),
    epe_spec_nm: parseFloat($("optEpeSpec").value || "45"),
    source_type: $("optSourceType")?.value || "conventional",
    sigma_outer: parseFloat($("optSigmaOut")?.value || "0.65"),
    sigma_inner: parseFloat($("optSigmaIn")?.value || "0.35"),
    pole_angle_deg: parseFloat($("optPoleAngle")?.value || "45"),
    source_rotation_deg: parseFloat($("optSourceRot")?.value || "0"),
    polarization: $("optPolarization")?.value || "unpolarized",
    immersion_index: parseFloat($("optImmersion")?.value || "1.0"),
    template_slo: $("optTemplateSlo").value || null,
  };
}

function renderLayoutList() {
  const host = $("layoutList");
  host.innerHTML = "";
  const customList = state.layouts.filter((l) => l.is_custom);
  const sampleList = state.layouts.filter((l) => !l.is_custom);
  if ($("myMaskCount")) $("myMaskCount").textContent = String(customList.length);
  if ($("sampleMaskCount")) $("sampleMaskCount").textContent = String(sampleList.length);
  if ($("btnTabMyMasks")) $("btnTabMyMasks").classList.toggle("active", state.layoutTab === "custom");
  if ($("btnTabSamples")) $("btnTabSamples").classList.toggle("active", state.layoutTab !== "custom");

  const visible = state.layoutTab === "custom" ? customList : sampleList;
  if (!visible.length && state.layoutTab === "custom") {
    host.innerHTML = `<div class="empty-state" style="padding:14px 8px;">No custom masks imported yet.<br/>Click <strong>+ Upload .GDS / .PNG</strong> above (or pick a clip from <em>Samples</em>) — your own files stay completely separate from demo samples.</div>`;
    return;
  }
  for (const lay of visible) {
    const el = document.createElement("div");
    el.className = "layout-item" + (lay.id === state.selectedLayoutId ? " active" : "");
    el.innerHTML = `
      <div>
        <div class="layout-item-name">${escHtml(lay.name)}</div>
        <div class="layout-item-sub">${escHtml(lay.category)} · ${escHtml(lay.window_nm)}nm · EPE ≤ ${escHtml(lay.epe_spec_nm)}nm</div>
      </div>
      <div style="display:flex;align-items:center;gap:4px;">
        ${lay.is_custom ? `<span class="custom-tag">MINE</span><button class="del-layout-btn" title="Remove mask" data-del="${escHtml(lay.id)}">×</button>` : ""}
      </div>
    `;
    el.onclick = (ev) => {
      if (state.busy) return;
      if (ev.target.dataset && ev.target.dataset.del) {
        ev.stopPropagation();
        deleteCustomLayout(ev.target.dataset.del);
        return;
      }
      state.selectedLayoutId = lay.id;
      state.pinnedDimIdx = null;
      clearFeatureHighlight();
      syncOpticsInputsFromLayout(lay);
      renderLayoutList();
      runManualSim({});
    };
    host.appendChild(el);
  }
}

async function deleteCustomLayout(id) {
  try {
    const res = await apiFetch(`/api/layouts/${encodeURIComponent(id)}`, { method: "DELETE" });
    state.layouts = res.layouts;
    if (state.selectedLayoutId === id && state.layouts.length) {
      state.selectedLayoutId = state.layouts[0].id;
      syncOpticsInputsFromLayout(state.layouts[0]);
    }
    renderLayoutList();
    populateCompactLayoutSelect();
    runManualSim({});
  } catch (err) {
    setBusy(false, `Could not delete layout: ${err.message}`, true);
  }
}

let _liveManualTimer = null;

function renderRecipeControls(recipeObj = {}, sourceLabel = null) {
  const box = $("recipeControls");
  if (!box) return;
  box.innerHTML = "";
  const nonZero = Object.values(recipeObj || {}).some((v) => Math.abs(Number(v) || 0) > 1e-6);
  if ($("opcSourceBadge")) {
    $("opcSourceBadge").textContent = sourceLabel || (nonZero ? "Recipe: Active OPC" : "Recipe: Unmodified (0 nm)");
  }
  const roleClass = (k) => {
    if (k.includes("mousebite")) return "opc-dot-red";
    if (k.includes("bias")) return "opc-dot-gray";
    return "opc-dot-amber";
  };
  for (const [key, label] of Object.entries(RECIPE_LABELS)) {
    const [lo, hi] = state.paramBounds[key] || [-100, 300];
    const val = Math.round(Number(recipeObj[key] ?? 0));
    const div = document.createElement("div");
    div.className = "opc-sl-row";
    div.innerHTML = `
      <div class="opc-sl-top">
        <span class="${roleClass(key)}">${label}</span>
        <span id="rec_val_${key}" class="mono">${val} nm</span>
      </div>
      <input id="rec_${key}" type="range" step="5" min="${lo}" max="${hi}" value="${val}" />
    `;
    const inp = div.querySelector("input");
    const valSpan = div.querySelector(`#rec_val_${key}`);
    inp.oninput = () => {
      valSpan.textContent = `${inp.value} nm`;
      if ($("opcSourceBadge")) $("opcSourceBadge").textContent = "Recipe: Manual Slider Edit";
      if ($("chkLiveManual")?.checked && state.engineMode === "local" && !state.busy) {
        if (_liveManualTimer) clearTimeout(_liveManualTimer);
        _liveManualTimer = setTimeout(() => runManualSim(null, true), 130);
      }
    };
    box.appendChild(div);
  }
}

function readRecipeFromInputs() {
  const out = {};
  for (const key of Object.keys(RECIPE_LABELS)) {
    const el = $(`rec_${key}`);
    out[key] = el ? parseFloat(el.value || "0") : 0;
  }
  return out;
}

/* ---------------- VIEWPORT, METRICS & CHARTS ---------------- */

function updatePanels(panels) {
  if (!panels) return;
  const pairs = [
    ["imgTarget", panels.target_png],
    ["imgMask", panels.mask_png],
    ["imgWafer", panels.wafer_png],
    ["imgError", panels.error_png],
  ];
  for (const [id, src] of pairs) {
    const img = $(id);
    if (!img || !src) continue;
    img.src = src;
    img.closest(".vp-frame")?.classList.remove("vp-pending");
  }
}

function renderHotspots(metrics) {
  const strip = $("hotspotStrip");
  const hs = metrics?.hotspots || [];
  const pills = [];
  const clr = metrics?.min_wafer_clearance_nm;
  if (clr !== null && clr !== undefined && Number.isFinite(Number(clr))) {
    const clrVal = Number(clr);
    if ((metrics.bridging_count || 0) > 0 || clrVal <= 0) {
      pills.push(`<span class="hs-pill" title="Worst-corner inter-net wafer clearance is 0 nm (bridging short)">Min Wafer Clearance: 0.0 nm · BRIDGING</span>`);
    } else if (clrVal < 25.0) {
      pills.push(`<span class="hs-pill warn" title="Worst-corner inter-net wafer clearance is below the 25 nm guard margin">NEAR_BRIDGE_MARGIN · Min Wafer Clearance: ${escHtml(clrVal.toFixed(1))} nm</span>`);
    } else {
      pills.push(`<span class="hs-pill ok" title="Worst-corner inter-net Euclidean wafer clearance across process corners">Min Wafer Clearance: ${escHtml(clrVal.toFixed(1))} nm · LRC OK</span>`);
    }
  }
  if (!hs.length) {
    if (!pills.length) {
      strip.innerHTML = `<span class="hs-pill ok">PASS · Zero critical hotspots detected</span>`;
    } else {
      pills.push(`<span class="hs-pill ok">PASS · Zero critical hotspots</span>`);
      strip.innerHTML = pills.join("");
    }
    return;
  }
  for (const h of hs) {
    const cls = h.kind === "NEAR_BRIDGE_MARGIN" ? "hs-pill warn" : "hs-pill";
    pills.push(
      `<span class="${cls}" title="${escHtml(h.recommendation)}">${escHtml(h.kind)} · ${escHtml(h.error_nm)}nm @ (${escHtml(h.x_nm)}, ${escHtml(h.y_nm)}) — ${escHtml(h.recommendation)}</span>`
    );
  }
  strip.innerHTML = pills.join("");
}

function renderKpis(metrics, baselineMetrics = null, extra = {}) {
  $("kpiScore").textContent = metrics.composite_score.toFixed(2);
  $("kpiEpe").textContent = `${metrics.epe_mean_nm.toFixed(1)} / ${metrics.epe_max_nm.toFixed(0)} nm`;
  $("kpiL2").textContent = `${metrics.l2_pct.toFixed(2)}%`;
  $("kpiPvb").textContent = `${metrics.pvband_pct.toFixed(1)}%`;
  $("kpiShots").textContent = `${metrics.mrc_shots} rects`;

  const hasClr = metrics.min_wafer_clearance_nm !== null && metrics.min_wafer_clearance_nm !== undefined && Number.isFinite(Number(metrics.min_wafer_clearance_nm));
  const clrVal = hasClr ? Number(metrics.min_wafer_clearance_nm) : null;
  const clrTag = hasClr ? ` · Clr ${clrVal.toFixed(1)}nm` : "";

  if (baselineMetrics) {
    const scImp = extra.improvement_pct ?? 0;
    const epeImp = extra.epe_reduction_pct ?? 0;
    const pvbImp = extra.pvband_reduction_pct ?? 0;

    $("kpiScoreDelta").textContent = `${baselineMetrics.composite_score.toFixed(1)} → ${metrics.composite_score.toFixed(1)} (${fmtDeltaPct(scImp, 1)})${clrTag}`;
    const clrWarn = hasClr && clrVal < 25.0;
    $("kpiScoreDelta").className = "m-sub mono " + (clrWarn ? (clrVal <= 0 ? "bad" : "warn") : (scImp > 5 ? "good" : "warn"));

    $("kpiEpeDelta").textContent = `Violations ${baselineMetrics.epe_violations} → ${metrics.epe_violations} (${fmtDeltaPct(epeImp, 1)})`;
    $("kpiEpeDelta").className = "m-sub mono " + (metrics.epe_violations <= baselineMetrics.epe_violations ? "good" : "bad");

    $("kpiL2Delta").textContent = `Base ${baselineMetrics.l2_pct.toFixed(2)}% → ${metrics.l2_pct.toFixed(2)}%`;
    $("kpiL2Delta").className = "m-sub mono " + (metrics.l2_pct <= baselineMetrics.l2_pct ? "good" : "warn");

    $("kpiPvbDelta").textContent = `${Math.round(metrics.pvband_area_nm2).toLocaleString()} nm² (${fmtDeltaPct(pvbImp, 1)})`;
    $("kpiPvbDelta").className = "m-sub mono " + (pvbImp >= 0 ? "good" : "warn");

    $("kpiRuntime").textContent = `${extra.total_evals || 1} evals · ${extra.total_sec || metrics.runtime_sec}s`;
  } else {
    const topoFail = (metrics.bridging_count || 0) > 0 || (metrics.pinching_count || 0) > 0 || (metrics.sraf_print_count || 0) > 0;
    if (topoFail) {
      $("kpiScoreDelta").textContent = `LRC FAIL (${metrics.bridging_count || 0} short, ${metrics.pinching_count || 0} open)${clrTag}`;
      $("kpiScoreDelta").className = "m-sub mono bad";
    } else if (hasClr && clrVal < 25.0) {
      $("kpiScoreDelta").textContent = `NEAR BRIDGE · Clr ${clrVal.toFixed(1)}nm`;
      $("kpiScoreDelta").className = "m-sub mono warn";
    } else {
      $("kpiScoreDelta").textContent = (metrics.passed_spec ? "PASS SPEC · LRC OK" : "Needs OPC · LRC OK") + clrTag;
      $("kpiScoreDelta").className = "m-sub mono " + (metrics.passed_spec ? "good" : "warn");
    }
    $("kpiEpeDelta").textContent = `Violations: ${metrics.epe_violations} (≤${metrics.epe_spec_nm}nm)`;
    $("kpiEpeDelta").className = "m-sub mono " + (metrics.epe_violations === 0 ? "good" : "bad");
    $("kpiL2Delta").textContent = `${metrics.l2_pixels.toFixed(0)} err px`;
    $("kpiL2Delta").className = "m-sub mono";
    $("kpiPvbDelta").textContent = `${Math.round(metrics.pvband_area_nm2).toLocaleString()} nm²`;
    $("kpiPvbDelta").className = "m-sub mono";
    $("kpiRuntime").textContent = `${metrics.runtime_sec}s · ${metrics.engine_name.split("(")[0].trim()}`;
  }
}

function drawSvgChart(svgId, points) {
  const svg = $(svgId);
  if (!svg) return;
  if (!points || points.length < 2) {
    svg.innerHTML = `<text x="280" y="105" text-anchor="middle" fill="#71717a" font-size="11.5" font-family="JetBrains Mono, monospace">Run an optimization or evolution to plot convergence</text>`;
    return;
  }
  const W = 560, H = svgId === "evoChart" ? 200 : 210;
  const padL = 36, padR = 14, padT = 14, padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const scores = points.map((p) => p.score);
  const epes = points.map((p) => p.epe);
  const pvbs = points.map((p) => p.pvb);
  const maxVal = Math.max(...scores, ...epes, ...pvbs, 10) * 1.12;

  const xAt = (i) => padL + (i / Math.max(points.length - 1, 1)) * plotW;
  const yAt = (v) => padT + plotH - (Math.max(0, v) / maxVal) * plotH;
  const pathOf = (arr) => arr.map((v, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");

  let grid = "";
  for (let g = 0; g <= 4; g++) {
    const val = (maxVal * g) / 4;
    const y = yAt(val);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(255,255,255,0.06)" stroke-width="1" />`;
    grid += `<text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="#71717a" font-size="9.5" font-family="JetBrains Mono, monospace">${val.toFixed(0)}</text>`;
  }
  const xStride = Math.max(1, Math.ceil((points.length - 1) / 11));
  const xLabels = points
    .map((p, i) =>
      i === 0 || i === points.length - 1 || i % xStride === 0
        ? `<text x="${xAt(i).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#71717a" font-size="9.5" font-family="JetBrains Mono, monospace">${escHtml(p.label)}</text>`
        : ""
    )
    .join("");
  const dotStride = points.length <= 35 ? 1 : Math.ceil(points.length / 30);
  const dots = (arr, color) =>
    arr
      .map((v, i) =>
        i === 0 || i === arr.length - 1 || i % dotStride === 0
          ? `<circle cx="${xAt(i).toFixed(1)}" cy="${yAt(v).toFixed(1)}" r="${points.length <= 35 ? 2.8 : 2.0}" fill="${color}" />`
          : ""
      )
      .join("");

  svg.innerHTML = `
    ${grid}${xLabels}
    <path d="${pathOf(pvbs)}" fill="none" stroke="#4a90c2" stroke-width="1.8" />
    <path d="${pathOf(epes)}" fill="none" stroke="#22b26c" stroke-width="1.9" />
    <path d="${pathOf(scores)}" fill="none" stroke="#e5a00d" stroke-width="2.2" />
    ${dots(pvbs, "#4a90c2")}${dots(epes, "#22b26c")}${dots(scores, "#e5a00d")}
  `;
}

function renderTrace(history) {
  $("traceCount").textContent = `${history?.length || 0} steps`;
  const host = $("traceList");
  if (!history || !history.length) {
    host.innerHTML = `<div class="empty-state">No optimization steps yet.</div>`;
    return;
  }
  host.innerHTML = history
    .map(
      (s) => `
      <div class="ledger-row ${s.accepted ? "kept" : "reverted"}">
        <div class="ledger-top">
          <span class="ledger-act">${escHtml(s.action)}</span>
          <span class="ledger-tag ${s.accepted ? "tag-ok" : "tag-rev"}">${s.accepted ? "KEPT" : "REVERTED"}</span>
        </div>
        <div class="ledger-sub">${escHtml(s.diagnosis)}</div>
        <div class="ledger-nums">Score ${s.metrics.composite_score.toFixed(2)} · EPE ${s.metrics.epe_mean_nm.toFixed(1)}nm (max ${s.metrics.epe_max_nm.toFixed(0)}nm) · L2 ${s.metrics.l2_pct.toFixed(2)}% · PVB ${s.metrics.pvband_pct.toFixed(1)}%</div>
      </div>`
    )
    .join("");
}

function renderPlaybook(pb) {
  if (!pb) return;
  $("genIndicator").textContent = `Gen ${pb.champion_generation} · ${pb.total_simulations} runs`;
  $("evChampTag").textContent = `Champion Gen ${pb.champion_generation}`;

  const pol = pb.active_policy || {};
  $("activePolicyBox").innerHTML = [
    ["Serif Gain", pol.serif_gain ?? 1.0],
    ["Hammer Gain", pol.hammerhead_gain ?? 1.0],
    ["Mousebite Gain", pol.mousebite_gain ?? 1.0],
    ["Bias Gain", pol.bias_gain ?? 0.65],
    ["SRAF Gain", pol.sraf_gain ?? 1.0],
    ["PVB Weight", pol.pv_loss_weight ?? 0.5],
  ]
    .map(([k, v]) => `<div class="pol-item"><div class="pol-k">${escHtml(k)}</div><div class="pol-v">${Number(v).toFixed(2)}</div></div>`)
    .join("");

  const entries = Object.entries(pb.recipes_by_layout || {});
  $("playbookView").innerHTML = entries.length
    ? entries
        .map(([lid, info]) => {
          const rec = info?.recipe || {};
          return `
        <div class="ledger-row kept">
          <div class="ledger-top">
            <span class="ledger-act mono">${escHtml(lid)}</span>
            <span class="ledger-tag tag-ok">Score ${escHtml(info?.score)}</span>
          </div>
          <div class="ledger-sub">${escHtml(info?.engine)} · ${escHtml(info?.updated_at)}</div>
          <div class="ledger-nums">EPE ${escHtml(info?.epe_mean_nm)}nm · L2 ${escHtml(info?.l2_pct)}% · PVB ${escHtml(info?.pvband_pct)}% | bias=${escHtml(rec.edge_bias_nm ?? 0)}, serif=${escHtml(rec.serif_size_nm ?? 0)}, hammer=${escHtml(rec.hammerhead_ext_nm ?? 0)}, mbite=${escHtml(rec.mousebite_size_nm ?? 0)}</div>
        </div>`;
        })
        .join("")
    : `<div class="empty-state">No learned layout recipes yet. Run an optimization to seed the playbook.</div>`;

  const gens = pb.generations || [];
  $("evolutionList").innerHTML = gens.length
    ? gens
        .slice()
        .reverse()
        .map(
          (g) => `
        <div class="ledger-row ${g.promoted ? "kept" : "reverted"}">
          <div class="ledger-top">
            <span class="ledger-act">Gen ${escHtml(g.generation)} · ${escHtml(g.mutation)}</span>
            <span class="ledger-tag ${g.promoted ? "tag-ok" : "tag-rev"}">${g.promoted ? "PROMOTED" : "REVERTED"}</span>
          </div>
          <div class="ledger-sub">${escHtml(g.engine)} · ${escHtml(g.timestamp)} · Base ${escHtml(g.avg_baseline_score)} → Opt ${escHtml(g.avg_score)}</div>
          <div class="ledger-nums">Avg EPE ${escHtml(g.avg_epe_nm)}nm · Avg L2 ${escHtml(g.avg_l2_pct)}% · Avg PVB ${escHtml(g.avg_pvband_pct)}% · ${escHtml(g.evals)} evals</div>
        </div>`
        )
        .join("")
    : `<div class="empty-state">No evolution generations run yet.</div>`;

  drawSvgChart(
    "evoChart",
    gens.length >= 2
      ? gens.map((g) => ({ label: `G${g.generation}`, score: g.avg_score, epe: g.avg_epe_nm, pvb: g.avg_pvband_pct }))
      : []
  );
}

/* ---------------- SIMULATION & OPTIMIZATION CALLS ---------------- */

let _simSeq = 0;

function clearPendingShimmers() {
  document.querySelectorAll(".vp-frame.vp-pending").forEach((el) => el.classList.remove("vp-pending"));
}

async function runManualSim(overrideRecipe = null, silentBusy = false, forceLocal = false) {
  const seq = ++_simSeq;
  const recipe = overrideRecipe !== null ? overrideRecipe : readRecipeFromInputs();
  if (overrideRecipe !== null) {
    const isZero = Object.keys(recipe).length === 0;
    renderRecipeControls(recipe, isZero ? "Recipe: Unmodified (0 nm)" : "Recipe: Manual Edit");
  }
  const optics = readOpticsOverride();
  refreshExposureLabels();
  updateScaleBars(optics.window_nm);
  saveUserPrefs();

  if (!forceLocal && state.engineMode === "slitho" && !state.serverOnline && !silentBusy) {
    showOfflineToast("S-Litho server is disconnected — switch to Offline Local Optical mode to simulate?", () => runManualSim(overrideRecipe, false));
  }

  if (!silentBusy) {
    setBusy(
      true,
      state.engineMode === "slitho"
        ? `Running headless Synopsys S-Litho on ${$("sshHost").value || "remote server"}…`
        : `Simulating ${state.selectedLayoutId} on Local Optical Engine…`
    );
  }
  try {
    const useEngine = (forceLocal || (silentBusy && state.engineMode === "slitho" && !state.serverOnline)) ? "local" : state.engineMode;
    const data = await apiFetch("/api/simulate", {
      method: "POST",
      body: JSON.stringify({
        layout_id: state.selectedLayoutId,
        engine_mode: useEngine,
        recipe,
        optics,
        generate_exports: !silentBusy,
      }),
    });
    if (seq !== _simSeq) return;
    state.lastOptResult = null;
    state.viewMode = "best";
    $("btnViewOpt")?.classList.add("active");
    $("btnViewBase")?.classList.remove("active");
    if (data.exports && data.exports.report_url) {
      $("linkExportGds").href = data.exports.gds_url;
      $("linkExportScript").href = data.exports.script_url;
      if ($("linkExportReport")) $("linkExportReport").href = data.exports.report_url;
      $("exportActions").classList.remove("hidden");
    } else if (!silentBusy) {
      $("exportActions").classList.add("hidden");
    }
    updatePanels(data.panels);
    const hasDiffBase = data.baseline_metrics && data.baseline_metrics.composite_score !== data.metrics.composite_score;
    const simExtra = hasDiffBase ? {
      improvement_pct: data.baseline_metrics.composite_score > 1e-6
        ? (100 * (data.baseline_metrics.composite_score - data.metrics.composite_score)) / data.baseline_metrics.composite_score : 0,
      epe_reduction_pct: data.baseline_metrics.epe_mean_nm > 1e-6
        ? (100 * (data.baseline_metrics.epe_mean_nm - data.metrics.epe_mean_nm)) / data.baseline_metrics.epe_mean_nm : 0,
      pvband_reduction_pct: data.baseline_metrics.pvband_pct > 1e-6
        ? (100 * (data.baseline_metrics.pvband_pct - data.metrics.pvband_pct)) / data.baseline_metrics.pvband_pct : 0,
      total_evals: 1,
      total_sec: data.metrics.runtime_sec,
    } : {};
    data._hasDiffBase = Boolean(hasDiffBase);
    data._extra = simExtra;
    state.lastSimResult = data;
    renderKpis(data.metrics, hasDiffBase ? data.baseline_metrics : null, simExtra);
    renderHotspots(data.metrics);
    renderDimensionsTable(data.mask_rects || data.layout?.rects || [], data.layout.window_nm);
    updateScaleBars(data.layout.window_nm);
    $("viewportMeta").textContent = `${data.engine_name} · ${data.layout.name} (${data.layout.window_nm} nm)`;
    if (!silentBusy || !state.busy) {
      setBusy(false, `Simulated ${data.layout.name} in ${data.metrics.runtime_sec}s on ${data.engine_name}.`);
    }
  } catch (err) {
    if (seq !== _simSeq) return;
    clearPendingShimmers();
    if (!silentBusy || !state.busy) {
      setBusy(false, `Simulation failed: ${err.message}`, true);
    }
    if (!forceLocal && state.engineMode === "slitho" && !silentBusy) {
      showOfflineToast(`S-Litho unreachable (${err.message.slice(0, 70)}). Switch to Local Optical?`, () => runManualSim(overrideRecipe, false));
    }
  }
}

async function runOptimization() {
  const solver = $("solverSelect").value;
  const iterations = Math.max(1, Math.min(5000, parseInt($("iterInput")?.value || "4", 10) || 4));
  const packSize = Math.max(4, Math.min(32, parseInt($("packInput")?.value || "6", 10) || 6));
  const usePlaybook = $("chkPlaybook").checked;
  const slithoSignoff = $("chkSlithoSignoff").checked;
  const optics = readOpticsOverride();
  saveUserPrefs();

  if (state.engineMode === "slitho" && !state.serverOnline) {
    showOfflineToast("S-Litho server is disconnected. Switch to Local Optical & run now?", () => runOptimization());
    setBusy(false, "S-Litho is offline — use the bottom popup to switch to Local Optical, or connect in Server.", true);
    return;
  }

  $("btnStopOptimize")?.classList.remove("hidden");
  setBusy(
    true,
    state.engineMode === "slitho"
      ? `Streaming ${solver} (${iterations} iters) LIVE on Synopsys S-Litho…`
      : `Streaming ${solver} (${iterations} iterations) live…`
  );

  const liveHistory = [];
  let baselineMetrics = null;

  try {
    const res = await fetch("/api/optimize/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        layout_id: state.selectedLayoutId,
        engine_mode: state.engineMode,
        solver,
        iterations,
        pack_size: packSize,
        use_playbook: usePlaybook,
        slitho_signoff: slithoSignoff,
        optics,
      }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalData = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const ln of lines) {
        if (!ln.trim()) continue;
        const msg = JSON.parse(ln);
        if (msg.type === "error") throw new Error(msg.detail || "Optimization stream error");

        if (msg.type === "step") {
          const st = msg.step;
          liveHistory.push(st);
          if (!baselineMetrics) baselineMetrics = st.metrics;
          if (msg.panels) {
            $("viewportGrid").classList.remove("loading");
            updatePanels(msg.panels);
          }
          const bSc = Math.max(baselineMetrics.composite_score || 1, 1e-6);
          const bEpe = Math.max(baselineMetrics.epe_mean_nm || 1, 1e-6);
          const bPvb = Math.max(baselineMetrics.pvband_pct || 1, 1e-6);
          const liveDelta = {
            improvement_pct: (100 * (bSc - st.metrics.composite_score)) / bSc,
            epe_reduction_pct: (100 * (bEpe - st.metrics.epe_mean_nm)) / bEpe,
            pvband_reduction_pct: (100 * (bPvb - st.metrics.pvband_pct)) / bPvb,
            total_evals: liveHistory.length,
            total_sec: st.metrics.runtime_sec,
          };
          renderKpis(st.metrics, baselineMetrics, liveDelta);
          renderHotspots(st.metrics);
          renderTrace(liveHistory);
          drawSvgChart(
            "convChart",
            liveHistory.map((h, i) => ({
              label: `S${i}`,
              score: h.metrics.composite_score,
              epe: h.metrics.epe_mean_nm,
              pvb: h.metrics.pvband_pct,
            }))
          );
          $("opMessage").textContent = `Live Step ${liveHistory.length - 1}: ${st.action} — Score ${st.metrics.composite_score.toFixed(2)} · EPE ${st.metrics.epe_mean_nm.toFixed(1)} nm`;
        } else if (msg.type === "done") {
          finalData = msg.result;
        }
      }
    }

    if (!finalData) throw new Error("Optimization stream ended without final result.");

    state.lastOptResult = finalData;
    state.lastSimResult = null;
    state.viewMode = "best";
    state.pinnedDimIdx = null;
    clearFeatureHighlight();
    $("btnViewOpt").classList.add("active");
    $("btnViewBase").classList.remove("active");

    updatePanels(finalData.best_panels);
    renderKpis(finalData.best_metrics, finalData.baseline_metrics, finalData);
    renderHotspots(finalData.best_metrics);
    renderDimensionsTable(finalData.mask_rects || finalData.layout?.rects || [], finalData.layout.window_nm);
    updateScaleBars(finalData.layout.window_nm);
    if (finalData.best_recipe && "edge_bias_nm" in finalData.best_recipe) {
      renderRecipeControls(finalData.best_recipe, `Recipe: Set by ${finalData.optimizer}`);
    }
    if (finalData.best_recipe && finalData.best_recipe.smo_source) {
      const s = finalData.best_recipe.smo_source;
      if ($("optSourceType") && s.source_type) $("optSourceType").value = s.source_type;
      if ($("optSigmaOut") && s.sigma_outer != null) $("optSigmaOut").value = s.sigma_outer;
      if ($("optSigmaIn") && s.sigma_inner != null) $("optSigmaIn").value = s.sigma_inner;
      if ($("optPoleAngle") && s.pole_angle_deg != null) $("optPoleAngle").value = s.pole_angle_deg;
      refreshExposureLabels();
      drawPupilCanvas();
    }
    renderTrace(finalData.history);
    renderPlaybook(finalData.playbook_summary);

    $("chartTitle").textContent = "Convergence Curve";
    drawSvgChart(
      "convChart",
      finalData.history.map((h, i) => ({
        label: `S${i}`,
        score: h.metrics.composite_score,
        epe: h.metrics.epe_mean_nm,
        pvb: h.metrics.pvband_pct,
      }))
    );

    $("linkExportGds").href = finalData.exports.gds_url;
    $("linkExportScript").href = finalData.exports.script_url;
    if ($("linkExportReport") && finalData.exports.report_url) {
      $("linkExportReport").href = finalData.exports.report_url;
    }
    if (finalData.wire_proof && Object.keys(finalData.wire_proof).length) {
      renderWireProofBoxes(finalData.wire_proof);
    }
    $("exportActions").classList.remove("hidden");
    $("viewportMeta").textContent = `${finalData.engine_name} · ${finalData.optimizer} · ${finalData.total_evals} evals (${finalData.total_sec}s)`;
    const fmtImp = (v) => fmtDeltaPct(v, 1);
    setBusy(
      false,
      `Completed ${finalData.optimizer}: score ${fmtImp(finalData.improvement_pct)}, EPE ${fmtImp(finalData.epe_reduction_pct)} across ${finalData.total_evals} evaluations (${finalData.total_sec}s).`
    );
    notifyRunFinished(
      `AutoLitho Complete — ${finalData.layout?.name || "Mask"}`,
      `${finalData.optimizer}: Score ${fmtImp(finalData.improvement_pct)} · EPE ${finalData.best_metrics.epe_mean_nm.toFixed(1)} nm (${finalData.total_sec}s)`
    );
  } catch (err) {
    setBusy(false, `Optimization failed: ${err.message}`, true);
    if (state.engineMode === "slitho") {
      showOfflineToast(`S-Litho failed (${err.message.slice(0, 70)}). Switch to Local Optical & run?`, () => runOptimization());
    }
  } finally {
    const stopBtn = $("btnStopOptimize");
    if (stopBtn) {
      stopBtn.classList.add("hidden");
      stopBtn.disabled = false;
    }
  }
}

async function runSelfImprovement() {
  const layoutIds =
    state.engineMode === "slitho"
      ? ["isolated_bar", "h_bar_pullback"]
      : ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "contact_array_2x2"];

  if ($("evChampTag")) $("evChampTag").textContent = "Evolving (+3 gens)…";
  setBusy(true, `Running Recursive Self-Improvement (+3 generations across ${layoutIds.length} layouts)…`);
  try {
    const data = await apiFetch("/api/self-improve", {
      method: "POST",
      body: JSON.stringify({
        engine_mode: state.engineMode,
        layout_ids: layoutIds,
        num_generations: 3,
        iters_per_layout: state.engineMode === "slitho" ? 2 : 3,
      }),
    });
    const pb = await apiFetch("/api/playbook");
    renderPlaybook(pb);
    const last = data.generations_run[data.generations_run.length - 1];
    setBusy(
      false,
      `Evolution finished in ${data.total_sec}s · Champion Gen ${data.champion_generation} (avg score ${last.avg_score}, EPE ${last.avg_epe_nm} nm).`
    );
    notifyRunFinished(
      "AutoLitho Self-Improvement Complete",
      `Champion Gen ${data.champion_generation} · Avg Score ${last.avg_score} (${data.total_sec}s)`
    );
  } catch (err) {
    if ($("evChampTag")) $("evChampTag").textContent = `Evolution failed: ${err.message.slice(0, 60)}`;
    setBusy(false, `Self-improvement failed: ${err.message}`, true);
  }
}

/* ---------------- CUSTOM DATA IMPORTERS (.GDS & .PNG) ---------------- */

async function importGdsFile() {
  const fileInput = $("gdsFileInput");
  if (!fileInput.files || !fileInput.files.length) {
    setBusy(false, "Choose a .gds file first.", true);
    return;
  }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("name", $("gdsName").value.trim());
  if ($("gdsLayer").value !== "") fd.append("layer", $("gdsLayer").value);
  if ($("gdsWindow").value !== "") fd.append("window_nm", $("gdsWindow").value);
  fd.append("wavelength_nm", $("optWavelength").value || "193");
  fd.append("na", $("optNA").value || "1.35");
  fd.append("dose_nominal", $("optDose").value || "45");
  fd.append("immersion_index", $("optImmersion")?.value || "1.44");
  fd.append("source_type", $("optSourceType")?.value || "quasar");

  setBusy(true, `Parsing GDSII file ${fileInput.files[0].name}…`);
  try {
    const res = await apiFetch("/api/layouts/import-gds", { method: "POST", body: fd });
    state.layouts = res.layouts;
    state.selectedLayoutId = res.layout.id;
    state.layoutTab = "custom";
    syncOpticsInputsFromLayout(res.layout);
    renderLayoutList();
    populateCompactLayoutSelect();
    switchView("studio");
    await runManualSim({});
    setBusy(
      false,
      `Imported GDS '${res.layout.name}' (${res.meta.rect_count} shapes, layer ${res.meta.chosen_layer}, ${res.meta.detected_outer_corners} outer / ${res.meta.detected_inner_corners} inner corners detected).`
    );
  } catch (err) {
    setBusy(false, `GDS import error: ${err.message}`, true);
  }
}

async function importImageFile() {
  const fileInput = $("imgFileInput");
  if (!fileInput.files || !fileInput.files.length) {
    setBusy(false, "Choose a .png/.bmp/.jpg mask image first.", true);
    return;
  }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("name", $("imgName").value.trim());
  fd.append("window_nm", $("imgWindow").value || "3200");
  fd.append("threshold", $("imgThresh").value || "0.5");
  fd.append("invert", $("imgInvert").checked ? "true" : "false");
  fd.append("wavelength_nm", $("optWavelength").value || "193");
  fd.append("na", $("optNA").value || "1.35");
  fd.append("dose_nominal", $("optDose").value || "45");
  fd.append("immersion_index", $("optImmersion")?.value || "1.44");
  fd.append("source_type", $("optSourceType")?.value || "quasar");

  setBusy(true, `Converting mask image ${fileInput.files[0].name}…`);
  try {
    const res = await apiFetch("/api/layouts/import-image", { method: "POST", body: fd });
    state.layouts = res.layouts;
    state.selectedLayoutId = res.layout.id;
    state.layoutTab = "custom";
    syncOpticsInputsFromLayout(res.layout);
    renderLayoutList();
    populateCompactLayoutSelect();
    switchView("studio");
    await runManualSim({});
    setBusy(
      false,
      `Imported '${res.layout.name}' (${res.meta.rect_count} shapes, fill ${res.meta.fill_ratio_pct}%, ${res.meta.detected_outer_corners} outer corners detected).`
    );
  } catch (err) {
    setBusy(false, `Image import error: ${err.message}`, true);
  }
}

/* ---------------- INTERACTIVE MASK DRAWING CANVAS ---------------- */

function pxToNm(px, py) {
  const canvas = $("maskCanvas");
  const win = parseFloat($("drawWindowNm").value || "3200");
  const half = win / 2;
  const x = -half + (px / canvas.width) * win;
  const y = half - (py / canvas.height) * win;
  const snap = 40;
  return [Math.round(x / snap) * snap, Math.round(y / snap) * snap];
}

function nmToPx(xNm, yNm) {
  const canvas = $("maskCanvas");
  const win = parseFloat($("drawWindowNm").value || "3200");
  const half = win / 2;
  return [((xNm + half) / win) * canvas.width, ((half - yNm) / win) * canvas.height];
}

function drawCanvas() {
  const canvas = $("maskCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#0c0c0e";
  ctx.fillRect(0, 0, W, H);

  // Cleanroom reticle grid
  ctx.strokeStyle = "rgba(255,255,255,0.05)";
  ctx.lineWidth = 1;
  const step = W / 16;
  for (let i = 1; i < 16; i++) {
    ctx.beginPath(); ctx.moveTo(i * step, 0); ctx.lineTo(i * step, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i * step); ctx.lineTo(W, i * step); ctx.stroke();
  }
  // Center crosshairs
  ctx.strokeStyle = "rgba(229,160,13,0.22)";
  ctx.beginPath(); ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();

  // Drawn rectangles (+1 chrome first, then -1 cutouts)
  const renderRect = (r, isPreview = false) => {
    const [x0, y0] = nmToPx(r.cx - r.width / 2, r.cy + r.height / 2);
    const [x1, y1] = nmToPx(r.cx + r.width / 2, r.cy - r.height / 2);
    if (r.polarity > 0) {
      ctx.fillStyle = isPreview ? "rgba(229,160,13,0.35)" : "rgba(161,161,170,0.85)";
      ctx.strokeStyle = isPreview ? "#e5a00d" : "#f4f4f5";
    } else {
      ctx.fillStyle = isPreview ? "rgba(225,68,86,0.35)" : "rgba(12,12,14,0.92)";
      ctx.strokeStyle = "#e14456";
    }
    ctx.lineWidth = 1.25;
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  };

  for (const r of state.drawnRects) if (r.polarity > 0) renderRect(r);
  for (const r of state.drawnRects) if (r.polarity < 0) renderRect(r);

  if (state.dragging && state.dragStart && state.dragCurrent) {
    const [x0, y0] = state.dragStart;
    const [x1, y1] = state.dragCurrent;
    const w = Math.abs(x1 - x0);
    const h = Math.abs(y1 - y0);
    if (w >= 20 && h >= 20) {
      renderRect({ cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, width: w, height: h, polarity: state.drawTool }, true);
    }
  }
  $("canvasShapeSummary").textContent = `${state.drawnRects.length} shapes drawn · Grid snap: 40 nm`;
}

function initMaskCanvas() {
  const canvas = $("maskCanvas");
  const getLocalPos = (ev) => {
    const rect = canvas.getBoundingClientRect();
    return [((ev.clientX - rect.left) / rect.width) * canvas.width, ((ev.clientY - rect.top) / rect.height) * canvas.height];
  };

  canvas.addEventListener("mousedown", (ev) => {
    const [px, py] = getLocalPos(ev);
    state.dragging = true;
    state.dragStart = pxToNm(px, py);
    state.dragCurrent = state.dragStart;
    drawCanvas();
  });
  canvas.addEventListener("mousemove", (ev) => {
    const [px, py] = getLocalPos(ev);
    const nm = pxToNm(px, py);
    $("canvasCoords").textContent = `X: ${nm[0]} nm · Y: ${nm[1]} nm`;
    if (state.dragging) {
      state.dragCurrent = nm;
      drawCanvas();
    }
  });
  window.addEventListener("mouseup", () => {
    if (!state.dragging) return;
    state.dragging = false;
    if (state.dragStart && state.dragCurrent) {
      const [x0, y0] = state.dragStart;
      const [x1, y1] = state.dragCurrent;
      const w = Math.abs(x1 - x0);
      const h = Math.abs(y1 - y0);
      if (w >= 40 && h >= 40) {
        state.drawnRects.push({
          name: `draw${state.drawnRects.length}`,
          cx: (x0 + x1) / 2,
          cy: (y0 + y1) / 2,
          width: w,
          height: h,
          polarity: state.drawTool,
          role: state.drawTool > 0 ? "main" : "mousebite",
        });
      }
    }
    state.dragStart = state.dragCurrent = null;
    drawCanvas();
  });
}

async function createLayoutFromCanvas() {
  if (!state.drawnRects.length) {
    setBusy(false, "Draw at least one chrome rectangle on the canvas first.", true);
    return;
  }
  const optics = readOpticsOverride();
  setBusy(true, "Building custom drawn layout & detecting OPC corners…");
  try {
    const res = await apiFetch("/api/layouts/from-canvas", {
      method: "POST",
      body: JSON.stringify({
        name: $("drawLayoutName").value.trim() || "Custom Drawn Layout",
        rects: state.drawnRects,
        window_nm: parseFloat($("drawWindowNm").value || "3200"),
        wavelength_nm: optics.wavelength_nm,
        na: optics.na,
        dose_nominal: optics.dose_nominal,
        defocus_delta_nm: optics.defocus_delta_nm,
        dose_delta_pct: optics.dose_delta_pct,
        epe_spec_nm: optics.epe_spec_nm,
        immersion_index: optics.immersion_index,
        source_type: optics.source_type,
      }),
    });
    state.layouts = res.layouts;
    state.selectedLayoutId = res.layout.id;
    state.layoutTab = "custom";
    syncOpticsInputsFromLayout(res.layout);
    renderLayoutList();
    populateCompactLayoutSelect();
    switchView("studio");
    await runManualSim({});
  } catch (err) {
    setBusy(false, `Canvas layout error: ${err.message}`, true);
  }
}

/* ---------------- PROJECTS (SAVE / LOAD / DELETE) ---------------- */

async function loadProjectsList() {
  try {
    const data = await apiFetch("/api/projects");
    const items = data.projects || [];
    $("projCount").textContent = `${items.length} saved`;
    const host = $("projectList");
    if (!items.length) {
      host.innerHTML = `<div class="empty-state">No saved workspace snapshots yet.</div>`;
      return;
    }
    host.innerHTML = items
      .map(
        (p) => `
        <div class="ledger-row kept">
          <div class="ledger-top">
            <span class="ledger-act">${escHtml(p.name)}</span>
            <div class="btn-row">
              <button class="btn btn-subtle btn-xs" data-open-proj="${escHtml(p.id)}">Open</button>
              <button class="btn btn-subtle btn-xs" data-del-proj="${escHtml(p.id)}">Delete</button>
            </div>
          </div>
          <div class="ledger-sub">${escHtml(p.layout_name)} · ${escHtml(p.saved_at)} ${p.notes ? "· " + escHtml(p.notes) : ""}</div>
          <div class="ledger-nums">Mode: ${escHtml(p.engine_mode)} · Score: ${escHtml(p.best_score ?? "—")} · EPE: ${escHtml(p.epe_mean_nm ?? "—")} nm</div>
        </div>`
      )
      .join("");

    host.querySelectorAll("[data-open-proj]").forEach((btn) => {
      btn.onclick = () => openProject(btn.dataset.openProj);
    });
    host.querySelectorAll("[data-del-proj]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          await apiFetch(`/api/projects/${encodeURIComponent(btn.dataset.delProj)}`, { method: "DELETE" });
          await loadProjectsList();
        } catch (err) {
          setBusy(false, `Delete project failed: ${err.message}`, true);
        }
      };
    });
  } catch (_) {}
}

async function saveCurrentProject() {
  const lay = getSelectedLayoutObj();
  const name = $("projNameInput").value.trim() || `${lay?.name || "Run"} Snapshot`;
  const notes = $("projNotesInput").value.trim();
  const bestMetrics = state.lastOptResult?.best_metrics || state.lastSimResult?.metrics || {};
  const recipe = state.lastOptResult?.best_recipe || readRecipeFromInputs();
  const history = state.lastOptResult?.history || [];

  try {
    await apiFetch("/api/projects/save", {
      method: "POST",
      body: JSON.stringify({
        name,
        notes,
        layout_id: state.selectedLayoutId,
        engine_mode: state.engineMode,
        optics: readOpticsOverride(),
        recipe,
        best_metrics: bestMetrics,
        history,
      }),
    });
    $("projNameInput").value = "";
    $("projNotesInput").value = "";
    await loadProjectsList();
    setBusy(false, `Saved workspace snapshot '${name}'.`);
  } catch (err) {
    setBusy(false, `Save project failed: ${err.message}`, true);
  }
}

async function openProject(projectId) {
  setBusy(true, `Opening saved project…`);
  try {
    const res = await apiFetch(`/api/projects/${encodeURIComponent(projectId)}`);
    const doc = res.project;
    state.layouts = res.layouts;
    if (doc.layout?.id) {
      state.selectedLayoutId = doc.layout.id;
      const foundLay = state.layouts.find((l) => l.id === doc.layout.id);
      if (foundLay?.is_custom) state.layoutTab = "custom";
    }
    syncOpticsInputsFromLayout(doc.layout);
    if (doc.optics) {
      const o = doc.optics;
      if (o.wavelength_nm) $("optWavelength").value = o.wavelength_nm;
      if (o.na) $("optNA").value = o.na;
      if (o.immersion_index && $("optImmersion")) $("optImmersion").value = o.immersion_index;
      if (o.source_type && $("optSourceType")) $("optSourceType").value = o.source_type;
      if (o.sigma_outer && $("optSigmaOut")) $("optSigmaOut").value = o.sigma_outer;
      if (o.sigma_inner != null && $("optSigmaIn")) $("optSigmaIn").value = o.sigma_inner;
      if (o.pole_angle_deg && $("optPoleAngle")) $("optPoleAngle").value = o.pole_angle_deg;
      if (o.source_rotation_deg != null && $("optSourceRot")) $("optSourceRot").value = o.source_rotation_deg;
      if (o.polarization && $("optPolarization")) $("optPolarization").value = o.polarization;
      if (o.dose_nominal) $("optDose").value = o.dose_nominal;
      if (o.defocus_delta_nm != null) $("optDefocus").value = o.defocus_delta_nm;
      if (o.dose_delta_pct != null && $("optDoseDelta")) $("optDoseDelta").value = o.dose_delta_pct;
      if (o.window_nm) $("optWindow").value = o.window_nm;
      if (o.epe_spec_nm) $("optEpeSpec").value = o.epe_spec_nm;
      if (o.template_slo && $("optTemplateSlo")) $("optTemplateSlo").value = o.template_slo;
    }
    refreshExposureLabels();
    drawPupilCanvas();
    renderLayoutList();
    populateCompactLayoutSelect();
    if (doc.recipe && "edge_bias_nm" in doc.recipe) renderRecipeControls(doc.recipe);
    if (doc.history?.length) {
      renderTrace(doc.history);
      drawSvgChart("convChart", doc.history.map((h, i) => ({ label: `S${i}`, score: h.metrics.composite_score, epe: h.metrics.epe_mean_nm, pvb: h.metrics.pvband_pct })));
    }
    switchView("studio");
    await runManualSim(doc.recipe && "edge_bias_nm" in doc.recipe ? doc.recipe : {});
    setBusy(false, `Loaded project '${doc.name}'.`);
  } catch (err) {
    setBusy(false, `Failed to open project: ${err.message}`, true);
  }
}

/* ---------------- WIRE EVENTS & STARTUP ---------------- */

function bindEvents() {
  document.querySelectorAll(".rail-btn").forEach((b) => (b.onclick = () => switchView(b.dataset.view)));
  document.querySelectorAll(".subnav-btn").forEach((b) => (b.onclick = () => switchView(b.dataset.subview)));
  if ($("btnCloseCutline")) {
    $("btnCloseCutline").onclick = () => {
      $("cutlinePanel")?.classList.add("hidden");
      document.querySelectorAll(".ruler-svg").forEach((s) => (s.innerHTML = ""));
      if ($("rulerReadout")) $("rulerReadout").textContent = "Drag across any gate for CD Cutline (nm)";
    };
  }
  if ($("btnCheckRemoteBatches")) $("btnCheckRemoteBatches").onclick = () => checkRemoteServerBatches({ silent: false, allowAutoPull: false });
  if ($("btnPullAllCompleted")) $("btnPullAllCompleted").onclick = pullAllCompletedServerBatches;
  if ($("chkAutoPullCompleted")) $("chkAutoPullCompleted").onchange = saveUserPrefs;
  if ($("btnSyncServerCore")) $("btnSyncServerCore").onclick = () => syncServerCoreNow(false);
  if ($("btnBootstrapServerVenv")) $("btnBootstrapServerVenv").onclick = () => syncServerCoreNow(true);
  if ($("btnBatchSyncNow")) $("btnBatchSyncNow").onclick = () => syncServerCoreNow(false);
  ["serverSyncBadge", "batchSyncBadge"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.onclick = () => {
        if (state.serverSyncInfo && state.serverSyncInfo.connected && !state.serverSyncInfo.synced) {
          syncServerCoreNow(false);
        }
      };
    }
  });
  if ($("notifyChannel")) $("notifyChannel").onchange = syncNotifyChannelVisibility;
  if ($("btnClearNotifySecrets")) $("btnClearNotifySecrets").onclick = clearNotifySecrets;
  $("btnEngineLocal").onclick = () => setEngineMode("local");
  $("btnEngineSlitho").onclick = () => setEngineMode("slitho");
  if ($("btnModeSimple")) $("btnModeSimple").onclick = () => setUiMode("simple");
  if ($("btnModeAdvanced")) $("btnModeAdvanced").onclick = () => setUiMode("advanced");
  if ($("btnTabMyMasks")) $("btnTabMyMasks").onclick = () => { state.layoutTab = "custom"; renderLayoutList(); };
  if ($("btnTabSamples")) $("btnTabSamples").onclick = () => { state.layoutTab = "samples"; renderLayoutList(); };
  if ($("btnFooterAdvanced")) {
    $("btnFooterAdvanced").onclick = () => {
      setUiMode("advanced");
      switchView("compact");
    };
  }
  if ($("btnFooterOvernight")) {
    $("btnFooterOvernight").onclick = () => {
      setUiMode("advanced");
      switchView("batch");
    };
  }
  if ($("btnOpenGuide")) $("btnOpenGuide").onclick = () => $("guideModal")?.classList.remove("hidden");
  if ($("btnCloseGuide")) $("btnCloseGuide").onclick = () => $("guideModal")?.classList.add("hidden");
  if ($("guideModal")) {
    $("guideModal").addEventListener("click", (ev) => {
      if (ev.target === $("guideModal")) $("guideModal").classList.add("hidden");
    });
  }
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && $("guideModal") && !$("guideModal").classList.contains("hidden")) {
      $("guideModal").classList.add("hidden");
    }
  });
  window.addEventListener("beforeunload", () => {
    if (state.consoleSource) {
      try { state.consoleSource.close(); } catch (_) {}
      state.consoleSource = null;
    }
    disconnectInteractivePty();
    if (state.batchPollTimer) {
      clearTimeout(state.batchPollTimer);
      state.batchPollTimer = null;
    }
  });
  if ($("btnJumpManualOpc")) {
    $("btnJumpManualOpc").onclick = () => {
      $("guideModal")?.classList.add("hidden");
      switchView("studio");
      toggleManualOpcDock(true);
    };
  }
  if ($("btnToggleManualOpc")) $("btnToggleManualOpc").onclick = () => toggleManualOpcDock(null);
  if ($("btnCloseManualDock")) $("btnCloseManualDock").onclick = () => toggleManualOpcDock(false);
  if ($("btnClearDimHighlight")) $("btnClearDimHighlight").onclick = () => { state.pinnedDimIdx = null; clearFeatureHighlight(); renderDimensionsTable(state.lastDimRects || [], state.lastDimWindowNm || 3200); };
  if ($("btnToastSwitchLocal")) {
    $("btnToastSwitchLocal").onclick = () => {
      const fn = _pendingOfflineRetry;
      hideOfflineToast();
      setEngineMode("local");
      if (typeof fn === "function") fn();
    };
  }
  if ($("btnToastOpenServer")) {
    $("btnToastOpenServer").onclick = () => {
      hideOfflineToast();
      setUiMode("advanced");
      switchView("ssh");
    };
  }
  if ($("btnToastDismiss")) $("btnToastDismiss").onclick = hideOfflineToast;
  if ($("opticsSummaryTag")) {
    $("opticsSummaryTag").onclick = () => {
      const card = $("exposureCard");
      const det = $("opticsDetails");
      if (!card || !det) return;
      if (state.uiMode === "simple") {
        const showing = card.classList.toggle("simple-pinned");
        det.open = showing;
      } else {
        det.open = !det.open;
      }
      drawPupilCanvas();
    };
  }
  if ($("btnToggleDims")) {
    $("btnToggleDims").onclick = () => {
      const p = $("dimsPanel");
      if (!p) return;
      const open = !p.classList.toggle("hidden");
      $("btnToggleDims").classList.toggle("active", open);
    };
  }
  if ($("btnAutoMatchExposure")) $("btnAutoMatchExposure").onclick = autoMatchExposureForCurrentMask;
  if ($("btnAmberOpcQuick")) {
    $("btnAmberOpcQuick").onclick = () => toggleManualOpcDock(null);
  }
  if ($("expPresetSelect")) {
    $("expPresetSelect").onchange = (e) => applyExposurePreset(e.target.value);
  }
  ["optSourceType", "optSigmaOut", "optSigmaIn", "optPoleAngle", "optSourceRot", "optPolarization", "optWavelength", "optNA", "optImmersion", "optDose", "optDefocus", "optDoseDelta", "optWindow", "optEpeSpec", "optTemplateSlo", "batchItersInput", "batchHoursInput", "batchEngineSelect", "batchEvalCornersMode", "batchAutoExposure", "batchUsePlaybook"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("input", () => { drawPupilCanvas(); refreshExposureLabels(); saveUserPrefs(); });
      el.addEventListener("change", () => { drawPupilCanvas(); refreshExposureLabels(); saveUserPrefs(); });
    }
  });
  if ($("btnRunCalibBench")) $("btnRunCalibBench").onclick = runCalibrationBenchmark;

  // Overnight Batch Queue
  if ($("batchFilesInput")) $("batchFilesInput").onchange = uploadBatchFiles;
  if ($("btnBatchCleanQueue")) $("btnBatchCleanQueue").onclick = cleanBatchQueue;
  if ($("btnBatchSelBuiltins")) $("btnBatchSelBuiltins").onclick = () => setBatchSelection("builtins");
  if ($("btnBatchSelIccad")) $("btnBatchSelIccad").onclick = selectAllIccadForBatch;
  if ($("btnBatchSelAll")) $("btnBatchSelAll").onclick = () => setBatchSelection("all");
  if ($("btnBatchSelNone")) $("btnBatchSelNone").onclick = () => setBatchSelection("none");
  if ($("btnBatchStart")) $("btnBatchStart").onclick = startOvernightBatch;
  if ($("btnBatchPause")) $("btnBatchPause").onclick = () => controlBatch("pause");
  if ($("btnBatchResume")) $("btnBatchResume").onclick = () => controlBatch("resume");
  if ($("btnBatchStop")) $("btnBatchStop").onclick = () => controlBatch("stop");
  if ($("btnRefreshBatches")) {
    $("btnRefreshBatches").onclick = () => {
      loadBatchArchive();
      if (state.serverOnline) checkRemoteServerBatches({ silent: true, allowAutoPull: false });
    };
  }

  initViewportRulers();
  if ($("simpleFileInput")) {
    $("simpleFileInput").onchange = async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      await quickUploadInSimpleMode(f);
      e.target.value = "";
    };
  }
  if ($("simpleIccadSelect")) {
    $("simpleIccadSelect").onchange = async (e) => {
      const fn = e.target.value;
      if (!fn) return;
      await loadIccadFile(fn);
      e.target.value = "";
    };
  }
  if ($("btnToggleNotify")) {
    $("btnToggleNotify").onclick = () => {
      applyNotifyToggleUI(!state.notifyEnabled);
      saveUserPrefs();
      if (state.notifyEnabled) playCompletionChime();
    };
  }
  $("serverStatusBtn").onclick = () => {
    setUiMode("advanced");
    switchView("ssh");
  };
  $("btnJumpImport").onclick = () => switchView("data");
  $("btnQuickSave").onclick = () => switchView("projects");

  document.querySelectorAll("[data-iter-preset]").forEach((btn) => {
    btn.onclick = () => {
      if ($("iterInput")) $("iterInput").value = btn.dataset.iterPreset;
      saveUserPrefs();
    };
  });
  document.querySelectorAll("[data-wave-nm]").forEach((btn) => {
    btn.onclick = () => {
      if ($("optWavelength")) $("optWavelength").value = btn.dataset.waveNm;
      if ($("optNA") && btn.dataset.waveNa) $("optNA").value = btn.dataset.waveNa;
      if ($("optImmersion") && btn.dataset.waveImm) $("optImmersion").value = btn.dataset.waveImm;
      if ($("expPresetSelect")) $("expPresetSelect").value = "";
      refreshExposureLabels();
      drawPupilCanvas();
      saveUserPrefs();
    };
  });
  if ($("iterInput")) $("iterInput").onchange = saveUserPrefs;
  if ($("packInput")) {
    $("packInput").oninput = updateSuggestedWorkIters;
    $("packInput").onchange = () => { updateSuggestedWorkIters(); saveUserPrefs(); };
  }
  if ($("btnSuggestWorkIters")) {
    $("btnSuggestWorkIters").onclick = () => {
      const rec = computeSuggestedWorkIters();
      if ($("iterInput")) $("iterInput").value = String(rec.iters);
      saveUserPrefs();
    };
  }
  if ($("btnSuggestBatchIters")) {
    $("btnSuggestBatchIters").onclick = () => {
      const rec = computeSuggestedBatchIters();
      if ($("batchItersInput")) $("batchItersInput").value = String(rec.iters);
      if ($("batchHoursInput") && parseFloat($("batchHoursInput").value || "8") > 48) {
        $("batchHoursInput").value = String(rec.hours);
      }
      saveUserPrefs();
    };
  }
  document.querySelectorAll(".batch-solver-chk").forEach((c) => {
    c.addEventListener("change", () => { updateSuggestedBatchIters(); saveUserPrefs(); });
  });
  if ($("batchEngineSelect")) {
    $("batchEngineSelect").addEventListener("change", () => { updateSuggestedBatchIters(); updateBatchExposureBadge(); });
  }
  if ($("batchAutoExposure")) {
    $("batchAutoExposure").addEventListener("change", () => { updateBatchExposureBadge(); saveUserPrefs(); });
  }
  if ($("chkPlaybook")) $("chkPlaybook").onchange = saveUserPrefs;
  if ($("chkSlithoSignoff")) $("chkSlithoSignoff").onchange = saveUserPrefs;
  $("solverSelect").onchange = (e) => {
    const v = e.target.value;
    $("packWrap").classList.toggle("hidden", v !== "gwo_opc" && v !== "smo_gwo");
    $("signoffWrap").classList.toggle("hidden", v !== "gradient_ilt" && v !== "openilt_github");
    updateSuggestedWorkIters();
    saveUserPrefs();
  };

  $("btnRunOptimize").onclick = runOptimization;
  if ($("btnStopOptimize")) {
    $("btnStopOptimize").onclick = async () => {
      const btn = $("btnStopOptimize");
      btn.disabled = true;
      if ($("opMessage")) $("opMessage").textContent = "Stopping gracefully — keeping best mask found so far…";
      try { await apiFetch("/api/optimize/stop", { method: "POST" }); } catch (_) {}
    };
  }
  if ($("btnQueueSingleOvernight")) {
    $("btnQueueSingleOvernight").onclick = () => {
      const curId = state.selectedLayoutId;
      const lay = getSelectedLayoutObj();
      setUiMode("advanced");
      switchView("batch");
      renderBatchChecklist();
      document.querySelectorAll(".batch-lay-chk").forEach((c) => { c.checked = (c.value === curId); });
      updateBatchSelectedCount();
      if ($("batchNameInput") && lay) $("batchNameInput").value = `Deep Overnight — ${lay.name}`;
      if ($("batchItersInput") && parseInt($("batchItersInput").value || "10", 10) < 100) {
        $("batchItersInput").value = Math.max(100, parseInt($("iterInput")?.value || "100", 10));
      }
      if ($("batchFormMsg") && lay) $("batchFormMsg").textContent = `Queued ONLY '${lay.name}' for deep overnight iterations. Pick Local or Detached Campus Server and click Start Overnight Batch!`;
    };
  }
  $("btnApplyOptics").onclick = () => runManualSim(null);
  $("btnSimManual").onclick = () => runManualSim(null);
  $("btnZeroRecipe").onclick = (ev) => { ev.preventDefault(); runManualSim({}); };

  $("btnViewOpt").onclick = () => {
    const opt = state.lastOptResult;
    const sim = state.lastSimResult;
    if (!opt && !sim) return;
    state.viewMode = "best";
    $("btnViewOpt").classList.add("active");
    $("btnViewBase").classList.remove("active");
    $("cutlinePanel")?.classList.add("hidden");
    document.querySelectorAll(".ruler-svg").forEach((s) => (s.innerHTML = ""));
    if (opt) {
      updatePanels(opt.best_panels);
      renderKpis(opt.best_metrics, opt.baseline_metrics, opt);
      renderHotspots(opt.best_metrics);
      renderDimensionsTable(opt.mask_rects || [], opt.layout.window_nm);
      $("opMessage").textContent = `Viewing Optimized result (Score ${opt.best_metrics.composite_score.toFixed(2)} · EPE ${opt.best_metrics.epe_mean_nm.toFixed(1)} nm).`;
    } else if (sim) {
      updatePanels(sim.panels);
      renderKpis(sim.metrics, sim._hasDiffBase ? sim.baseline_metrics : null, sim._extra || {});
      renderHotspots(sim.metrics);
      renderDimensionsTable(sim.mask_rects || sim.layout?.rects || [], sim.layout.window_nm);
      $("opMessage").textContent = `Viewing Current OPC mask (Score ${sim.metrics.composite_score.toFixed(2)} · EPE ${sim.metrics.epe_mean_nm.toFixed(1)} nm).`;
    }
  };
  $("btnViewBase").onclick = () => {
    const opt = state.lastOptResult;
    const sim = state.lastSimResult;
    if (!opt && !sim) return;
    state.viewMode = "base";
    $("btnViewBase").classList.add("active");
    $("btnViewOpt").classList.remove("active");
    $("cutlinePanel")?.classList.add("hidden");
    document.querySelectorAll(".ruler-svg").forEach((s) => (s.innerHTML = ""));
    if (opt) {
      updatePanels(opt.baseline_panels);
      renderKpis(opt.baseline_metrics);
      renderHotspots(opt.baseline_metrics);
      renderDimensionsTable(opt.layout?.rects || [], opt.layout.window_nm);
      $("opMessage").textContent = `Viewing Baseline (No OPC) — Score ${opt.baseline_metrics.composite_score.toFixed(2)} · EPE ${opt.baseline_metrics.epe_mean_nm.toFixed(1)} nm. Click Optimized to compare!`;
    } else if (sim) {
      const bm = sim.baseline_metrics || sim.metrics;
      const bp = sim.baseline_panels || sim.panels;
      updatePanels(bp);
      renderKpis(bm);
      renderHotspots(bm);
      renderDimensionsTable(sim.layout?.rects || [], sim.layout.window_nm);
      $("opMessage").textContent = `Viewing Baseline (No OPC) — Score ${bm.composite_score.toFixed(2)} · EPE ${bm.epe_mean_nm.toFixed(1)} nm.`;
    }
  };

  // Custom Data Importers
  $("gdsFileInput").onchange = (e) => {
    const f = e.target.files?.[0];
    $("gdsFileName").textContent = f ? `${f.name} (${(f.size / 1024).toFixed(1)} KB)` : "Choose a .gds file from disk";
  };
  $("imgFileInput").onchange = (e) => {
    const f = e.target.files?.[0];
    $("imgFileName").textContent = f ? `${f.name} (${(f.size / 1024).toFixed(1)} KB)` : "Choose a mask image (.png / .bmp / .jpg)";
  };
  $("btnImportGds").onclick = importGdsFile;
  $("btnImportImg").onclick = importImageFile;

  // Interactive Canvas
  $("toolChrome").onclick = () => {
    state.drawTool = 1;
    $("toolChrome").classList.add("active");
    $("toolCutout").classList.remove("active");
  };
  $("toolCutout").onclick = () => {
    state.drawTool = -1;
    $("toolCutout").classList.add("active");
    $("toolChrome").classList.remove("active");
  };
  $("btnCanvasUndo").onclick = () => { state.drawnRects.pop(); drawCanvas(); };
  $("btnCanvasClear").onclick = () => { state.drawnRects = []; drawCanvas(); };
  $("btnCanvasCreate").onclick = createLayoutFromCanvas;
  if ($("drawWindowNm")) {
    $("drawWindowNm").addEventListener("input", drawCanvas);
    $("drawWindowNm").addEventListener("change", drawCanvas);
  }
  initMaskCanvas();

  // SSH Server
  $("sshAuthMethod").onchange = syncSshAuthVisibility;
  $("btnSshBootstrap").onclick = runSshBootstrap;
  $("btnSshTest").onclick = runSshTestOnly;
  $("btnRefreshTemplates").onclick = refreshTemplates;
  if ($("btnSshClearPwd")) {
    $("btnSshClearPwd").onclick = async () => {
      try {
        await apiFetch("/api/ssh/clear-password", { method: "POST" });
        $("sshPassword").value = "";
        $("sshFeedback").className = "feedback-box mono ok";
        $("sshFeedback").textContent = "Cleared password from RAM.";
      } catch (err) {
        $("sshFeedback").className = "feedback-box mono err";
        $("sshFeedback").textContent = `Clear password error: ${err.message}`;
      }
    };
  }
  if ($("btnKillSlitho")) $("btnKillSlitho").onclick = releaseStrayLicenses;

  // Live Terminal Drawer & GUI Handoff
  if ($("btnToggleTerminal")) $("btnToggleTerminal").onclick = () => toggleTerminal(!state.terminalOpen);
  if ($("btnTermClose")) $("btnTermClose").onclick = () => toggleTerminal(false);
  if ($("btnTermExpand")) {
    $("btnTermExpand").onclick = () => {
      const dr = $("terminalDrawer");
      const isExp = dr.classList.toggle("expanded");
      $("btnTermExpand").textContent = isExp ? "Compact" : "Expand";
    };
  }
  if ($("btnTermClear")) {
    $("btnTermClear").onclick = async () => {
      try {
        await apiFetch("/api/console/clear", { method: "POST" });
        $("terminalBody").innerHTML = "";
      } catch (_) {}
    };
  }
  if ($("btnTermKillLic")) $("btnTermKillLic").onclick = releaseStrayLicenses;
  if ($("btnTermGuiCmd")) $("btnTermGuiCmd").onclick = triggerGuiHandoff;
  if ($("btnGuiHandoff")) $("btnGuiHandoff").onclick = triggerDirectGuiFromStudio;

  // Compact Quick-Run View
  if ($("btnRunCompact")) $("btnRunCompact").onclick = runCompactCompare;
  if ($("btnCompactAutoMatch")) $("btnCompactAutoMatch").onclick = () => autoMatchExposureInBench(true);
  if ($("compactLayoutSelect")) {
    $("compactLayoutSelect").onchange = () => {
      if ($("chkCmpAutoMatch")?.checked) autoMatchExposureInBench(false);
    };
  }
  if ($("btnCompactExportJson")) $("btnCompactExportJson").onclick = () => exportCompactData("json");
  if ($("btnCompactExportCsv")) $("btnCompactExportCsv").onclick = () => exportCompactData("csv");

  // Evolution
  $("btnRunSelfImprove").onclick = runSelfImprovement;
  $("btnResetPlaybook").onclick = async () => {
    try {
      const pb = await apiFetch("/api/playbook/reset", { method: "POST" });
      renderPlaybook(pb);
      drawSvgChart("evoChart", []);
      setBusy(false, "Playbook reset to Generation 0.");
    } catch (err) {
      setBusy(false, `Playbook reset failed: ${err.message}`, true);
    }
  };

  // Projects
  $("btnSaveProjectSubmit").onclick = saveCurrentProject;

  // Experimental Tab (Wire Proof, Physical X11 GUI, Interactive SSH PTY, Gemini Key)
  if ($("btnRunWireProof")) $("btnRunWireProof").onclick = runWireProof;
  if ($("btnLaunchPhysGui")) $("btnLaunchPhysGui").onclick = launchPhysicalGui;
  if ($("btnPtyConnect")) $("btnPtyConnect").onclick = () => connectInteractivePty();
  if ($("btnPtyDisconnect")) $("btnPtyDisconnect").onclick = disconnectInteractivePty;
  if ($("btnPtyExpand")) {
    $("btnPtyExpand").onclick = () => {
      const card = $("ptyCard");
      const isExp = card.classList.toggle("pty-expanded");
      $("btnPtyExpand").textContent = isExp ? "Split View" : "Full Terminal";
      if ($("ptyOutput")) $("ptyOutput").scrollTop = $("ptyOutput").scrollHeight;
    };
  }
  if ($("btnPtyCtrlC")) {
    $("btnPtyCtrlC").onclick = () => {
      if (state.ptySocket && state.ptySocket.readyState === 1) state.ptySocket.send("\x03");
    };
  }
  if ($("btnPtySend")) $("btnPtySend").onclick = sendPtyCommand;
  state.ptyHistory = state.ptyHistory || [];
  state.ptyHistIdx = -1;
  if ($("ptyInput")) {
    $("ptyInput").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); sendPtyCommand(); }
      else if (ev.key === "ArrowUp" && state.ptyHistory.length) {
        ev.preventDefault();
        state.ptyHistIdx = Math.min(state.ptyHistIdx + 1, state.ptyHistory.length - 1);
        $("ptyInput").value = state.ptyHistory[state.ptyHistory.length - 1 - state.ptyHistIdx] || "";
      } else if (ev.key === "ArrowDown") {
        ev.preventDefault();
        state.ptyHistIdx = Math.max(state.ptyHistIdx - 1, -1);
        $("ptyInput").value = state.ptyHistIdx >= 0 ? state.ptyHistory[state.ptyHistory.length - 1 - state.ptyHistIdx] : "";
      }
    });
  }
  document.querySelectorAll("[data-pty-cmd]").forEach((btn) => {
    btn.onclick = () => {
      if (!state.ptySocket || state.ptySocket.readyState !== 1) {
        connectInteractivePty((sock) => {
          if (sock && sock.readyState === 1) sock.send(btn.dataset.ptyCmd + "\n");
        });
      } else {
        state.ptySocket.send(btn.dataset.ptyCmd + "\n");
      }
    };
  });
  if ($("btnSaveGeminiKey")) $("btnSaveGeminiKey").onclick = saveGeminiKey;
  if ($("btnVerCheck")) $("btnVerCheck").onclick = () => checkForUpdates(true);
}

async function checkForUpdates(manual = false) {
  const pill = $("btnUpdateAvailable");
  const label = $("updatePillLabel");
  const verBtn = $("btnVerCheck");
  try {
    const res = await apiFetch(`/api/update-check${manual ? "?force=1" : ""}`);
    if (res && res.update_available && res.latest_version && pill) {
      const safeUrl = String(res.release_url || "").startsWith("https://github.com/ObiedaM/autolitho-studio/releases")
        ? res.release_url
        : "https://github.com/ObiedaM/autolitho-studio/releases/latest";
      pill.href = safeUrl;
      if (label) label.textContent = `Update v${res.latest_version}`;
      pill.title = `New AutoLitho Studio v${res.latest_version} available on GitHub (you have v${res.current_version}) — click to download`;
      pill.classList.remove("hidden");
      if (manual) {
        const msg = $("opMessage");
        if (msg) msg.textContent = `Update available: AutoLitho Studio v${res.latest_version} is live on GitHub Releases — click the amber Update button above to download.`;
      }
    } else {
      if (pill) pill.classList.add("hidden");
      if (manual) {
        const msg = $("opMessage");
        if (res && res.offline) {
          if (msg) msg.textContent = `Offline mode — could not reach GitHub Releases to check for updates (current: v${res.current_version || "6.6.0"}).`;
        } else {
          if (msg) msg.textContent = `You're up to date on AutoLitho Studio v${(res && res.current_version) || "6.6.0"} (latest on GitHub).`;
        }
        if (verBtn) {
          verBtn.title = res && res.offline ? "Offline — could not check GitHub" : `Up to date (v${(res && res.current_version) || "6.6.0"})`;
        }
      }
    }
  } catch (_) {
    // Silent when offline or unavailable
  }
}

async function init() {
  bindEvents();
  try {
    const [layData, health, prefData] = await Promise.all([
      apiFetch("/api/layouts"),
      apiFetch("/api/health"),
      apiFetch("/api/preferences").catch(() => null),
    ]);
    state.layouts = layData.layouts;
    state.paramBounds = layData.param_bounds;
    const restored = await restoreUserPrefs(prefData);
    const first = getSelectedLayoutObj();
    if (first) {
      state.selectedLayoutId = first.id;
      if (!restored || !restored.optics) syncOpticsInputsFromLayout(first);
    }
    renderLayoutList();
    populateCompactLayoutSelect();
    renderRecipeControls({});
    renderPlaybook(health.playbook);
    if ($("agentModeTag")) $("agentModeTag").textContent = health.agent_mode || "Physics Agent";
    refreshExposureLabels();
    updateSuggestedWorkIters();
    updateSuggestedBatchIters();
    drawPupilCanvas();
    drawSvgChart("convChart", []);
    startConsoleStream();

    // Run fast local silicon preview IMMEDIATELY in parallel (~50 ms) without blocking on SSH's 3s probe timeout!
    const previewTask = runManualSim({}, true, true);
    const backgroundTasks = Promise.allSettled([
      loadIccadBenchmarks(),
      loadExposurePresets(),
      loadSshConfig().then(() => probeServer()),
      checkForUpdates(false),
    ]);
    await previewTask;
    await backgroundTasks;
  } catch (err) {
    setBusy(false, `Startup error: ${err.message}`, true);
  }
}

init();


/* ---------------- LIVE COMMAND TERMINAL DRAWER (SSE) ---------------- */

function toggleTerminal(open) {
  state.terminalOpen = Boolean(open);
  $("terminalDrawer").classList.toggle("hidden", !state.terminalOpen);
  document.body.classList.toggle("terminal-open", state.terminalOpen);
  if (state.terminalOpen) {
    const body = $("terminalBody");
    body.scrollTop = body.scrollHeight;
  }
}

function appendTerminalLine(entry) {
  const body = $("terminalBody");
  if (!body || !entry || !entry.msg) return;
  const row = document.createElement("div");
  row.className = "term-line";
  const lvlClass = entry.level === "error" ? "lvl-error" : (entry.level === "ok" ? "lvl-ok" : (entry.level === "warn" ? "lvl-warn" : ""));
  const chClass = safeClassToken(entry.channel);
  row.innerHTML = `<span class="term-ts">[${escHtml(entry.ts)}]</span><span class="term-ch ch-${chClass}">[${escHtml(entry.channel)}]</span><span class="${lvlClass}"></span>`;
  row.lastChild.textContent = entry.msg;
  body.appendChild(row);
  while (body.children.length > 250) body.removeChild(body.firstChild);
  body.scrollTop = body.scrollHeight;
}

function startConsoleStream() {
  if (state.consoleSource) {
    try { state.consoleSource.close(); } catch (_) {}
  }
  const es = new EventSource("/api/console/stream");
  es.onmessage = (ev) => {
    try {
      const entry = JSON.parse(ev.data);
      appendTerminalLine(entry);
    } catch (_) {}
  };
  state.consoleSource = es;
}

async function releaseStrayLicenses() {
  toggleTerminal(true);
  try {
    const res = await apiFetch("/api/server/kill-slitho", { method: "POST" });
    const msg = `License check complete. Active S-Litho processes remaining: ${res.remaining_slitho_processes}.`;
    if ($("sshFeedback")) {
      $("sshFeedback").className = "feedback-box mono ok";
      $("sshFeedback").textContent = msg;
    }
    setBusy(false, msg);
  } catch (err) {
    if ($("sshFeedback")) {
      $("sshFeedback").className = "feedback-box mono err";
      $("sshFeedback").textContent = `License check failed: ${err.message}`;
    }
    setBusy(false, `License check failed: ${err.message}`, true);
  }
}

async function triggerGuiHandoff() {
  toggleTerminal(true);
  const recipe = state.lastOptResult?.best_recipe && "edge_bias_nm" in state.lastOptResult.best_recipe
    ? state.lastOptResult.best_recipe
    : readRecipeFromInputs();
  try {
    const res = await apiFetch("/api/server/gui-handoff", {
      method: "POST",
      body: JSON.stringify({
        layout_id: state.selectedLayoutId,
        recipe,
        optics: readOpticsOverride(),
      }),
    });
    if (navigator.clipboard && res.mobaxterm_command) {
      navigator.clipboard.writeText(res.mobaxterm_command).catch(() => {});
    }
    setBusy(false, `MobaXterm X11 GUI command copied! Paste into MobaXterm: ${res.mobaxterm_command}`);
  } catch (err) {
    setBusy(false, `GUI handoff failed: ${err.message}`, true);
  }
}

/* ---------------- COMPACT DIRECT RUN (S-LITHO + GITHUB OPENILT) ---------------- */

function populateCompactLayoutSelect() {
  const sel = $("compactLayoutSelect");
  if (!sel) return;
  const prev = sel.value || state.selectedLayoutId;
  sel.innerHTML = "";
  for (const lay of state.layouts) {
    const opt = document.createElement("option");
    opt.value = lay.id;
    opt.textContent = `${lay.name}${lay.is_custom ? " [CUSTOM]" : ""}`;
    sel.appendChild(opt);
  }
  if (prev) sel.value = prev;
}

async function autoMatchExposureInBench(explicitClick = true) {
  const layoutId = $("compactLayoutSelect")?.value || state.selectedLayoutId;
  if (!layoutId) return null;
  try {
    const res = await apiFetch("/api/exposure/recommend", {
      method: "POST",
      body: JSON.stringify({ layout_id: layoutId }),
    });
    const rec = res.recommendation;
    applyExposureValues(rec);
    if ($("expReasonText")) $("expReasonText").textContent = `Recommended: ${rec.reason}`;
    if ($("compactStatus") && explicitClick) {
      $("compactStatus").textContent = `Auto-Matched Exposure: ${rec.reason}`;
    }
    return rec;
  } catch (err) {
    if ($("compactStatus") && explicitClick) {
      $("compactStatus").textContent = `Auto-Match error: ${err.message}`;
    }
    return null;
  }
}

async function runCompactCompare() {
  let layoutId = $("compactLayoutSelect").value || state.selectedLayoutId;
  const quickFile = $("compactQuickFile").files?.[0];
  const runSlitho = $("chkCmpSlitho").checked;
  const runOpenilt = $("chkCmpOpenilt").checked;
  const runLocal = $("chkCmpLocal").checked;
  const remoteOpenilt = $("chkCmpRemoteOpenilt").checked;
  const autoMatch = Boolean($("chkCmpAutoMatch")?.checked);

  if (!runSlitho && !runOpenilt && !runLocal) {
    $("compactStatus").textContent = "Select at least one engine to run.";
    return;
  }

  $("btnRunCompact").disabled = true;
  $("btnRunCompact").textContent = "Running…";
  $("compactStatus").textContent = "Executing selected engines… Live trace streams in the Terminal drawer.";
  $("compactResultsGrid").innerHTML = `<div class="card loading-pulse"><div class="empty-state">Running selected lithography engines… (Local ~0.5s · OpenILT ~3s · Campus S-Litho ~8–25s)</div></div>`;

  try {
    // If user dropped a file directly in Compact view, import it automatically first!
    if (quickFile) {
      const fd = new FormData();
      fd.append("file", quickFile);
      fd.append("name", quickFile.name.replace(/\.[^.]+$/, ""));
      const isGds = /\.gds(2|ii)?$/i.test(quickFile.name);
      const endpoint = isGds ? "/api/layouts/import-gds" : "/api/layouts/import-image";
      if (!isGds) fd.append("window_nm", "3200");
      fd.append("wavelength_nm", $("optWavelength")?.value || "193");
      fd.append("na", $("optNA")?.value || "1.35");
      fd.append("dose_nominal", $("optDose")?.value || "45");
      fd.append("immersion_index", $("optImmersion")?.value || "1.44");
      fd.append("source_type", $("optSourceType")?.value || "quasar");
      const imp = await apiFetch(endpoint, { method: "POST", body: fd });
      state.layouts = imp.layouts;
      layoutId = imp.layout.id;
      populateCompactLayoutSelect();
      $("compactLayoutSelect").value = layoutId;
      renderLayoutList();
      $("compactQuickFile").value = "";
    }

    // Auto-match exposure (wavelength, NA, immersion, OAI pupil) to this layout before running!
    if (autoMatch) {
      const rec = await autoMatchExposureInBench(false);
      if (rec) {
        $("compactStatus").textContent = `Matched ${rec.wavelength_nm}nm NA ${Number(rec.na).toFixed(2)} ${rec.source_type} — executing selected engines…`;
      }
    }

    const data = await apiFetch("/api/compact/run", {
      method: "POST",
      body: JSON.stringify({
        layout_id: layoutId,
        run_slitho: runSlitho,
        run_openilt: runOpenilt,
        run_local: runLocal,
        slitho_iterations: 3,
        openilt_iterations: 10,
        openilt_prefer_remote: remoteOpenilt,
        optics: readOpticsOverride(),
      }),
    });
    state.lastCompactData = data;
    renderCompactResults(data);
    $("btnCompactExportCsv").classList.remove("hidden");
    $("btnCompactExportJson").classList.remove("hidden");
    $("compactStatus").textContent = `Comparison complete on '${data.layout.name}' (${data.runs.length} engines).`;
    notifyRunFinished(
      `AutoLitho Compare Complete — ${data.layout.name}`,
      `${data.runs.length} engines finished side-by-side comparison.`
    );
  } catch (err) {
    $("compactStatus").textContent = `Comparison error: ${err.message}`;
  } finally {
    $("btnRunCompact").disabled = false;
    $("btnRunCompact").textContent = "Run & Compare";
  }
}

function renderCompactResults(data) {
  const grid = $("compactResultsGrid");
  grid.innerHTML = data.runs
    .map((r) => {
      if (!r.ok) {
        return `<div class="card"><div class="card-head"><span class="card-title">${escHtml(r.label)}</span><span class="ledger-tag tag-rev">ERROR</span></div><div class="empty-state" style="color:#fda4af">${escHtml(r.error)}</div></div>`;
      }
      const bm = r.baseline_metrics;
      const om = r.best_metrics;
      return `
      <div class="card">
        <div class="card-head">
          <span class="card-title">${escHtml(r.label)}</span>
          <span class="ledger-tag tag-ok">${escHtml(r.total_sec)}s</span>
        </div>
        <div class="cmp-card-imgs">
          <div class="cmp-img-box"><div class="cmp-img-lbl">Optimized Mask</div><img src="${escHtml(r.best_panels.mask_png)}" alt="Mask" /></div>
          <div class="cmp-img-box"><div class="cmp-img-lbl">Printed Wafer Resist</div><img src="${escHtml(r.best_panels.wafer_png)}" alt="Wafer" /></div>
        </div>
        <table class="data-table">
          <tbody>
            <tr><td class="muted-xs">Composite Score</td><td class="mono">${bm.composite_score.toFixed(1)} → <strong>${om.composite_score.toFixed(1)}</strong> (${fmtDeltaPct(r.improvement_pct, 1)})</td></tr>
            <tr><td class="muted-xs">Mean / Max EPE</td><td class="mono">${bm.epe_mean_nm.toFixed(1)} → <strong>${om.epe_mean_nm.toFixed(1)} nm</strong> (max ${om.epe_max_nm.toFixed(0)} nm)</td></tr>
            <tr><td class="muted-xs">L2 Pattern Error</td><td class="mono">${bm.l2_pct.toFixed(2)}% → <strong>${om.l2_pct.toFixed(2)}%</strong></td></tr>
            <tr><td class="muted-xs">PVBand (Focus/Dose)</td><td class="mono">${bm.pvband_pct.toFixed(1)}% → <strong>${om.pvband_pct.toFixed(1)}%</strong></td></tr>
            ${om.min_wafer_clearance_nm != null ? `<tr><td class="muted-xs">Min Wafer Clearance</td><td class="mono"><strong>${Number(om.min_wafer_clearance_nm).toFixed(1)} nm</strong>${Number(om.min_wafer_clearance_nm) < 25 ? " (near-bridge)" : " (OK)"}</td></tr>` : ""}
            <tr><td class="muted-xs">Mask Rects (MRC)</td><td class="mono">${escHtml(om.mrc_shots)} rects</td></tr>
          </tbody>
        </table>
        <div class="btn-row" style="margin-top:10px;">
          ${r.exports?.report_url ? `<a class="btn btn-subtle btn-xs" href="${safeRelUrl(r.exports.report_url)}" target="_blank">Lab Report</a>` : ""}
          ${r.exports?.gds_url ? `<a class="btn btn-primary btn-xs" href="${safeRelUrl(r.exports.gds_url)}" download>Download .GDS</a>` : ""}
          ${r.exports?.script_url ? `<a class="btn btn-subtle btn-xs" href="${safeRelUrl(r.exports.script_url)}" target="_blank">S-Litho Script</a>` : ""}
        </div>
      </div>`;
    })
    .join("");
}

function exportCompactData(fmt) {
  const data = state.lastCompactData;
  if (!data) return;
  let content, mime, filename;
  if (fmt === "csv") {
    const rows = [["engine", "runtime_sec", "base_score", "opt_score", "base_epe_nm", "opt_epe_nm", "base_l2_pct", "opt_l2_pct", "opt_pvband_pct", "mrc_shots"]];
    for (const r of data.runs) {
      if (!r.ok) continue;
      rows.push([
        `"${String(r.label ?? "").replace(/"/g, '""')}"`, r.total_sec, r.baseline_metrics.composite_score, r.best_metrics.composite_score,
        r.baseline_metrics.epe_mean_nm, r.best_metrics.epe_mean_nm, r.baseline_metrics.l2_pct,
        r.best_metrics.l2_pct, r.best_metrics.pvband_pct, r.best_metrics.mrc_shots,
      ]);
    }
    content = rows.map((r) => r.join(",")).join("\n");
    mime = "text/csv";
    filename = `autolitho_compare_${data.layout.id}.csv`;
  } else {
    const clean = {
      layout: data.layout,
      runs: data.runs.map(({ baseline_panels, best_panels, ...rest }) => rest),
    };
    content = JSON.stringify(clean, null, 2);
    mime = "application/json";
    filename = `autolitho_compare_${data.layout.id}.json`;
  }
  const blob = new Blob([content], { type: mime });
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(objUrl), 1000);
}

/* ---------------- ICCAD 2013 BENCHMARKS (1-CLICK LOAD) ---------------- */

async function loadIccadBenchmarks() {
  const row = $("iccadBtnRow");
  if (!row) return;
  try {
    const data = await apiFetch("/api/benchmarks/iccad2013");
    const items = data.benchmarks || [];
    if (!items.length) {
      row.innerHTML = `<span class="muted-xs mono">No bundled ICCAD 2013 .glp clips found.</span>`;
      return;
    }
    row.innerHTML = items
      .map(
        (b) =>
          `<button class="btn btn-subtle btn-sm mono" data-iccad="${escHtml(b.file)}" title="Load ${escHtml(b.file)} (${(b.size_bytes / 1024).toFixed(1)} KB)">${escHtml(b.name)}</button>`
      )
      .join("");
    row.querySelectorAll("[data-iccad]").forEach((btn) => {
      btn.onclick = () => loadIccadFile(btn.dataset.iccad);
    });
    const simpleSel = $("simpleIccadSelect");
    if (simpleSel) {
      simpleSel.innerHTML =
        `<option value="">Load ICCAD 2013 Contest Clip…</option>` +
        items.map((b) => `<option value="${escHtml(b.file)}">ICCAD 2013 · ${escHtml(b.name)}</option>`).join("");
    }
  } catch (err) {
    row.innerHTML = `<span class="muted-xs mono">Could not list ICCAD2013: ${escHtml(err.message)}</span>`;
  }
}

async function loadIccadFile(filename) {
  const statusEl = $("iccadStatus");
  if (statusEl) statusEl.textContent = `Parsing ${filename} polygons & detecting OPC anchors…`;
  setBusy(true, `Loading published ICCAD 2013 benchmark ${filename}…`);
  try {
    const res = await apiFetch("/api/benchmarks/iccad2013/load", {
      method: "POST",
      body: JSON.stringify({ file: filename, window_nm: 3200 }),
    });
    state.layouts = res.layouts;
    state.selectedLayoutId = res.layout.id;
    state.layoutTab = "custom";
    syncOpticsInputsFromLayout(res.layout);
    renderLayoutList();
    populateCompactLayoutSelect();
    if (statusEl) {
      statusEl.textContent = `Loaded ${res.layout.name} (${res.meta.source_polygons} polygons → ${res.meta.rect_count} rects, ${res.meta.detected_outer_corners} outer corners).`;
    }
    switchView("studio");
    await runManualSim({});
  } catch (err) {
    if (statusEl) statusEl.textContent = `Failed to load ${filename}: ${err.message}`;
    setBusy(false, `ICCAD2013 load error: ${err.message}`, true);
  }
}

/* ---------------- EXPERIMENTAL LAB: GLASS-BOX WIRE PROOF, X11 GUI, SSH PTY & GEMINI KEY ---------------- */

function renderWireProofBoxes(proof) {
  if (!proof) return;
  if ($("wireOutPre")) {
    $("wireOutPre").textContent = JSON.stringify(
      {
        remote_command: proof.remote_command,
        outbound_payload: proof.outbound_payload_preview,
      },
      null,
      2
    );
  }
  if ($("wireServerPre")) {
    $("wireServerPre").textContent = JSON.stringify(proof.server_proof || {}, null, 2);
  }
  if ($("wireInPre")) {
    $("wireInPre").textContent = JSON.stringify(proof.raw_return_preview || {}, null, 2);
  }
}

async function runWireProof() {
  const btn = $("btnRunWireProof");
  const statusEl = $("wireStatus");
  const recipe =
    state.lastOptResult?.best_recipe && "edge_bias_nm" in state.lastOptResult.best_recipe
      ? state.lastOptResult.best_recipe
      : readRecipeFromInputs();

  btn.disabled = true;
  statusEl.className = "feedback-box mono";
  statusEl.textContent = "Dispatching live single-candidate roundtrip to Synopsys S-Litho on campus server (~3-6s)…";

  try {
    const res = await apiFetch("/api/experimental/wire-proof", {
      method: "POST",
      body: JSON.stringify({
        layout_id: state.selectedLayoutId,
        recipe,
        optics: readOpticsOverride(),
      }),
    });
    renderWireProofBoxes(res.wire_proof);
    const sp = res.wire_proof?.server_proof || {};
    const lics = (sp.checked_out_licenses || []).join(", ") || "S-Litho";
    statusEl.className = "feedback-box mono ok";
    statusEl.textContent =
      `VERIFIED LIVE ON ${sp.host || "server"} · Linux PID ${sp.linux_pid ?? "?"} · ${sp.slitho_version || "S-Litho"} · ` +
      `Licenses: [${lics}] · Saved .slo: ${sp.saved_slo || "yes"} · Roundtrip ${sp.total_sec ?? "?"}s · ` +
      `Score ${res.metrics.composite_score.toFixed(2)} | EPE ${res.metrics.epe_mean_nm.toFixed(1)} nm.`;
  } catch (err) {
    statusEl.className = "feedback-box mono err";
    statusEl.textContent = `Wire proof failed (are you connected to campus Wi-Fi / Server tab?): ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function launchPhysicalGui() {
  const btn = $("btnLaunchPhysGui");
  const statusEl = $("wireStatus");
  const recipe =
    state.lastOptResult?.best_recipe && "edge_bias_nm" in state.lastOptResult.best_recipe
      ? state.lastOptResult.best_recipe
      : readRecipeFromInputs();

  btn.disabled = true;
  statusEl.className = "feedback-box mono";
  statusEl.textContent = "Saving active mask into .slo on campus server & launching physical Synopsys S-Litho Qt GUI over X11 (~8-10s)…";
  toggleTerminal(true);
  try {
    const res = await apiFetch("/api/experimental/launch-gui", {
      method: "POST",
      body: JSON.stringify({
        layout_id: state.selectedLayoutId,
        recipe,
        optics: readOpticsOverride(),
      }),
    });
    if (res.wire_proof && Object.keys(res.wire_proof).length) {
      renderWireProofBoxes(res.wire_proof);
    }
    if (navigator.clipboard && res.mobaxterm_command) {
      navigator.clipboard.writeText(res.mobaxterm_command).catch(() => {});
    }
    statusEl.className = res.launched_direct ? "feedback-box mono ok" : "feedback-box mono";
    statusEl.textContent = `${res.note}  |  Command (copied): ${res.mobaxterm_command}`;
  } catch (err) {
    statusEl.className = "feedback-box mono err";
    statusEl.textContent = `Physical GUI launch error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function stripAnsi(text) {
  return String(text || "")
    .replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, "")
    .replace(/\x1b\][^\x07\x1b]*(\x07|\x1b\\)/g, "")
    .replace(/\x1b[@-Z\\-_]/g, "")
    .replace(/\r/g, "");
}

function appendPtyText(raw) {
  const out = $("ptyOutput");
  if (!out) return;
  const clean = stripAnsi(raw);
  out.textContent += clean;
  if (out.textContent.length > 24000) {
    out.textContent = out.textContent.slice(-18000);
  }
  out.scrollTop = out.scrollHeight;
}

function connectInteractivePty(onOpenCb = null) {
  disconnectInteractivePty();
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${window.location.host}/ws/ssh-terminal`;
  const dot = $("ptyStatusDot");
  const lbl = $("ptyStatusLabel");
  if ($("ptyOutput")) $("ptyOutput").textContent = "Opening live Paramiko SSH PTY session…\n";
  if (dot) dot.className = "status-dot dot-warn";
  if (lbl) lbl.textContent = "Connecting…";

  const ws = new WebSocket(url);
  state.ptySocket = ws;
  ws.onopen = () => {
    if (state.ptySocket !== ws) return;
    if (dot) dot.className = "status-dot dot-ok";
    if (lbl) lbl.textContent = "Connected (Live PTY)";
    if (typeof onOpenCb === "function") {
      setTimeout(() => {
        if (state.ptySocket === ws && ws.readyState === 1) onOpenCb(ws);
      }, 450);
    }
  };
  ws.onmessage = (ev) => {
    if (state.ptySocket !== ws) return;
    appendPtyText(ev.data);
  };
  ws.onerror = () => {
    if (state.ptySocket !== ws) return;
    if (dot) dot.className = "status-dot dot-err";
    if (lbl) lbl.textContent = "Connection Error";
  };
  ws.onclose = () => {
    if (state.ptySocket !== ws) return;
    if (dot) dot.className = "status-dot dot-muted";
    if (lbl) lbl.textContent = "Disconnected";
  };
}

function disconnectInteractivePty() {
  if (state.ptySocket) {
    const old = state.ptySocket;
    state.ptySocket = null;
    try { old.close(); } catch (_) {}
  }
}

function sendPtyCommand() {
  const inp = $("ptyInput");
  if (!inp) return;
  const cmd = inp.value;
  inp.value = "";
  if (cmd.trim()) {
    state.ptyHistory = state.ptyHistory || [];
    state.ptyHistory.push(cmd);
    if (state.ptyHistory.length > 80) state.ptyHistory.shift();
  }
  state.ptyHistIdx = -1;
  if (!state.ptySocket || state.ptySocket.readyState !== 1) {
    connectInteractivePty((sock) => {
      if (cmd && sock && sock.readyState === 1) sock.send(cmd + "\n");
    });
    return;
  }
  state.ptySocket.send(cmd + "\n");
}

async function saveGeminiKey() {
  const inp = $("geminiKeyInput");
  const fb = $("geminiKeyFeedback");
  const key = (inp?.value || "").trim();
  try {
    const res = await apiFetch("/api/agent/llm-config", {
      method: "POST",
      body: JSON.stringify({ api_key: key }),
    });
    if ($("agentModeTag")) $("agentModeTag").textContent = res.agent_mode;
    if (fb) {
      fb.className = res.gemini_api_configured ? "feedback-box mono ok" : "feedback-box mono";
      fb.textContent = res.gemini_api_configured
        ? `Active: ${res.agent_mode} (stored in RAM only — clears on exit).`
        : `Reverted to ${res.agent_mode} (zero API cost).`;
    }
    if (inp) inp.value = "";
  } catch (err) {
    if (fb) {
      fb.className = "feedback-box mono err";
      fb.textContent = `Could not update agent mode: ${err.message}`;
    }
  }
}

async function quickUploadInSimpleMode(file) {
  setBusy(true, `Importing ${file.name}…`);
  try {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", file.name.replace(/\.[^.]+$/, ""));
    const isGds = /\.gds(2|ii)?$/i.test(file.name);
    const endpoint = isGds ? "/api/layouts/import-gds" : "/api/layouts/import-image";
    if (!isGds) fd.append("window_nm", "3200");
    fd.append("wavelength_nm", $("optWavelength")?.value || "193");
    fd.append("na", $("optNA")?.value || "1.35");
    fd.append("dose_nominal", $("optDose")?.value || "45");
    fd.append("immersion_index", $("optImmersion")?.value || "1.44");
    fd.append("source_type", $("optSourceType")?.value || "quasar");
    const res = await apiFetch(endpoint, { method: "POST", body: fd });
    state.layouts = res.layouts;
    state.selectedLayoutId = res.layout.id;
    state.layoutTab = "custom";
    syncOpticsInputsFromLayout(res.layout);
    renderLayoutList();
    populateCompactLayoutSelect();
    await runManualSim({});
    setBusy(false, `Loaded '${res.layout.name}'! Click Automate Photomask to optimize it.`);
  } catch (err) {
    setBusy(false, `Upload failed: ${err.message}`, true);
  }
}

async function triggerDirectGuiFromStudio() {
  const recipe =
    state.lastOptResult?.best_recipe && "edge_bias_nm" in state.lastOptResult.best_recipe
      ? state.lastOptResult.best_recipe
      : readRecipeFromInputs();
  setBusy(true, "Saving fixed mask into .slo & launching physical Synopsys S-Litho GUI over X11 (~8-10s)…");
  try {
    const res = await apiFetch("/api/experimental/launch-gui", {
      method: "POST",
      body: JSON.stringify({
        layout_id: state.selectedLayoutId,
        recipe,
        optics: readOpticsOverride(),
      }),
    });
    if (res.wire_proof && Object.keys(res.wire_proof).length) {
      renderWireProofBoxes(res.wire_proof);
    }
    if (navigator.clipboard && res.mobaxterm_command) {
      navigator.clipboard.writeText(res.mobaxterm_command).catch(() => {});
    }
    setBusy(false, res.note);
  } catch (err) {
    setBusy(false, `Physical GUI launch error: ${err.message}`, true);
  }
}

/* ---------------- EXACT PART LENGTHS, LIVE VIEWPORT NM RULER & SCALE BAR ---------------- */

function updateScaleBars(windowNm = 3200) {
  const barNm = Math.round(Number(windowNm || 3200) / 4);
  const txt = `${barNm} nm`;
  if ($("scaleBar0")) $("scaleBar0").textContent = txt;
  if ($("scaleBar1")) $("scaleBar1").textContent = txt;
}

function clearFeatureHighlight() {
  ["hlSvg0", "hlSvg1"].forEach((id) => {
    const svg = $(id);
    if (svg) svg.innerHTML = "";
  });
  $("btnClearDimHighlight")?.classList.add("hidden");
}

function highlightFeatureRect(r, windowNm = 3200) {
  if (!r) { clearFeatureHighlight(); return; }
  const half = windowNm / 2.0;
  const w = Number(r.width || 0);
  const h = Number(r.height || 0);
  const cx = Number(r.cx || 0);
  const cy = Number(r.cy || 0);
  const x0 = ((cx - w / 2 + half) / windowNm) * 100;
  const y0 = ((half - (cy + h / 2)) / windowNm) * 100;
  const pw = Math.max(1.2, (w / windowNm) * 100);
  const ph = Math.max(1.2, (h / windowNm) * 100);
  const isCut = Number(r.polarity ?? 1) < 0 || r.role === "mousebite";
  const isOpc = (r.role || "main") !== "main";
  const stroke = isCut ? "#fb7185" : (isOpc ? "#fbbf24" : "#38bdf8");
  const fill = isCut ? "rgba(251,113,133,0.22)" : (isOpc ? "rgba(251,191,36,0.24)" : "rgba(56,189,248,0.22)");
  const labelY = y0 > 12 ? y0 - 2.2 : Math.min(97, y0 + ph + 6.5);
  const markup = `
    <rect x="${x0.toFixed(2)}" y="${y0.toFixed(2)}" width="${pw.toFixed(2)}" height="${ph.toFixed(2)}"
          fill="${fill}" stroke="${stroke}" stroke-width="1.35" stroke-dasharray="2.5,1.2" />
    <text x="${Math.max(2, Math.min(98, x0 + pw / 2)).toFixed(1)}" y="${labelY.toFixed(1)}"
          text-anchor="middle" fill="${stroke}" font-size="4.6" font-weight="700" font-family="Consolas,monospace"
          stroke="#09090b" stroke-width="0.9" paint-order="stroke">${w.toFixed(0)}×${h.toFixed(0)}nm</text>
  `;
  ["hlSvg0", "hlSvg1"].forEach((id) => {
    const svg = $(id);
    if (svg) svg.innerHTML = markup;
  });
  $("btnClearDimHighlight")?.classList.remove("hidden");
}

function renderDimensionsTable(rects = [], windowNm = 3200) {
  const body = $("dimsTableBody");
  const sum = $("dimsSummary");
  state.lastDimRects = rects;
  state.lastDimWindowNm = windowNm;
  if (!body) return;
  if (!rects || !rects.length) {
    body.innerHTML = `<tr><td colspan="5" class="muted-xs">No rectangle features available.</td></tr>`;
    if (sum) sum.textContent = `Window: ${windowNm} × ${windowNm} nm`;
    clearFeatureHighlight();
    return;
  }
  const mainCount = rects.filter((r) => (r.role || "main") === "main").length;
  const opcCount = rects.length - mainCount;
  if (sum) {
    sum.textContent = `Window: ${Math.round(windowNm)} × ${Math.round(windowNm)} nm · ${mainCount} target + ${opcCount} OPC`;
  }
  const shown = rects.slice(0, 120);
  body.innerHTML = shown
    .map((r, idx) => {
      const w = Number(r.width || 0);
      const h = Number(r.height || 0);
      const cx = Number(r.cx || 0);
      const cy = Number(r.cy || 0);
      const areaUm2 = (w * h) / 1e6;
      const role = r.role || (r.polarity < 0 ? "mousebite" : "main");
      const roleColor = role === "main" ? "#93c5fd" : (role === "mousebite" ? "#fda4af" : "#fcd34d");
      const pinnedCls = state.pinnedDimIdx === idx ? " pinned" : "";
      return `<tr class="dim-row-interactive${pinnedCls}" data-dim-idx="${idx}" title="Hover to preview · Click to pin highlight on Panels 01 &amp; 02">
        <td class="mono">${escHtml(r.name || `f${idx}`)}</td>
        <td class="mono" style="color:${roleColor};">${escHtml(role)}${r.polarity < 0 ? " (−)" : ""}</td>
        <td class="mono"><strong>${w.toFixed(0)} × ${h.toFixed(0)}</strong> nm</td>
        <td class="mono">(${cx >= 0 ? "+" : ""}${cx.toFixed(0)}, ${cy >= 0 ? "+" : ""}${cy.toFixed(0)})</td>
        <td class="mono">${areaUm2.toFixed(3)} µm²</td>
      </tr>`;
    })
    .join("");
  body.querySelectorAll("[data-dim-idx]").forEach((tr) => {
    const idx = parseInt(tr.dataset.dimIdx, 10);
    tr.onmouseenter = () => highlightFeatureRect(shown[idx], windowNm);
    tr.onmouseleave = () => {
      if (state.pinnedDimIdx != null && shown[state.pinnedDimIdx]) {
        highlightFeatureRect(shown[state.pinnedDimIdx], windowNm);
      } else {
        clearFeatureHighlight();
      }
    };
    tr.onclick = () => {
      state.pinnedDimIdx = state.pinnedDimIdx === idx ? null : idx;
      body.querySelectorAll("[data-dim-idx]").forEach((row) => row.classList.toggle("pinned", parseInt(row.dataset.dimIdx, 10) === state.pinnedDimIdx));
      if (state.pinnedDimIdx != null) highlightFeatureRect(shown[state.pinnedDimIdx], windowNm);
      else clearFeatureHighlight();
    };
  });
}

function initViewportRulers() {
  const frames = document.querySelectorAll(".vp-frame[data-vp]");
  let dragFrame = null;
  let p0 = null;

  function pxToNm(frame, clientX, clientY) {
    const r = frame.getBoundingClientRect();
    const win = Number(state.lastDimWindowNm || parseFloat($("optWindow")?.value || "1600"));
    const u = Math.max(0, Math.min(1, (clientX - r.left) / Math.max(r.width, 1)));
    const v = Math.max(0, Math.min(1, (clientY - r.top) / Math.max(r.height, 1)));
    return {
      u: u * 100,
      v: v * 100,
      xNm: (u - 0.5) * win,
      yNm: (0.5 - v) * win,
    };
  }

  function clearRulers() {
    document.querySelectorAll(".ruler-svg").forEach((s) => (s.innerHTML = ""));
  }

  frames.forEach((frame) => {
    frame.addEventListener("mousemove", (ev) => {
      const pt = pxToNm(frame, ev.clientX, ev.clientY);
      if (dragFrame === frame && p0) {
        const dx = Math.abs(pt.xNm - p0.xNm);
        const dy = Math.abs(pt.yNm - p0.yNm);
        const dist = Math.hypot(dx, dy);
        if ($("rulerReadout")) {
          $("rulerReadout").textContent = `Ruler: L = ${dist.toFixed(1)} nm  (Δx ${dx.toFixed(0)} × Δy ${dy.toFixed(0)} nm)`;
        }
        const svg = frame.querySelector(".ruler-svg");
        if (svg) {
          svg.innerHTML =
            `<line x1="${p0.u}" y1="${p0.v}" x2="${pt.u}" y2="${pt.v}" stroke="#e5a00d" stroke-width="0.9" stroke-dasharray="2 1" />` +
            `<circle cx="${p0.u}" cy="${p0.v}" r="1.4" fill="#e5a00d" />` +
            `<circle cx="${pt.u}" cy="${pt.v}" r="1.4" fill="#22b26c" />`;
        }
      } else if (!dragFrame && $("rulerReadout")) {
        $("rulerReadout").textContent = `Cursor: (${pt.xNm >= 0 ? "+" : ""}${pt.xNm.toFixed(0)}, ${pt.yNm >= 0 ? "+" : ""}${pt.yNm.toFixed(0)}) nm · Drag to measure`;
      }
    });

    frame.addEventListener("mousedown", (ev) => {
      clearRulers();
      dragFrame = frame;
      p0 = pxToNm(frame, ev.clientX, ev.clientY);
    });
  });

  window.addEventListener("mouseup", async (ev) => {
    if (!dragFrame || !p0) {
      dragFrame = null;
      return;
    }
    const endPt = pxToNm(dragFrame, ev.clientX, ev.clientY);
    const startPt = p0;
    dragFrame = null;
    const dist = Math.hypot(endPt.xNm - startPt.xNm, endPt.yNm - startPt.yNm);
    if (dist >= 15) {
      await fetchCutlineMetrology(startPt.xNm, startPt.yNm, endPt.xNm, endPt.yNm);
    }
  });
}

async function fetchCutlineMetrology(x0, y0, x1, y1) {
  try {
    const res = await apiFetch("/api/metrology/cutline", {
      method: "POST",
      body: JSON.stringify({
        x0_nm: x0,
        y0_nm: y0,
        x1_nm: x1,
        y1_nm: y1,
        view_mode: state.viewMode === "base" ? "baseline" : "best",
      }),
    });
    const panel = $("cutlinePanel");
    if (panel) panel.classList.remove("hidden");
    const errSign = res.cd_error_nm >= 0 ? "+" : "";
    if ($("rulerReadout")) {
      $("rulerReadout").textContent = `CD Cutline: Target ${res.target_cd_nm} nm → Wafer ${res.wafer_cd_nm} nm (ΔCD ${errSign}${res.cd_error_nm} nm · NILS ${res.nils_est})`;
    }
    if ($("cutlineStats")) {
      $("cutlineStats").textContent =
        `Target CD: ${res.target_cd_nm} nm · Mask CD: ${res.mask_cd_nm} nm · Wafer CD: ${res.wafer_cd_nm} nm · ` +
        `ΔCD: ${errSign}${res.cd_error_nm} nm · Focus/Dose Swing: ±${(res.cd_pv_swing_nm / 2).toFixed(1)} nm · NILS: ${res.nils_est}`;
    }
    drawCutlineSvg(res);
  } catch (_) {}
}

function drawCutlineSvg(res) {
  const svg = $("cutlineSvg");
  if (!svg || !res.aerial_profile?.length) return;
  const W = 840, H = 105, padL = 22, padR = 14, padT = 12, padB = 18;
  const pw = W - padL - padR, ph = H - padT - padB;
  const prof = res.aerial_profile;
  const maxI = Math.max(1.05, ...prof);
  const xOf = (i) => padL + (i / Math.max(prof.length - 1, 1)) * pw;
  const yOf = (v) => padT + ph * (1 - Math.max(0, Math.min(v / maxI, 1)));

  // Shade Target (blue band) and Printed Wafer Resist (green band) along bottom
  let bands = "";
  const segW = pw / Math.max(prof.length - 1, 1);
  for (let i = 0; i < prof.length; i++) {
    if (res.target_profile[i]) {
      bands += `<rect x="${xOf(i).toFixed(1)}" y="${H - padB - 10}" width="${(segW + 0.6).toFixed(1)}" height="5" fill="rgba(96,165,250,0.45)" />`;
    }
    if (res.wafer_profile[i]) {
      bands += `<rect x="${xOf(i).toFixed(1)}" y="${H - padB - 5}" width="${(segW + 0.6).toFixed(1)}" height="5" fill="rgba(34,178,108,0.65)" />`;
    }
  }
  const thY = yOf(res.threshold || 0.3);
  const pts = prof.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
  svg.innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="rgba(255,255,255,0.12)" />
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="rgba(255,255,255,0.12)" />
    <line x1="${padL}" y1="${thY.toFixed(1)}" x2="${W - padR}" y2="${thY.toFixed(1)}" stroke="#e5a00d" stroke-width="1" stroke-dasharray="4 3" />
    <text x="${W - padR - 4}" y="${(thY - 3).toFixed(1)}" text-anchor="end" fill="#e5a00d" font-size="9" font-family="JetBrains Mono,monospace">Resist Thresh (${Number(res.threshold || 0.3).toFixed(2)})</text>
    ${bands}
    <polyline fill="none" stroke="#f4f4f5" stroke-width="1.8" points="${pts}" />
    <text x="${padL}" y="${H - 4}" fill="#71717a" font-size="9" font-family="JetBrains Mono,monospace">0 nm</text>
    <text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="#71717a" font-size="9" font-family="JetBrains Mono,monospace">${res.cutline_length_nm} nm (Blue=Target · Green=Wafer · White=Aerial Intensity)</text>
  `;
}

/* ---------------- EXPOSURE & ILLUMINATION TOOL (LIVE PUPIL PREVIEW + PRESETS) ---------------- */

function refreshExposureLabels() {
  const st = $("optSourceType")?.value || "conventional";
  const shortMap = {
    conventional: "Conv",
    annular: "Annular",
    dipole_x: "Dipole-X",
    dipole_y: "Dipole-Y",
    quadrupole: "Quad",
    quasar: "Quasar",
  };
  const lam = $("optWavelength")?.value || "193";
  const na = Number($("optNA")?.value || "1.35").toFixed(2);
  const imm = Number($("optImmersion")?.value || "1.44");
  const immTxt = imm > 1.01 ? ` · Imm ${imm.toFixed(2)}` : "";
  if ($("opticsSummaryTag")) {
    $("opticsSummaryTag").textContent = `${lam}nm · NA ${na} · ${shortMap[st] || st} ▾`;
  }
  if ($("compactExpPill")) {
    $("compactExpPill").textContent = `${lam}nm · NA ${na} · ${shortMap[st] || st}${immTxt}`;
  }
  if ($("gdsOpticsNote")) {
    $("gdsOpticsNote").value = `${lam} nm · NA ${na}`;
  }
  const winNm = parseFloat($("optWindow")?.value || "1600");
  if (Number.isFinite(winNm) && winNm > 0) updateScaleBars(winNm);
  updateBatchExposureBadge();
}

function computeSuggestedWorkIters() {
  const solver = $("solverSelect")?.value || "agentic_opc";
  const isSlitho = state.engineMode === "slitho";
  const pack = Math.max(4, parseInt($("packInput")?.value || "6", 10));
  if (solver === "agentic_opc" || solver === "adaptive_opc") {
    return { iters: isSlitho ? 12 : 15, note: "Diagnostic OPC converges in 6–14 rounds & auto early-stops" };
  }
  if (solver === "gwo_opc") {
    const n = isSlitho ? Math.max(12, Math.round(120 / pack)) : Math.max(25, Math.round((25 * 9) / pack));
    return { iters: n, note: `Mirjalili GWO sweet spot (N ≈ 25·D/P, D=9, pack=${pack}) + early-stop` };
  }
  if (solver === "smo_gwo") {
    const n = isSlitho ? Math.max(12, Math.round(120 / pack)) : Math.max(35, Math.round((25 * 13) / pack));
    return { iters: n, note: `13D Joint SMO sweet spot (N ≈ 25·D/P, D=13, pack=${pack}) + early-stop` };
  }
  if (solver === "gradient_ilt") {
    return { iters: 35, note: "Runs 175 Adam steps (5× multiplier) — sweet spot before binary lock-in" };
  }
  if (solver === "openilt_github") {
    return { iters: 30, note: "Runs 60 PyTorch OpenILT iterations (2× multiplier)" };
  }
  return { iters: 15, note: "Recommended default with automatic early stopping" };
}

function updateSuggestedWorkIters() {
  const btn = $("btnSuggestWorkIters");
  if (!btn) return;
  const rec = computeSuggestedWorkIters();
  btn.textContent = `★ Suggested: ${rec.iters}`;
  btn.title = `${rec.note}. Click to apply.`;
}

function computeSuggestedBatchIters() {
  const mode = $("batchEngineSelect")?.value || "local";
  const solvers = Array.from(document.querySelectorAll(".batch-solver-chk:checked")).map((c) => c.value);
  const hasIlt = solvers.includes("gradient_ilt") || solvers.includes("openilt_github");
  if (mode === "remote_detached") {
    return {
      iters: 250,
      hours: 12,
      hint: "Detached S-Litho: 250 cap (early-stops ~30–60 waves ≈ 2–4m/mask)",
    };
  }
  if (mode === "slitho") {
    return {
      iters: 20,
      hours: 6,
      hint: "Interactive SSH S-Litho: 20 iters/mask (auto early-stops on plateau)",
    };
  }
  if (hasIlt) {
    return {
      iters: 60,
      hours: 4,
      hint: "Local + ILT: 60 (=300 Adam / 120 OpenILT steps; OPC/SMO early-stop)",
    };
  }
  return {
    iters: 80,
    hours: 2,
    hint: "Local OPC/GWO/SMO: 80 cap (fast seconds/mask with early-stop)",
  };
}

function updateSuggestedBatchIters() {
  const rec = computeSuggestedBatchIters();
  if ($("btnSuggestBatchIters")) {
    $("btnSuggestBatchIters").textContent = `★ Use ${rec.iters}`;
    $("btnSuggestBatchIters").title = `${rec.hint}. Click to apply.`;
  }
  if ($("batchSuggestHint")) {
    $("batchSuggestHint").textContent = rec.hint;
  }
}

function updateBatchExposureBadge() {
  const b = $("batchExpBadge");
  if (!b) return;
  if ($("batchAutoExposure")?.checked) {
    b.textContent = "Auto-Match per mask (193i / 248 / 405 Rayleigh)";
    b.style.color = "#22b26c";
    return;
  }
  const o = readOpticsOverride();
  b.textContent = `Fixed: ${o.wavelength_nm}nm · NA ${o.na.toFixed(2)} · ${o.source_type} (σ ${o.sigma_inner}/${o.sigma_outer})`;
  b.style.color = "";
}

async function loadExposurePresets() {
  const sel = $("expPresetSelect");
  if (!sel) return;
  try {
    const data = await apiFetch("/api/exposure/presets");
    state.exposurePresets = data.presets || [];
    sel.innerHTML =
      `<option value="">Custom Exposure Setup</option>` +
      state.exposurePresets.map((p) => `<option value="${escHtml(p.id)}">${escHtml(p.name)}</option>`).join("");
  } catch (_) {}
}

function applyExposurePreset(presetId) {
  const p = state.exposurePresets.find((x) => x.id === presetId);
  if (!p) return;
  applyExposureValues(p, false);
  if ($("expReasonText")) $("expReasonText").textContent = `Applied preset: ${p.name}`;
  runManualSim(null);
}

function applyExposureValues(p, resetPresetSelect = true) {
  if (resetPresetSelect && $("expPresetSelect")) $("expPresetSelect").value = "";
  $("optWavelength").value = p.wavelength_nm;
  $("optNA").value = p.na;
  if ($("optImmersion")) $("optImmersion").value = p.immersion_index;
  if ($("optSourceType")) $("optSourceType").value = p.source_type;
  if ($("optSigmaOut")) $("optSigmaOut").value = p.sigma_outer;
  if ($("optSigmaIn")) $("optSigmaIn").value = p.sigma_inner;
  if ($("optPoleAngle")) $("optPoleAngle").value = p.pole_angle_deg;
  if ($("optSourceRot")) $("optSourceRot").value = p.source_rotation_deg ?? 0;
  if ($("optPolarization")) $("optPolarization").value = p.polarization;
  $("optDose").value = p.dose_nominal;
  $("optDefocus").value = p.defocus_delta_nm;
  if ($("optDoseDelta")) $("optDoseDelta").value = p.dose_delta_pct;
  refreshExposureLabels();
  drawPupilCanvas();
}

async function autoMatchExposureForCurrentMask() {
  try {
    const res = await apiFetch("/api/exposure/recommend", {
      method: "POST",
      body: JSON.stringify({ layout_id: state.selectedLayoutId }),
    });
    const rec = res.recommendation;
    applyExposureValues(rec);
    if ($("expReasonText")) $("expReasonText").textContent = `Recommended: ${rec.reason}`;
    await runManualSim(null);
    setBusy(false, `Auto-Matched Exposure: ${rec.reason}`);
  } catch (err) {
    setBusy(false, `Auto-Match Exposure error: ${err.message}`, true);
  }
}

function drawPupilCanvas() {
  const cvs = $("pupilCanvas");
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const W = cvs.width, H = cvs.height;
  const cx = W / 2, cy = H / 2, R = W * 0.44;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#060608";
  ctx.fillRect(0, 0, W, H);

  // Outer pupil boundary (sigma = 1.0) + crosshairs
  ctx.strokeStyle = "rgba(255,255,255,0.14)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();

  const stype = ($("optSourceType")?.value || "conventional").toLowerCase();
  const so = Math.max(0.08, Math.min(parseFloat($("optSigmaOut")?.value || "0.65"), 0.99));
  const si = Math.max(0.0, Math.min(parseFloat($("optSigmaIn")?.value || "0.35"), so - 0.04));
  const halfAng = (Math.max(10, Math.min(parseFloat($("optPoleAngle")?.value || "45"), 90)) * Math.PI) / 360;
  const rot = (parseFloat($("optSourceRot")?.value || "0") * Math.PI) / 180;

  ctx.fillStyle = "#e5a00d";
  if (stype === "conventional") {
    ctx.beginPath(); ctx.arc(cx, cy, R * so, 0, Math.PI * 2); ctx.fill();
  } else if (stype === "annular") {
    ctx.beginPath();
    ctx.arc(cx, cy, R * so, 0, Math.PI * 2);
    ctx.arc(cx, cy, R * si, 0, Math.PI * 2, true);
    ctx.fill("evenodd");
  } else {
    let centers = [0, Math.PI];
    if (stype === "dipole_y") centers = [Math.PI / 2, -Math.PI / 2];
    else if (stype === "quadrupole") centers = [0, Math.PI / 2, Math.PI, -Math.PI / 2];
    else if (stype === "quasar") centers = [Math.PI / 4, (3 * Math.PI) / 4, (-3 * Math.PI) / 4, -Math.PI / 4];

    for (const c of centers) {
      const a0 = c + rot - halfAng;
      const a1 = c + rot + halfAng;
      ctx.beginPath();
      ctx.arc(cx, cy, R * so, a0, a1);
      ctx.arc(cx, cy, R * si, a1, a0, true);
      ctx.closePath();
      ctx.fill();
    }
  }
}

/* ---------------- LOCAL OPTICAL VS SYNOPSYS S-LITHO CALIBRATION BENCHMARK ---------------- */

async function runCalibrationBenchmark() {
  const btn = $("btnRunCalibBench");
  const wrap = $("calibResultsWrap");
  const sumRow = $("calibSummaryRow");
  btn.disabled = true;
  wrap.innerHTML = `<div class="empty-state">Running Local Optical Engine vs. Synopsys S-Litho across benchmark suite…</div>`;
  try {
    const res = await apiFetch("/api/benchmark/local-vs-slitho", {
      method: "POST",
      body: JSON.stringify({
        layout_ids: ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "t_junction"],
        optics: null,
      }),
    });
    if ($("calibNote")) $("calibNote").textContent = res.note;
    sumRow.classList.remove("hidden");
    sumRow.innerHTML = `
      <div class="pol-item"><div class="pol-k">Comparison Mode</div><div class="pol-v" style="font-size:12px;">${res.mode === "LIVE_CAMPUS_COMPARISON" ? "LIVE S-LITHO" : "OFFLINE REF"}</div></div>
      <div class="pol-item"><div class="pol-k">Mean EPE Difference</div><div class="pol-v">${escHtml(res.summary.mean_epe_diff_nm ?? "—")} nm</div></div>
      <div class="pol-item"><div class="pol-k">Mean Wafer IoU</div><div class="pol-v" style="color:#38bdf8;">${res.summary.mean_wafer_iou_pct != null ? escHtml(res.summary.mean_wafer_iou_pct) + "%" : "—"}</div></div>
      <div class="pol-item"><div class="pol-k">Local Speedup vs S-Litho</div><div class="pol-v" style="color:#22b26c;">${escHtml(res.summary.mean_speedup_x ?? "—")}× faster</div></div>
    `;
    const rowsHtml = res.rows
      .map(
        (r) => `<tr>
          <td><strong>${escHtml(r.layout_name)}</strong></td>
          <td class="mono">${escHtml(r.local_score)} vs ${escHtml(r.slitho_score ?? "—")}</td>
          <td class="mono">${escHtml(r.local_epe_nm)} nm vs ${escHtml(r.slitho_epe_nm ?? "—")} nm ${r.epe_diff_nm !== null ? `(Δ ${escHtml(r.epe_diff_nm)} nm)` : ""}</td>
          <td class="mono">${escHtml(r.local_l2_pct)}% vs ${escHtml(r.slitho_l2_pct ?? "—")}%</td>
          <td class="mono">${r.wafer_iou_pct !== null ? `<strong>${escHtml(r.wafer_iou_pct)}%</strong>` : "On-campus live"}</td>
          <td class="mono">${(r.local_sec * 1000).toFixed(0)} ms vs ${escHtml(r.slitho_sec ?? "—")} s (${escHtml(r.speedup_x ?? "—")}×)</td>
        </tr>`
      )
      .join("");
    wrap.innerHTML = `
      <table class="data-table">
        <thead><tr><th>Layout</th><th>Score (Local vs S-Litho)</th><th>Mean EPE</th><th>L2 Error</th><th>Wafer IoU</th><th>Speed</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
      <p class="help-copy" style="margin-top:10px;">
        <strong>Takeaway:</strong> Local Abbe-Hopkins ran <strong>${escHtml(res.summary.mean_speedup_x ?? "50–150")}× faster</strong> (mean EPE delta ${escHtml(res.summary.mean_epe_diff_nm ?? "—")} nm) for rapid offline exploration at home, while Campus Synopsys S-Litho provides full physical resist &amp; 3D verification signoff.
      </p>`;
  } catch (err) {
    wrap.innerHTML = `<div class="empty-state" style="color:#fda4af;">Benchmark error: ${escHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

/* ---------------- OVERNIGHT AUTONOMOUS BATCH QUEUE ---------------- */

function renderBatchChecklist(preselectIds = null) {
  const host = $("batchMaskChecklist");
  if (!host) return;
  const prevChecked = new Set(
    preselectIds ||
      Array.from(host.querySelectorAll("input[type=checkbox]:checked")).map((c) => c.value)
  );
  if (!prevChecked.size && preselectIds === null) {
    ["isolated_bar", "h_bar_pullback", "l_bend_elbow", "t_junction"].forEach((id) => prevChecked.add(id));
  }
  host.innerHTML = state.layouts
    .map((l) => {
      const nRects = Number(l.feature_count ?? (Array.isArray(l.rects) ? l.rects.length : 0));
      const emptyBadge = nRects <= 0 ? ` <span style="color:#fcd34d;">(0 shapes)</span>` : ` <span class="muted-xs">(${nRects})</span>`;
      return `<div class="batch-chk-item">
        <label><input type="checkbox" class="batch-lay-chk" value="${escHtml(l.id)}" ${prevChecked.has(l.id) ? "checked" : ""} />
        <span>${escHtml(l.name)}${emptyBadge}</span></label>
        <span class="mono muted-xs">${l.is_custom ? "CUSTOM" : "BUILT-IN"}</span>
      </div>`;
    })
    .join("");
  host.querySelectorAll(".batch-lay-chk").forEach((c) => (c.onchange = updateBatchSelectedCount));
  updateBatchSelectedCount();
}

function _canonicalLayoutStem(nameOrId) {
  return String(nameOrId || "")
    .toLowerCase()
    .replace(/\([^)]*\)/g, " ")
    .replace(/(_opt|opt|_copy|copy|_pulled|pulled|_[0-9a-f]{6,}|_\d{8,})$/g, "")
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

function cleanBatchQueue() {
  const boxes = Array.from(document.querySelectorAll(".batch-lay-chk:checked"));
  let removedEmpty = 0;
  let removedDups = 0;
  let removedNonClips = 0;
  const seenStems = new Set();

  for (const box of boxes) {
    const lay = state.layouts.find((l) => l.id === box.value);
    const nRects = lay ? Number(lay.feature_count ?? (Array.isArray(lay.rects) ? lay.rects.length : 0)) : 0;
    if (!lay || nRects <= 0) {
      box.checked = false;
      removedEmpty += 1;
      continue;
    }
    const nameLow = String(lay.name || lay.id || "").toLowerCase();
    // Filter out pulled optimized *_opt masks when cleaning a raw-clip overnight queue
    if (/_opt\b/.test(nameLow) || /\bsrv_batch_/.test(nameLow)) {
      box.checked = false;
      removedNonClips += 1;
      continue;
    }
    const stem = _canonicalLayoutStem(lay.name || lay.id);
    if (stem && seenStems.has(stem)) {
      box.checked = false;
      removedDups += 1;
      continue;
    }
    if (stem) seenStems.add(stem);
  }
  updateBatchSelectedCount();
  const kept = document.querySelectorAll(".batch-lay-chk:checked").length;
  const totalRemoved = removedEmpty + removedDups + removedNonClips;
  if ($("batchFormMsg")) {
    $("batchFormMsg").textContent = totalRemoved > 0
      ? `Queue cleaned: removed ${removedDups} duplicate(s), ${removedEmpty} empty (0-shape), and ${removedNonClips} non-clip artifact(s) (${kept} unique clip(s) kept).`
      : `Queue already clean — 0 duplicates and 0 empty layouts (${kept} clip(s) selected).`;
  }
}

function syncNotifyChannelVisibility() {
  const ch = $("notifyChannel")?.value || "none";
  const map = {
    discord_webhook: "notifyFieldsDiscord",
    ntfy: "notifyFieldsNtfy",
    telegram: "notifyFieldsTelegram",
    webhook_json: "notifyFieldsWebhook",
    smtp: "notifyFieldsSmtp",
  };
  Object.values(map).forEach((id) => $(id)?.classList.add("hidden"));
  if (map[ch]) $(map[ch])?.classList.remove("hidden");
}

function clearNotifySecrets() {
  ["notifyDiscordUrl", "notifyNtfyTopic", "notifyNtfyUrl", "notifyNtfyToken", "notifyTgToken", "notifyTgChatId", "notifyWebhookUrl", "notifyWebhookToken", "notifySmtpHost", "notifySmtpUser", "notifySmtpPass", "notifySmtpTo"].forEach((id) => {
    const el = $(id);
    if (el) el.value = "";
  });
  if ($("notifyChannel")) $("notifyChannel").value = "none";
  syncNotifyChannelVisibility();
  if ($("notifyStatusHint")) $("notifyStatusHint").textContent = "Cleared all notification credentials from RAM.";
}

function _validateHttpsUrlClient(raw, label) {
  const s = String(raw || "").trim();
  if (!s) throw new Error(`${label} is required.`);
  let u;
  try {
    u = new URL(s);
  } catch (_) {
    throw new Error(`${label} is not a valid URL.`);
  }
  if (u.protocol !== "https:") {
    throw new Error(`${label} must use https:// (insecure http:// URLs are blocked).`);
  }
  const host = (u.hostname || "").toLowerCase().replace(/^\[|\]$/g, "");
  const isPrivateV4 = /^(?:10\.|127\.|169\.254\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|0\.)/.test(host);
  if (!host || host === "localhost" || host === "::1" || host.endsWith(".local") || isPrivateV4) {
    throw new Error(`${label} cannot target localhost or private LAN addresses.`);
  }
  return s;
}

function buildNotifyPayloadFromUI() {
  const ch = $("notifyChannel")?.value || "none";
  if (!ch || ch === "none") return null;
  if (ch === "discord_webhook") {
    const url = _validateHttpsUrlClient($("notifyDiscordUrl")?.value, "Discord Webhook URL");
    return { channel: "discord_webhook", webhook_url: url };
  }
  if (ch === "ntfy") {
    const rawUrl = ($("notifyNtfyUrl")?.value || "").trim();
    const topic = ($("notifyNtfyTopic")?.value || "").trim();
    const token = ($("notifyNtfyToken")?.value || "").trim();
    const out = { channel: "ntfy" };
    if (rawUrl) out.url = _validateHttpsUrlClient(rawUrl, "ntfy HTTPS URL");
    else if (topic) out.topic = topic;
    else throw new Error("Enter an ntfy topic name or custom https:// URL.");
    if (token) out.token = token;
    return out;
  }
  if (ch === "telegram") {
    const bot_token = ($("notifyTgToken")?.value || "").trim();
    const chat_id = ($("notifyTgChatId")?.value || "").trim();
    if (!bot_token || !chat_id) throw new Error("Telegram requires both Bot Token and Chat ID.");
    return { channel: "telegram", bot_token, chat_id };
  }
  if (ch === "webhook_json") {
    const webhook_url = _validateHttpsUrlClient($("notifyWebhookUrl")?.value, "Webhook HTTPS URL");
    const bearer_token = ($("notifyWebhookToken")?.value || "").trim();
    const out = { channel: "webhook_json", webhook_url };
    if (bearer_token) out.bearer_token = bearer_token;
    return out;
  }
  if (ch === "smtp") {
    const smtp_host = ($("notifySmtpHost")?.value || "").trim();
    const smtp_port = parseInt($("notifySmtpPort")?.value || "587", 10);
    const smtp_user = ($("notifySmtpUser")?.value || "").trim();
    const smtp_password = $("notifySmtpPass")?.value || "";
    const to_email = ($("notifySmtpTo")?.value || "").trim();
    if (!smtp_host || !smtp_user || !smtp_password || !to_email) {
      throw new Error("SMTP requires host, username, app password, and recipient email.");
    }
    return { channel: "smtp", smtp_host, smtp_port, smtp_user, smtp_password, to_email };
  }
  return null;
}

function updateBatchSelectedCount() {
  const n = document.querySelectorAll(".batch-lay-chk:checked").length;
  if ($("batchSelCount")) $("batchSelCount").textContent = String(n);
}

function setBatchSelection(mode) {
  document.querySelectorAll(".batch-lay-chk").forEach((c) => {
    const lay = state.layouts.find((l) => l.id === c.value);
    if (mode === "all") c.checked = true;
    else if (mode === "none") c.checked = false;
    else if (mode === "builtins") c.checked = Boolean(lay && !lay.is_custom);
  });
  updateBatchSelectedCount();
}

async function selectAllIccadForBatch() {
  const msg = $("batchFormMsg");
  const btn = $("btnBatchSelIccad");
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = "Loading all 10 published ICCAD 2013 benchmarks into queue…";
  try {
    const list = (await apiFetch("/api/benchmarks/iccad2013")).benchmarks || [];
    const addedIds = new Set(Array.from(document.querySelectorAll(".batch-lay-chk:checked")).map((c) => c.value));
    for (const b of list) {
      const slug = b.name.toLowerCase().replace(/[^a-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
      const targetId = `iccad_${slug}`;
      const targetName = `ICCAD2013 · ${b.name}`;
      const existing = state.layouts.find((l) => l.id === targetId || l.name === targetName);
      if (existing) {
        addedIds.add(existing.id);
      } else {
        const res = await apiFetch("/api/benchmarks/iccad2013/load", {
          method: "POST",
          body: JSON.stringify({ file: b.file, window_nm: 3200 }),
        });
        state.layouts = res.layouts;
        addedIds.add(res.layout.id);
      }
    }
    renderLayoutList();
    populateCompactLayoutSelect();
    renderBatchChecklist(Array.from(addedIds));
    if (msg) msg.textContent = `Added all ${list.length} ICCAD 2013 clips to the overnight queue!`;
  } catch (err) {
    if (msg) msg.textContent = `Could not load ICCAD suite: ${err.message}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function uploadBatchFiles(ev) {
  const files = ev.target.files;
  if (!files || !files.length) return;
  const msg = $("batchFormMsg");
  if ($("batchUploadLabel")) $("batchUploadLabel").textContent = `Uploading ${files.length} mask files…`;
  try {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    fd.append("window_nm", $("optWindow")?.value || "3200");
    const res = await apiFetch("/api/batch/upload-many", { method: "POST", body: fd });
    state.layouts = res.layouts;
    renderLayoutList();
    populateCompactLayoutSelect();
    const cur = new Set(Array.from(document.querySelectorAll(".batch-lay-chk:checked")).map((c) => c.value));
    for (const imp of res.imported || []) cur.add(imp.id);
    renderBatchChecklist(Array.from(cur));
    if ($("batchUploadLabel")) $("batchUploadLabel").textContent = `Uploaded ${res.imported.length} masks (click to add more)`;
    if (msg) msg.textContent = `Imported ${res.imported.length} custom masks into queue (${res.errors.length} skipped).`;
  } catch (err) {
    if (msg) msg.textContent = `Multi-upload failed: ${err.message}`;
  } finally {
    ev.target.value = "";
  }
}

async function startOvernightBatch() {
  const layoutIds = Array.from(document.querySelectorAll(".batch-lay-chk:checked")).map((c) => c.value);
  const solvers = Array.from(document.querySelectorAll(".batch-solver-chk:checked")).map((c) => c.value);
  const engineSel = $("batchEngineSelect")?.value || "local";
  const evalCorners = ($("batchEvalCornersMode")?.value || "full_3corner") !== "fast_nominal";
  const msg = $("batchFormMsg");
  const startBtn = $("btnBatchStart");
  if (!layoutIds.length) { msg.textContent = "Select at least one mask layout first."; return; }
  if (!solvers.length) { msg.textContent = "Select at least one solver first."; return; }

  let notifyPayload = null;
  if (engineSel === "remote_detached") {
    try {
      notifyPayload = buildNotifyPayloadFromUI();
    } catch (err) {
      msg.textContent = `Notification config error: ${err.message}`;
      return;
    }
  }

  if (startBtn) startBtn.disabled = true;
  try {
    // Detached Remote Linux Server mode (auto-syncs v6.6 bundle, supports full multi-solver matrix & close-laptop overnight run!)
    if (engineSel === "remote_detached") {
      msg.textContent = `Checking server SHA-256 sync, uploading ${layoutIds.length} mask(s) × ${solvers.length} solver(s), and launching detached Linux daemon…`;
      const res = await apiFetch("/api/batch/server/start", {
        method: "POST",
        body: JSON.stringify({
          name: $("batchNameInput")?.value.trim() || "Server Overnight Run",
          layout_ids: layoutIds,
          solvers,
          engine_mode: "slitho",
          iterations: parseInt($("batchItersInput")?.value || "60", 10),
          max_hours: parseFloat($("batchHoursInput")?.value || "8"),
          auto_exposure_per_mask: Boolean($("batchAutoExposure")?.checked),
          evaluate_corners: evalCorners,
          optics: readOpticsOverride(),
          notify: notifyPayload,
        }),
      });
      if (res.sync_hash8) {
        updateSyncStatusUI({
          connected: true,
          synced: true,
          version: "6.6.0",
          local_hash8: res.sync_hash8,
          remote_python_mode: res.remote_python_mode || state.serverSyncInfo?.remote_python_mode || "unknown",
          changed_files: [],
        });
      }
      msg.textContent = res.note;
      await checkRemoteServerBatches({ silent: false, allowAutoPull: false });
      return;
    }

    const res = await apiFetch("/api/batch/start", {
      method: "POST",
      body: JSON.stringify({
        name: $("batchNameInput")?.value.trim() || "Overnight Run",
        layout_ids: layoutIds,
        solvers,
        engine_mode: engineSel,
        iterations: parseInt($("batchItersInput")?.value || "60", 10),
        max_hours: parseFloat($("batchHoursInput")?.value || "8"),
        use_playbook: Boolean($("batchUsePlaybook")?.checked),
        auto_exposure_per_mask: Boolean($("batchAutoExposure")?.checked),
        evaluate_corners: evalCorners,
        optics: readOpticsOverride(),
      }),
    });
    state.activeBatchId = res.batch.batch_id;
    renderBatchState(res.batch);
    startBatchPolling(res.batch.batch_id);
    loadBatchArchive();
    const skipTxt = res.skipped_empty_layouts?.length ? ` (${res.skipped_empty_layouts.length} empty skipped)` : "";
    msg.textContent = `Overnight batch started (${res.batch.items.length} total jobs${skipTxt}). Safe to leave running!`;
  } catch (err) {
    msg.textContent = engineSel === "remote_detached"
      ? `Detached server launch error: ${err.message}`
      : `Could not start batch: ${err.message}`;
  } finally {
    if (startBtn) startBtn.disabled = false;
  }
}

async function pullAllCompletedServerBatches() {
  const btn = $("btnPullAllCompleted");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Pulling…";
  }
  try {
    const res = await apiFetch("/api/batch/remote/pull-all", {
      method: "POST",
      body: JSON.stringify({ include_running: false, force: false }),
    });
    $("unpulledBanner")?.classList.add("hidden");
    await loadBatchArchive();
    if (res.pulled_count > 0) {
      const firstId = res.pulled[0]?.batch_id;
      if (firstId) {
        try {
          const detail = await apiFetch(`/api/batch/${encodeURIComponent(firstId)}`);
          renderBatchState(detail.batch);
        } catch (_) {}
      }
      if ($("batchFormMsg")) {
        $("batchFormMsg").textContent = `Auto-pulled ${res.pulled_count} completed campus server batch(es) into Saved Overnight Runs Archive!`;
      }
      notifyRunFinished(
        "Campus Server Results Pulled",
        `Downloaded ${res.pulled_count} completed overnight batch(es) with Native S-Litho reports & .GDS masks.`
      );
    } else if ($("batchFormMsg")) {
      $("batchFormMsg").textContent = "All completed campus server batches are already pulled locally.";
    }
    await checkRemoteServerBatches({ silent: true, allowAutoPull: false });
  } catch (err) {
    if ($("batchFormMsg")) $("batchFormMsg").textContent = `Auto-pull error: ${err.message}`;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Pull All Completed Now";
    }
  }
}

async function checkRemoteServerBatches(opts = {}) {
  const silent = Boolean(opts && opts.silent);
  const allowAutoPull = Boolean(opts && opts.allowAutoPull);
  const box = $("remoteBatchBox");
  const banner = $("unpulledBanner");
  if (box && !silent) {
    box.classList.remove("hidden");
    box.innerHTML = `<div class="feedback-box mono muted-xs">Checking detached overnight daemons on remote Linux server…</div>`;
  }
  try {
    const res = await apiFetch("/api/batch/remote/list");
    if (!res.ok) {
      banner?.classList.add("hidden");
      if (box && !silent) {
        box.innerHTML = `<div class="feedback-box mono err">Off-campus or unreachable: ${escHtml(res.error || "connect on campus Wi-Fi")}</div>`;
      }
      return res;
    }

    const unpulledCount = Number(res.unpulled_completed_count || 0);
    if (unpulledCount > 0) {
      if (allowAutoPull && $("chkAutoPullCompleted")?.checked && !state.autoPullAttempted) {
        state.autoPullAttempted = true;
        await pullAllCompletedServerBatches();
        return res;
      }
      if (banner) {
        banner.classList.remove("hidden");
        if ($("unpulledBannerText")) {
          $("unpulledBannerText").textContent = `${unpulledCount} completed campus server batch${unpulledCount > 1 ? "es" : ""} ready to pull locally!`;
        }
      }
    } else {
      banner?.classList.add("hidden");
    }

    if (!box) return res;
    const list = res.batches || [];
    if (!list.length) {
      if (!silent) {
        box.innerHTML = `<div class="feedback-box mono muted-xs">No detached server overnight runs found in ~/autolitho/batches/ yet.</div>`;
      }
      return res;
    }
    if (!silent || !box.classList.contains("hidden")) {
      box.classList.remove("hidden");
      box.innerHTML = list
        .map((b) => {
          const done = (b.items || []).filter((i) => i.status === "done").length;
          const skipped = (b.items || []).filter((i) => i.status === "skipped").length;
          const rtBadge = b.runtime_mode === "full_parity"
            ? `<span class="ledger-tag tag-ok">FULL PARITY</span>`
            : (b.runtime_mode === "stdlib_fallback" ? `<span class="ledger-tag tag-skip">STDLIB</span>` : "");
          const pulledTag = b.pulled_locally ? `<span class="ledger-tag tag-ok">PULLED ✓</span>` : "";
          return `<div class="ledger-row ${b.daemon_alive ? "kept" : ""}" style="margin-bottom:6px;">
            <div class="ledger-top">
              <span class="ledger-act">[SERVER PID ${escHtml(b.pid)}] ${escHtml(b.name)}</span>
              <div class="btn-row">
                ${rtBadge}${pulledTag}
                <span class="ledger-tag ${b.daemon_alive ? "tag-ok" : "tag-rev"}">${b.daemon_alive ? "RUNNING ON LINUX" : escHtml(String(b.status || "DONE").toUpperCase())}</span>
                <button class="btn btn-primary btn-xs" data-pull-rem="${escHtml(b.batch_id)}" title="Download state, CSV &amp; all .GDS masks from Linux server directly into AutoLitho Studio">${b.pulled_locally ? "Re-Pull" : "Pull &amp; Open in App"}</button>
                ${b.daemon_alive ? `<button class="btn btn-subtle btn-xs" data-stop-rem="${escHtml(b.batch_id)}">Stop Safely</button>` : ""}
              </div>
            </div>
            <div class="ledger-sub">${escHtml(b.host)} · ${done}/${(b.items || []).length} masks done${skipped ? ` (${skipped} skipped)` : ""} · ${escHtml(b.elapsed_sec)}s · ~/autolitho/batches/${escHtml(b.batch_id)}/</div>
          </div>`;
        })
        .join("");
      box.querySelectorAll("[data-pull-rem]").forEach((btn) => {
        btn.onclick = async () => {
          const bid = btn.dataset.pullRem;
          btn.disabled = true;
          btn.textContent = "Pulling…";
          try {
            const pulled = await apiFetch(`/api/batch/remote/${encodeURIComponent(bid)}/pull`, { method: "POST" });
            renderBatchState(pulled.batch);
            await loadBatchArchive();
            if ($("batchFormMsg")) {
              $("batchFormMsg").textContent = `Pulled server batch '${bid}' (${pulled.pulled_gds.length} .GDS masks, ${pulled.batch.metrics_source || "native"}) into AutoLitho! Click Morning HTML Report, .ZIP, or Load in Work below.`;
            }
            btn.textContent = "Pulled ✓";
            await checkRemoteServerBatches({ silent: true, allowAutoPull: false });
          } catch (err) {
            if ($("batchFormMsg")) $("batchFormMsg").textContent = `Pull failed: ${err.message}`;
            btn.textContent = "Pull & Open in App";
          } finally {
            btn.disabled = false;
          }
        };
      });
      box.querySelectorAll("[data-stop-rem]").forEach((btn) => {
        btn.onclick = async () => {
          try {
            await apiFetch(`/api/batch/remote/${encodeURIComponent(btn.dataset.stopRem)}/stop`, { method: "POST" });
            await checkRemoteServerBatches({ silent: false, allowAutoPull: false });
          } catch (err) {
            if ($("batchFormMsg")) $("batchFormMsg").textContent = `Remote stop failed: ${err.message}`;
          }
        };
      });
    }
    return res;
  } catch (err) {
    if (box && !silent) {
      box.innerHTML = `<div class="feedback-box mono err">Remote check error: ${escHtml(err.message)}</div>`;
    }
    return null;
  }
}

async function controlBatch(action) {
  if (!state.activeBatchId) return;
  try {
    const res = await apiFetch(`/api/batch/${encodeURIComponent(state.activeBatchId)}/${encodeURIComponent(action)}`, { method: "POST" });
    renderBatchState(res.batch);
    if (action === "resume") startBatchPolling(res.batch.batch_id);
    loadBatchArchive();
  } catch (err) {
    if ($("batchFormMsg")) $("batchFormMsg").textContent = `Batch ${action} error: ${err.message}`;
  }
}

function startBatchPolling(batchId) {
  if (state.batchPollTimer) {
    clearTimeout(state.batchPollTimer);
    state.batchPollTimer = null;
  }
  let consecutiveErrors = 0;
  const poll = async () => {
    try {
      const res = await apiFetch(`/api/batch/${encodeURIComponent(batchId)}`);
      consecutiveErrors = 0;
      renderBatchState(res.batch);
      if (!["running", "paused", "stopping"].includes(res.batch.status)) {
        state.batchPollTimer = null;
        loadBatchArchive();
        const doneCnt = (res.batch.items || []).filter((i) => i.status === "done").length;
        notifyRunFinished(
          `Overnight Batch ${String(res.batch.status || "finished").toUpperCase()}`,
          `${res.batch.name}: ${doneCnt}/${(res.batch.items || []).length} masks completed.`
        );
        return;
      }
    } catch (_) {
      consecutiveErrors += 1;
      if (consecutiveErrors >= 8) {
        state.batchPollTimer = null;
        return;
      }
    }
    state.batchPollTimer = setTimeout(poll, 1800);
  };
  state.batchPollTimer = setTimeout(poll, 1800);
}

function renderBatchState(b) {
  if (!b) return;
  state.activeBatchId = b.batch_id;
  const items = b.items || [];
  const done = items.filter((i) => i.status === "done" || i.status === "failed" || i.status === "skipped").length;
  const skippedCnt = items.filter((i) => i.status === "skipped").length;
  const pct = items.length ? Math.round((100 * done) / items.length) : 0;
  if ($("batchProgBar")) $("batchProgBar").style.width = `${pct}%`;
  const msrcTag = String(b.metrics_source || "").startsWith("native_slitho")
    ? " · Native S-Litho"
    : (b.pulled_from_server ? " · Legacy Preview" : "");
  const skipLbl = skippedCnt ? ` (${skippedCnt} skipped)` : "";
  if ($("batchActiveTag")) $("batchActiveTag").textContent = `${b.name} · ${String(b.status || "").toUpperCase()} (${done}/${items.length}${skipLbl})${msrcTag}`;

  const avgPer = done > 0 ? (b.elapsed_sec || 0) / done : 0;
  const remSec = Math.round(avgPer * Math.max(0, items.length - done));
  if ($("batchEtaLabel")) {
    $("batchEtaLabel").textContent =
      b.status === "running" && done > 0
        ? `Elapsed ${Math.round(b.elapsed_sec)}s · ETA ~${remSec}s`
        : `Elapsed ${Math.round(b.elapsed_sec || 0)}s · ${pct}%`;
  }

  const isRunning = b.status === "running";
  const isStopping = b.status === "stopping";
  const isResumable = ["paused", "interrupted", "stopped", "budget_reached"].includes(b.status);
  $("btnBatchStart")?.classList.toggle("hidden", isRunning || isStopping || b.status === "paused");
  $("btnBatchPause")?.classList.toggle("hidden", !isRunning);
  $("btnBatchResume")?.classList.toggle("hidden", !isResumable || done >= items.length);
  $("btnBatchStop")?.classList.toggle("hidden", !(isRunning || b.status === "paused"));

  if ($("batchMorningExports")) {
    $("batchMorningExports").classList.toggle("hidden", done === 0);
    if (done > 0) {
      const encBid = encodeURIComponent(b.batch_id);
      $("linkBatchReport").href = `/api/batch/${encBid}/report`;
      $("linkBatchCsv").href = `/api/batch/${encBid}/csv`;
      $("linkBatchZip").href = `/api/batch/${encBid}/zip`;
    }
  }

  const hasVal = (v) => v !== "" && v !== null && v !== undefined;
  const body = $("batchTableBody");
  if (!body) return;
  body.innerHTML = items
    .map((it, idx) => {
      const stStr = String(it.status || "pending");
      const cls = stStr === "done" ? "tag-ok" : (stStr === "failed" ? "tag-rev" : (stStr === "skipped" ? "tag-skip" : ""));
      if (stStr === "skipped") {
        return `<tr style="opacity:0.75;">
          <td class="mono">${idx + 1}</td>
          <td>${escHtml(it.layout_name)}</td>
          <td class="mono">${escHtml(it.solver)}</td>
          <td><span class="ledger-tag tag-skip" title="${escHtml(it.error || "Skipped")}">SKIPPED</span></td>
          <td colspan="5" class="mono muted-xs">${escHtml(it.error || "Skipped (empty or unsupported)")}</td>
        </tr>`;
      }
      const clrHint = it.min_wafer_clearance_nm != null ? ` title="Min Wafer Clearance: ${escHtml(Number(it.min_wafer_clearance_nm).toFixed(1))} nm"` : "";
      return `<tr>
        <td class="mono">${idx + 1}</td>
        <td>${escHtml(it.layout_name)}</td>
        <td class="mono">${escHtml(it.solver)}</td>
        <td><span class="ledger-tag ${cls}">${escHtml(stStr.toUpperCase())}</span></td>
        <td class="mono"${clrHint}>${hasVal(it.opt_score) ? `${escHtml(it.base_score)}→<strong>${escHtml(it.opt_score)}</strong>` : "—"}</td>
        <td class="mono">${hasVal(it.improvement_pct) ? fmtDeltaPct(it.improvement_pct, 1) : "—"}</td>
        <td class="mono">${hasVal(it.opt_epe_nm) ? `${escHtml(it.opt_epe_nm)} nm` : "—"}</td>
        <td class="mono">${hasVal(it.runtime_sec) ? `${escHtml(it.runtime_sec)}s` : "—"}</td>
        <td class="mono">${
          it.gds_file
            ? `<button class="text-btn" data-load-pulled-batch="${escHtml(b.batch_id)}" data-load-pulled-gds="${escHtml(it.gds_file)}">Load in Work</button>${it.run_id ? ` · <a class="text-btn" href="/api/export/${encodeURIComponent(it.run_id)}/gds" download>.GDS</a>` : ""}`
            : it.gds_url
            ? `<a class="text-btn" href="${safeRelUrl(it.gds_url)}" download>.GDS</a> · <a class="text-btn" href="${safeRelUrl(it.report_url)}" target="_blank">Rpt</a>`
            : (it.error ? `<span title="${escHtml(it.error)}" style="color:#fda4af;">Err</span>` : "—")
        }</td>
      </tr>`;
    })
    .join("");
  body.querySelectorAll("[data-load-pulled-gds]").forEach((btn) => {
    btn.onclick = async () => {
      try {
        const res = await apiFetch(`/api/batch/remote/${encodeURIComponent(btn.dataset.loadPulledBatch)}/load-gds`, {
          method: "POST",
          body: JSON.stringify({ gds_file: btn.dataset.loadPulledGds }),
        });
        state.layouts = res.layouts;
        state.layoutTab = "custom";
        state.selectedLayoutId = res.layout.id;
        syncOpticsInputsFromLayout(res.layout);
        renderLayoutList();
        populateCompactLayoutSelect();
        switchView("studio");
        await runManualSim({});
      } catch (err) {
        if ($("batchFormMsg")) $("batchFormMsg").textContent = `Could not load GDS: ${err.message}`;
      }
    };
  });
}

async function loadBatchArchive() {
  const host = $("batchHistoryList");
  if (!host) return;
  try {
    const data = await apiFetch("/api/batch");
    const items = data.batches || [];
    if (!items.length) {
      host.innerHTML = `<div class="empty-state">No saved overnight runs yet.</div>`;
      return;
    }
    host.innerHTML = items
      .map((b) => {
        const encBid = encodeURIComponent(b.batch_id);
        const msrcTag = String(b.metrics_source || "").startsWith("native_slitho")
          ? `<span class="ledger-tag tag-ok">Native S-Litho</span>`
          : (b.pulled_from_server ? `<span class="ledger-tag tag-rev">Legacy Preview</span>` : "");
        const skipTxt = b.skipped_items ? ` · ${escHtml(b.skipped_items)} skipped` : "";
        return `<div class="ledger-row ${b.status === "completed" ? "kept" : "reverted"}">
          <div class="ledger-top">
            <span class="ledger-act">${escHtml(b.name)}</span>
            <div class="btn-row">
              ${msrcTag}
              <button class="btn btn-subtle btn-xs" data-view-batch="${escHtml(b.batch_id)}">Inspect</button>
              <a class="btn btn-subtle btn-xs" href="/api/batch/${encBid}/report" target="_blank">Morning Report</a>
              <a class="btn btn-subtle btn-xs" href="/api/batch/${encBid}/zip" download>.ZIP</a>
            </div>
          </div>
          <div class="ledger-sub">${escHtml(b.created_at)} · ${escHtml(b.engine_mode)} · ${escHtml(b.completed_items)}/${escHtml(b.total_items)} done${skipTxt} · ${escHtml(String(b.status || "").toUpperCase())}</div>
        </div>`;
      })
      .join("");
    host.querySelectorAll("[data-view-batch]").forEach((btn) => {
      btn.onclick = async () => {
        try {
          const res = await apiFetch(`/api/batch/${encodeURIComponent(btn.dataset.viewBatch)}`);
          renderBatchState(res.batch);
          if (res.batch.status === "running") startBatchPolling(res.batch.batch_id);
        } catch (err) {
          if ($("batchFormMsg")) $("batchFormMsg").textContent = `Could not inspect batch: ${err.message}`;
        }
      };
    });
  } catch (_) {}
}
