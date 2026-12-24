import { Chessground } from "/static/vendor/chessground.min.js";
import { Chess } from "/static/vendor/chess.js";
import { sfx } from "/static/sfx.js";

const $ = (id) => document.getElementById(id);

const SVG_NS = "http://www.w3.org/2000/svg";
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const SESSION_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;
const PIECE_ORDER = { Q: 0, R: 1, B: 2, N: 3, P: 4 };
const PIECE_VALUES = { Q: 9, R: 5, B: 3, N: 3, P: 1 };
const WAKE_RETRY_DELAYS_MS = [800, 1600, 3200, 5000];
const VALID_MOODS = new Set([
  "smug",
  "scheming",
  "mocking",
  "predator",
  "serious",
  "sadistic_bm",
]);
const MOOD_DISPLAY_LABELS = {
  smug: "Smug",
  scheming: "Scheming",
  mocking: "Mocking",
  predator: "Predator",
  serious: "Serious",
  sadistic_bm: "Sadistic BM",
};

const MOOD_PROFILES = {
  smug: {
    subtitle: "Amused & Unbothered",
    eyeL: "M40 57 Q47 52 54 57 Q47 61 40 57 Z",
    eyeR: "M66 57 Q73 52 80 57 Q73 61 66 57 Z",
    pupilL: [48, 57, 2.1],
    pupilR: [73, 57, 2.1],
    browL: "M38 51 Q47 49 55 52",
    browR: "M65 50 Q73 44 82 49",
    mouth: "M47 77 Q61 81 74 73",
    accent: "",
  },
  scheming: {
    subtitle: "Setting a Trap...",
    eyeL: "M40 58 Q47 54.5 54 58 Q47 60 40 58 Z",
    eyeR: "M66 58 Q73 54.5 80 58 Q73 60 66 58 Z",
    pupilL: [47, 57.6, 1.8],
    pupilR: [73, 57.6, 1.8],
    browL: "M38 52 Q47 52 56 55",
    browR: "M64 55 Q73 52 82 52",
    mouth: "M46 77 Q60 83 74 76",
    accent: "M52 79 Q60 81 68 78",
  },
  mocking: {
    subtitle: "Laughing at Your Board",
    eyeL: "M40 56 Q47 51 54 56 Q47 59.5 40 56 Z",
    eyeR: "M66 56 Q73 51 80 56 Q73 59.5 66 56 Z",
    pupilL: [47, 55.5, 2.0],
    pupilR: [73, 55.5, 2.0],
    browL: "M38 48 Q46 42 54 48",
    browR: "M66 48 Q74 42 82 48",
    mouth: "M45 74 Q60 86 76 73",
    accent: "M50 77 Q60 81 71 76",
  },
  predator: {
    subtitle: "Hunting Your King",
    eyeL: "M39 56 L54 59 Q46 62 39 56 Z",
    eyeR: "M81 56 L66 59 Q74 62 81 56 Z",
    pupilL: [47, 58.2, 1.6],
    pupilR: [73, 58.2, 1.6],
    browL: "M38 49 L56 55",
    browR: "M82 49 L64 55",
    mouth: "M46 78 Q60 75 74 78",
    accent: "",
  },
  serious: {
    subtitle: "Gloves Off — 3500+ Mode",
    eyeL: "M40 56 L54 56 L54 59.5 L40 59.5 Z",
    eyeR: "M66 56 L80 56 L80 59.5 L66 59.5 Z",
    pupilL: [47, 57.7, 1.9],
    pupilR: [73, 57.7, 1.9],
    browL: "M39 51 L55 51",
    browR: "M65 51 L81 51",
    mouth: "M48 77 L72 77",
    accent: "",
  },
  sadistic_bm: {
    subtitle: "Farming Promotions on You",
    eyeL: "M39 55 Q47 49 55 58 Q47 63 39 55 Z",
    eyeR: "M81 55 Q73 49 65 58 Q73 63 81 55 Z",
    pupilL: [47, 56.5, 1.4],
    pupilR: [73, 56.5, 1.4],
    browL: "M37 47 Q47 44 56 54",
    browR: "M83 47 Q73 44 64 54",
    mouth: "M43 73 Q60 89 77 73",
    accent: "M47 76 Q60 84 73 76",
  },
};

const state = {
  sessionId: null,
  sessionToken: null,
  humanColor: "white",
  boardOrientation: "white",
  mode: "ragebait",
  chess: new Chess(),
  cg: null,

  // Timing & clocks
  timeControlSec: 300,
  humanClockSec: 300,
  humanClockAtTurnStart: 300,
  botClockSec: 300,
  turnStartMs: performance.now(),
  lastHeartbeatSec: -1,

  // Game & telemetry state (Autopsy telemetry populated ONLY on game_over or Ctrl+Shift+D)
  busy: false,
  resigning: false,
  recoveringSession: false,
  gameOver: false,
  result: "*",
  termination: null,
  pgn: "",
  legalDests: {},
  lastLiveMove: undefined,
  botMood: "smug",
  seriousMode: false,
  openingName: "",
  evalCp: 0,
  evalHistory: [0],
  blunderPlies: null,
  belief: [0.25, 0.25, 0.25, 0.25],
  mapTier: "Uncertain",
  sharkLockTriggered: false,
  sharkLockPly: null,
  trapsSprung: 0,
  bmPromotionsDone: 0,
  clockRegime: "normal",
  clockTell: "any",
  cadenceLog: [],
  tellTimeline: [],
  lastBanterDebug: null,
  lastBanterKey: "",
  roastHistory: [],
  captured: { white: [], black: [], material_diff: 0 },

  // History scrubbing
  moveHistory: [],
  fenHistory: [START_FEN],
  viewPly: null, // null = live position

  // Drawer & modal state
  autopsyOpen: false,
  autopsyEvalVisible: true,
  shareFallbackOpen: false,

  // Cancellation tokens & timers
  requestGen: 0,
  modeGen: 0,
  typewriterGen: 0,
  activeTimers: new Set(),
  sleepCancels: new Set(),
  cancelPromo: null,
  toastTimer: null,
};

function isValidSessionId(sid) {
  return typeof sid === "string" && SESSION_ID_RE.test(sid);
}

function apiHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.sessionToken) {
    headers["X-Session-Token"] = state.sessionToken;
  }
  return headers;
}

function trackTimeout(fn, ms) {
  const id = window.setTimeout(() => {
    state.activeTimers.delete(id);
    fn();
  }, ms);
  state.activeTimers.add(id);
  return id;
}

function cancelPendingWork() {
  state.requestGen += 1;
  state.typewriterGen += 1;

  for (const cancel of Array.from(state.sleepCancels)) {
    cancel();
  }
  state.sleepCancels.clear();

  for (const id of state.activeTimers) {
    window.clearTimeout(id);
  }
  state.activeTimers.clear();

  if (state.cancelPromo) {
    const dismiss = state.cancelPromo;
    state.cancelPromo = null;
    dismiss();
  }

  $("board-frame")?.classList.remove("blunder-pulse");
  setPlotting(false);
}

function sleepCancellable(ms, expectedGen) {
  if (ms <= 0) return Promise.resolve(state.requestGen === expectedGen);
  return new Promise((resolve) => {
    let settled = false;
    let timerId = null;

    const finish = (ok) => {
      if (settled) return;
      settled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
        state.activeTimers.delete(timerId);
        timerId = null;
      }
      state.sleepCancels.delete(cancel);
      resolve(ok);
    };

    const cancel = () => finish(false);
    state.sleepCancels.add(cancel);
    timerId = trackTimeout(() => finish(state.requestGen === expectedGen), ms);
  });
}

function fmtClock(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function toCgDests(legalDestsObj) {
  const dests = new Map();
  if (!legalDestsObj || typeof legalDestsObj !== "object") return dests;
  for (const [orig, targets] of Object.entries(legalDestsObj)) {
    if (Array.isArray(targets)) {
      dests.set(orig, targets);
    }
  }
  return dests;
}

function sanitizePlayerBanter(rawText) {
  if (typeof rawText !== "string") return "";
  return rawText
    .replace(/\b(?:STYLE|TELL|TRIGGER)[_:][A-Za-z0-9_]*/gi, "")
    .replace(/\b(?:shark_lock|serious_mode|clock_tell|centipawns?)\b/gi, "")
    .replace(/[{}]/g, "")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function makeBanterKey(cleanText, debugObj, plyHint = "") {
  const lineId =
    debugObj && typeof debugObj === "object" && debugObj.line_id
      ? String(debugObj.line_id)
      : String(plyHint || "");
  return `${lineId}::${cleanText}`;
}

function showToast(message) {
  const el = $("toast");
  if (!el) return;
  el.textContent = message;
  el.classList.remove("hidden");
  if (state.toastTimer) {
    window.clearTimeout(state.toastTimer);
  }
  state.toastTimer = window.setTimeout(() => {
    el.classList.add("hidden");
    state.toastTimer = null;
  }, 2400);
}

function setMobileMenuOpen(open) {
  const controls = $("topbar-controls");
  const btn = $("mobile-menu-btn");
  const next = Boolean(open);
  if (controls) controls.classList.toggle("mobile-open", next);
  if (btn) btn.setAttribute("aria-expanded", String(next));
}

function setPlotting(active) {
  const card = $("villain-card");
  const pill = $("plotting-indicator");
  if (card) card.classList.toggle("is-plotting", Boolean(active));
  if (pill) pill.classList.toggle("hidden", !active);
}

function resolveFogSafeMood(rawMood) {
  let safeMood = VALID_MOODS.has(rawMood) ? rawMood : "smug";
  if (state.mode === "serious") {
    return "serious";
  }
  // Never leak internal Bayesian shark_lock as live "serious" mood during ragebait play
  if (!state.gameOver && safeMood === "serious") {
    safeMood = "predator";
  }
  return safeMood;
}

function updateVillainMood(mood) {
  const safeMood = resolveFogSafeMood(mood);
  state.botMood = safeMood;
  const profile = MOOD_PROFILES[safeMood] || MOOD_PROFILES.smug;

  const card = $("villain-card");
  if (card) card.dataset.mood = safeMood;

  const sub = $("villain-subtitle");
  if (sub) sub.textContent = profile.subtitle;

  const setAttr = (id, attr, val) => {
    const node = $(id);
    if (node) node.setAttribute(attr, String(val));
  };

  setAttr("eye-left", "d", profile.eyeL);
  setAttr("eye-right", "d", profile.eyeR);
  setAttr("pupil-left", "cx", profile.pupilL[0]);
  setAttr("pupil-left", "cy", profile.pupilL[1]);
  setAttr("pupil-left", "r", profile.pupilL[2]);
  setAttr("pupil-right", "cx", profile.pupilR[0]);
  setAttr("pupil-right", "cy", profile.pupilR[1]);
  setAttr("pupil-right", "r", profile.pupilR[2]);
  setAttr("brow-left", "d", profile.browL);
  setAttr("brow-right", "d", profile.browR);
  setAttr("villain-mouth", "d", profile.mouth);
  setAttr("mouth-accent", "d", profile.accent);
}

function syncSeriousModeUI() {
  state.seriousMode = state.mode === "serious";
  $("serious-pill")?.classList.toggle("hidden", !state.seriousMode);
}

function revealBanterTypewriter(cleanText, playAudio = true) {
  const el = $("banter-text");
  if (!el || !cleanText) return;

  state.typewriterGen += 1;
  const myTypeGen = state.typewriterGen;

  if (playAudio) {
    sfx.playRoast();
  }

  // Snappy cadence: completes within ~420ms so UX feels crisp and tests never stall
  const totalSteps = Math.min(22, Math.max(8, cleanText.length));
  const chunk = Math.max(1, Math.ceil(cleanText.length / totalSteps));
  let cursor = 0;

  const step = () => {
    if (state.typewriterGen !== myTypeGen) return;
    cursor = Math.min(cleanText.length, cursor + chunk);
    el.textContent = cleanText.slice(0, cursor);
    if (cursor < cleanText.length) {
      trackTimeout(step, 18);
    }
  };
  step();
}

function recordAndRevealBanter(
  rawText,
  debugObj,
  { dramatic = false, playAudio = true, plyHint = "" } = {}
) {
  const clean = sanitizePlayerBanter(rawText);
  if (!clean) return false;
  const key = makeBanterKey(clean, debugObj, plyHint);
  if (key === state.lastBanterKey) return false;
  state.lastBanterKey = key;
  state.roastHistory.push({ text: clean, dramatic });
  revealBanterTypewriter(clean, playAudio);
  return true;
}

function triggerBlunderJuice() {
  sfx.playBlunder();
  const frame = $("board-frame");
  if (!frame) return;
  frame.classList.remove("blunder-pulse");
  void frame.offsetWidth;
  frame.classList.add("blunder-pulse");
  trackTimeout(() => {
    frame.classList.remove("blunder-pulse");
  }, 850);
}

function computeCapturedFromChess(chessInstance) {
  const startCounts = { P: 8, N: 2, B: 2, R: 2, Q: 1 };
  const onBoard = {
    w: { P: 0, N: 0, B: 0, R: 0, Q: 0 },
    b: { P: 0, N: 0, B: 0, R: 0, Q: 0 },
  };
  const board = chessInstance.board();
  for (const row of board) {
    for (const sq of row) {
      if (!sq) continue;
      const letter = sq.type.toUpperCase();
      if (letter in startCounts) {
        onBoard[sq.color][letter] += 1;
      }
    }
  }
  const capturedByWhite = [];
  const capturedByBlack = [];
  for (const p of ["Q", "R", "B", "N", "P"]) {
    const missingBlack = Math.max(0, startCounts[p] - onBoard.b[p]);
    const missingWhite = Math.max(0, startCounts[p] - onBoard.w[p]);
    for (let i = 0; i < missingBlack; i++) capturedByWhite.push(p);
    for (let i = 0; i < missingWhite; i++) capturedByBlack.push(p);
  }
  let whiteMat = 0;
  let blackMat = 0;
  for (const p of ["Q", "R", "B", "N", "P"]) {
    whiteMat += onBoard.w[p] * PIECE_VALUES[p];
    blackMat += onBoard.b[p] * PIECE_VALUES[p];
  }
  return {
    white: capturedByWhite,
    black: capturedByBlack,
    material_diff: whiteMat - blackMat,
  };
}

function normalizeCaptured(rawCaptured) {
  if (
    rawCaptured &&
    Array.isArray(rawCaptured.white) &&
    Array.isArray(rawCaptured.black)
  ) {
    const sortPieces = (arr) =>
      arr
        .map((p) => String(p).toUpperCase())
        .filter((p) => p in PIECE_ORDER)
        .sort((a, b) => PIECE_ORDER[a] - PIECE_ORDER[b]);
    return {
      white: sortPieces(rawCaptured.white),
      black: sortPieces(rawCaptured.black),
      material_diff: Number(rawCaptured.material_diff || 0),
    };
  }
  return computeCapturedFromChess(state.chess);
}

function renderCapturedTray(container, pieces, victimColorPrefix) {
  if (!container) return;
  container.replaceChildren();
  for (const p of pieces) {
    const img = document.createElement("img");
    img.className = "cap-piece";
    img.src = `/static/assets/pieces/${victimColorPrefix}${p}.svg`;
    img.alt = p;
    container.appendChild(img);
  }
}

function renderMaterialBadge(el, sideDiff) {
  if (!el) return;
  if (!sideDiff) {
    el.textContent = "";
    el.className = "material-badge hidden";
    return;
  }
  el.textContent = sideDiff > 0 ? `+${sideDiff}` : `${sideDiff}`;
  el.className = `material-badge ${sideDiff > 0 ? "mat-plus" : "mat-minus"}`;
}

function updateClocksOnly() {
  const bottomColor = state.boardOrientation;
  const topColor = bottomColor === "white" ? "black" : "white";
  const turnColor = state.chess.turn() === "w" ? "white" : "black";

  const applyClock = (prefix, color) => {
    const isHuman = color === state.humanColor;
    const sec = isHuman ? state.humanClockSec : state.botClockSec;
    const clockEl = $(`${prefix}-clock`);
    if (!clockEl) return;
    clockEl.textContent = fmtClock(sec);
    const isActiveTurn = !state.gameOver && turnColor === color;
    clockEl.classList.toggle("clock-active", isActiveTurn);
    clockEl.classList.toggle("clock-low", isHuman && !state.gameOver && sec < 30);
  };

  applyClock("top", topColor);
  applyClock("bottom", bottomColor);
}

function renderPlayerStrips() {
  const bottomColor = state.boardOrientation;
  const topColor = bottomColor === "white" ? "black" : "white";
  const isSeriousLabel = state.mode === "serious";

  const applyStrip = (prefix, color) => {
    const isHuman = color === state.humanColor;
    const dot = $(`${prefix}-color-dot`);
    const label = $(`${prefix}-player-label`);
    const capTray = $(`${prefix}-captured`);
    const matEl = $(`${prefix}-material`);

    if (dot) {
      dot.className = `color-dot ${color === "white" ? "dot-white" : "dot-black"}`;
    }
    if (label) {
      label.textContent = isHuman
        ? "You"
        : isSeriousLabel
          ? "RageBaitRL (Serious)"
          : "RageBaitRL";
    }

    const capPieces = color === "white" ? state.captured.white : state.captured.black;
    const victimPrefix = color === "white" ? "b" : "w";
    renderCapturedTray(capTray, capPieces, victimPrefix);

    const diffForSide =
      color === "white" ? state.captured.material_diff : -state.captured.material_diff;
    renderMaterialBadge(matEl, diffForSide);
  };

  applyStrip("top", topColor);
  applyStrip("bottom", bottomColor);
  updateClocksOnly();
}

function updateOpeningBadge(name) {
  const clean = typeof name === "string" ? name.trim() : "";
  state.openingName = clean;
  const badge = $("opening-badge");
  if (!badge) return;
  if (!clean || clean.toLowerCase() === "starting position") {
    badge.textContent = "";
    badge.classList.add("hidden");
  } else {
    badge.textContent = clean;
    badge.classList.remove("hidden");
  }
}

function rebuildFenHistory(moveHistory) {
  const replay = new Chess();
  const fens = [replay.fen()];
  if (Array.isArray(moveHistory)) {
    for (const item of moveHistory) {
      const uci = item?.uci;
      if (typeof uci === "string" && uci.length >= 4) {
        try {
          replay.move({
            from: uci.slice(0, 2),
            to: uci.slice(2, 4),
            promotion: uci.length > 4 ? uci[4] : undefined,
          });
        } catch (_) {}
      }
      fens.push(replay.fen());
    }
  }
  state.fenHistory = fens;
}

function renderBoardState() {
  if (!state.cg) return;
  const latestPly = state.fenHistory.length - 1;
  const inspecting = state.viewPly !== null && state.viewPly < latestPly;

  if (inspecting) {
    const idx = Math.max(0, Math.min(state.viewPly, latestPly));
    const fen = state.fenHistory[idx] || START_FEN;
    const prevMove = idx > 0 ? state.moveHistory[idx - 1] : null;
    const lastMove =
      prevMove?.uci && prevMove.uci.length >= 4
        ? [prevMove.uci.slice(0, 2), prevMove.uci.slice(2, 4)]
        : undefined;

    state.cg.set({
      fen,
      orientation: state.boardOrientation,
      lastMove,
      check: false,
      movable: { color: null, dests: new Map() },
    });
  } else {
    state.viewPly = null;
    const canMove =
      !state.gameOver &&
      !state.busy &&
      state.cancelPromo === null &&
      Boolean(state.sessionId);
    state.cg.set({
      fen: state.chess.fen(),
      orientation: state.boardOrientation,
      turnColor: state.chess.turn() === "w" ? "white" : "black",
      lastMove: state.lastLiveMove,
      check: state.chess.inCheck(),
      movable: {
        free: false,
        color: canMove ? state.humanColor : null,
        dests: canMove ? toCgDests(state.legalDests) : new Map(),
        showDests: true,
      },
    });
  }

  updateScrubUI();
}

function updateScrubUI() {
  const latestPly = state.fenHistory.length - 1;
  const activePly = state.viewPly === null ? latestPly : state.viewPly;
  const inspecting = state.viewPly !== null && state.viewPly < latestPly;

  const banner = $("scrub-banner");
  const status = $("scrub-status");
  if (banner && status) {
    banner.classList.toggle("hidden", !inspecting);
    if (inspecting) {
      status.textContent =
        activePly === 0
          ? "Inspecting starting position"
          : `Inspecting ply ${activePly} of ${latestPly}`;
    }
  }

  const buttons = $("move-list")?.querySelectorAll("button[data-ply]");
  if (buttons) {
    buttons.forEach((btn) => {
      const ply = Number(btn.dataset.ply);
      btn.classList.toggle("active-ply", ply === activePly);
    });
  }

  const firstBtn = $("scrub-first");
  const prevBtn = $("scrub-prev");
  const nextBtn = $("scrub-next");
  const liveBtn = $("scrub-live");
  if (firstBtn) firstBtn.disabled = activePly <= 0;
  if (prevBtn) prevBtn.disabled = activePly <= 0;
  if (nextBtn) nextBtn.disabled = activePly >= latestPly;
  if (liveBtn) liveBtn.disabled = !inspecting;
}

function jumpToPly(targetPly) {
  const latestPly = state.fenHistory.length - 1;
  if (latestPly <= 0) return;
  const clamped = Math.max(0, Math.min(targetPly, latestPly));
  state.viewPly = clamped >= latestPly ? null : clamped;
  renderBoardState();
}

function renderMoveHistory() {
  const list = $("move-list");
  if (!list) return;
  list.replaceChildren();

  if (!Array.isArray(state.moveHistory) || state.moveHistory.length === 0) {
    const empty = document.createElement("div");
    empty.className = "move-empty";
    empty.textContent = "No moves played yet.";
    list.appendChild(empty);
    updateScrubUI();
    return;
  }

  for (let i = 0; i < state.moveHistory.length; i += 2) {
    const num = document.createElement("span");
    num.className = "move-num";
    num.textContent = `${Math.floor(i / 2) + 1}.`;
    list.appendChild(num);

    for (let offset = 0; offset < 2; offset++) {
      const move = state.moveHistory[i + offset];
      if (move) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "move-ply";
        btn.dataset.ply = String(i + offset + 1);
        btn.textContent = move.san || move.uci || "";
        btn.addEventListener("click", () => jumpToPly(i + offset + 1));
        list.appendChild(btn);
      } else {
        const spacer = document.createElement("span");
        list.appendChild(spacer);
      }
    }
  }

  list.scrollTop = list.scrollHeight;
  updateScrubUI();
}

/* ==================== AUTOPSY TELEMETRY, FOG DOM CLEANUP & SVG CHART ==================== */
function clearAutopsyDOM() {
  const svg = $("eval-chart");
  if (svg) svg.replaceChildren();

  const readout = $("eval-readout");
  if (readout) readout.textContent = "—";
  const fill = $("eval-fill");
  if (fill) fill.style.width = "50%";

  for (let i = 0; i < 4; i++) {
    const bar = $(`bar-${i}`);
    const lbl = $(`pct-${i}`);
    if (bar) {
      bar.style.width = "0%";
      bar.classList.remove("has-pct");
    }
    if (lbl) lbl.textContent = "—";
  }

  const mapBadge = $("map-tier-badge");
  if (mapBadge) mapBadge.textContent = "MAP: —";

  const setBlank = (id, text = "—") => {
    const el = $(id);
    if (el) el.textContent = text;
  };
  setBlank("autopsy-outcome", "—");
  setBlank("metric-traps", "—");
  setBlank("metric-bm", "—");
  setBlank("metric-opening", "—");
  setBlank("metric-mood", "—");
  setBlank("autopsy-clock-regime", "—");

  const sharkBadge = $("autopsy-shark-badge");
  if (sharkBadge) {
    sharkBadge.textContent = "";
    sharkBadge.classList.add("hidden");
  }

  $("cadence-log")?.replaceChildren();
  $("tell-timeline")?.replaceChildren();
  $("debug-trigger-panel")?.replaceChildren();
}

function renderEvalBar() {
  const cp = Number(state.evalCp || 0);
  let whitePct = 50;
  let label = "0.0";
  if (Math.abs(cp) >= 9000) {
    const mateIn = Math.max(1, Math.round((11000 - Math.abs(cp)) / 10));
    whitePct = cp > 0 ? 97 : 3;
    label = (cp > 0 ? "+M" : "-M") + mateIn;
  } else {
    const clamped = Math.max(-1000, Math.min(1000, cp));
    whitePct = 50 + (clamped / 1000) * 46;
    label = (cp >= 0 ? "+" : "") + (cp / 100).toFixed(1);
  }
  const fill = $("eval-fill");
  const readout = $("eval-readout");
  if (fill) fill.style.width = `${whitePct.toFixed(1)}%`;
  if (readout) readout.textContent = label;
}

function roundPercentagesTo100(probs) {
  const safe = probs.map((p) => Math.max(0, Number(p) || 0));
  const sum = safe.reduce((acc, v) => acc + v, 0);
  const norm = sum > 0 ? safe.map((v) => (v / sum) * 100) : [25, 25, 25, 25];
  const floors = norm.map((v) => Math.floor(v));
  let remainder = 100 - floors.reduce((a, b) => a + b, 0);
  const order = norm
    .map((v, idx) => ({ idx, frac: v - floors[idx] }))
    .sort((a, b) => b.frac - a.frac);
  for (let i = 0; i < order.length && remainder > 0; i++) {
    floors[order[i].idx] += 1;
    remainder -= 1;
  }
  return floors;
}

function renderBeliefBars() {
  const probs =
    Array.isArray(state.belief) && state.belief.length === 4
      ? state.belief
      : [0.25, 0.25, 0.25, 0.25];
  const pcts = roundPercentagesTo100(probs);
  for (let i = 0; i < 4; i++) {
    const pct = Math.max(0, Math.min(100, pcts[i]));
    const bar = $(`bar-${i}`);
    const lbl = $(`pct-${i}`);
    if (bar) {
      bar.style.width = `${pct}%`;
      bar.classList.toggle("has-pct", pct > 0);
    }
    if (lbl) lbl.textContent = `${pct}%`;
  }
  const mapBadge = $("map-tier-badge");
  if (mapBadge) mapBadge.textContent = `MAP: ${state.mapTier || "Uncertain"}`;
}

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function renderEvalChart() {
  const svg = $("eval-chart");
  if (!svg) return;
  svg.replaceChildren();

  const W = 380;
  const H = 136;
  const padL = 34;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const midY = padT + plotH / 2;

  const defs = createSvgEl("defs");
  const grad = createSvgEl("linearGradient", {
    id: "evalAreaGrad",
    gradientUnits: "userSpaceOnUse",
    x1: "0",
    y1: String(padT),
    x2: "0",
    y2: String(H - padB),
  });
  grad.appendChild(createSvgEl("stop", { offset: "0%", "stop-color": "#f8fafc", "stop-opacity": "0.30" }));
  grad.appendChild(createSvgEl("stop", { offset: "50%", "stop-color": "#f59e0b", "stop-opacity": "0.06" }));
  grad.appendChild(createSvgEl("stop", { offset: "100%", "stop-color": "#ef4444", "stop-opacity": "0.30" }));
  defs.appendChild(grad);
  svg.appendChild(defs);

  const ticks = [
    { cp: 1000, label: "+10", zero: false },
    { cp: 500, label: "+5", zero: false },
    { cp: 0, label: "0", zero: true },
    { cp: -500, label: "-5", zero: false },
    { cp: -1000, label: "-10", zero: false },
  ];
  const yForCp = (cp) => {
    const clamped = Math.max(-1000, Math.min(1000, Number(cp) || 0));
    return midY - (clamped / 1000) * (plotH / 2);
  };

  for (const t of ticks) {
    const y = yForCp(t.cp);
    svg.appendChild(
      createSvgEl("line", {
        x1: padL,
        y1: y.toFixed(1),
        x2: W - padR,
        y2: y.toFixed(1),
        stroke: t.zero ? "#f59e0b" : "#1e293b",
        "stroke-width": t.zero ? "1.2" : "1",
        "stroke-dasharray": t.zero ? "4 3" : "none",
        "stroke-opacity": t.zero ? "0.7" : "0.9",
      })
    );
    const txt = createSvgEl("text", {
      x: padL - 5,
      y: (y + 3.5).toFixed(1),
      "text-anchor": "end",
      fill: "#94a3b8",
      "font-size": "10",
      "font-family": "ui-monospace, monospace",
    });
    txt.textContent = t.label;
    svg.appendChild(txt);
  }

  const rawSeries =
    Array.isArray(state.evalHistory) && state.evalHistory.length > 0
      ? state.evalHistory
      : [state.evalCp || 0];
  const series = rawSeries.length === 1 ? [rawSeries[0], rawSeries[0]] : rawSeries;

  const coords = series.map((cp, idx) => {
    const x = padL + (idx / Math.max(1, series.length - 1)) * plotW;
    const y = yForCp(cp);
    return { x, y, cp: Number(cp) || 0, idx };
  });

  // X-axis ply/move ticks (start, mid, end)
  const totalPlies = Math.max(0, rawSeries.length - 1);
  const fmtMoveTick = (ply) => (ply <= 0 ? "Start" : `M${Math.ceil(ply / 2)}`);
  const xTickSpecs =
    totalPlies >= 2
      ? [
          { x: padL, label: "Start", anchor: "start" },
          { x: padL + plotW / 2, label: fmtMoveTick(Math.round(totalPlies / 2)), anchor: "middle" },
          { x: W - padR, label: fmtMoveTick(totalPlies), anchor: "end" },
        ]
      : [
          { x: padL, label: "Start", anchor: "start" },
          { x: W - padR, label: totalPlies === 1 ? "M1" : "Start", anchor: "end" },
        ];

  for (const xt of xTickSpecs) {
    const lbl = createSvgEl("text", {
      x: xt.x.toFixed(1),
      y: (H - 5).toFixed(1),
      "text-anchor": xt.anchor,
      fill: "#94a3b8",
      "font-size": "10",
      "font-family": "ui-monospace, monospace",
    });
    lbl.textContent = xt.label;
    svg.appendChild(lbl);
  }

  const areaPoints = [
    `M ${coords[0].x.toFixed(1)} ${midY.toFixed(1)}`,
    ...coords.map((p) => `L ${p.x.toFixed(1)} ${p.y.toFixed(1)}`),
    `L ${coords[coords.length - 1].x.toFixed(1)} ${midY.toFixed(1)} Z`,
  ].join(" ");
  svg.appendChild(createSvgEl("path", { d: areaPoints, fill: "url(#evalAreaGrad)" }));

  const linePath = coords
    .map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join(" ");
  svg.appendChild(
    createSvgEl("path", {
      d: linePath,
      fill: "none",
      stroke: "#f8fafc",
      "stroke-width": "2",
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
    })
  );

  // Plot crimson blunder dots ONLY for authoritative server blunder_plies or clamped human-adverse swings
  const hasServerBlunders = Array.isArray(state.blunderPlies);
  const serverBlunderSet = hasServerBlunders ? new Set(state.blunderPlies) : null;

  for (let i = 1; i < coords.length; i++) {
    let isHumanBlunder = false;
    if (hasServerBlunders) {
      isHumanBlunder = serverBlunderSet.has(i);
    } else if (rawSeries.length > 1) {
      const prevC = Math.max(-1000, Math.min(1000, coords[i - 1].cp));
      const currC = Math.max(-1000, Math.min(1000, coords[i].cp));
      const adverseSwing =
        state.humanColor === "white" ? prevC - currC : currC - prevC;
      const mv = state.moveHistory[i - 1];
      const isHumanPly = !mv || mv.side === "human";
      isHumanBlunder = isHumanPly && adverseSwing >= 150;
    }

    if (isHumanBlunder) {
      svg.appendChild(
        createSvgEl("circle", {
          cx: coords[i].x.toFixed(1),
          cy: coords[i].y.toFixed(1),
          r: "3.4",
          fill: "#ef4444",
          stroke: "#fef2f2",
          "stroke-width": "1",
        })
      );
    }
  }
}

function renderAutopsyDetails() {
  renderEvalBar();
  renderBeliefBars();
  renderEvalChart();

  const outcomeEl = $("autopsy-outcome");
  if (outcomeEl) {
    if (state.gameOver) {
      const term = (state.termination || "finished").replace(/_/g, " ");
      outcomeEl.textContent = `${state.result} · ${term}`;
    } else {
      outcomeEl.textContent = "Live Match (Ctrl+Shift+D Inspection)";
    }
  }

  const trapsEl = $("metric-traps");
  const bmEl = $("metric-bm");
  const openEl = $("metric-opening");
  const moodEl = $("metric-mood");
  if (trapsEl) trapsEl.textContent = String(state.trapsSprung || 0);
  if (bmEl) bmEl.textContent = String(state.bmPromotionsDone || 0);
  if (openEl) openEl.textContent = state.openingName || "Unclassified";
  if (moodEl) {
    moodEl.textContent = MOOD_DISPLAY_LABELS[state.botMood] || state.botMood || "Smug";
  }

  const regimeEl = $("autopsy-clock-regime");
  if (regimeEl) {
    regimeEl.textContent = `regime: ${state.clockRegime || "normal"} · tell: ${state.clockTell || "any"}`;
  }

  const sharkBadge = $("autopsy-shark-badge");
  if (sharkBadge) {
    if (state.sharkLockTriggered) {
      sharkBadge.textContent =
        state.sharkLockPly != null
          ? `Shark Lock @ ply ${state.sharkLockPly}`
          : "Shark Lock Triggered";
      sharkBadge.classList.remove("hidden");
    } else {
      sharkBadge.textContent = "";
      sharkBadge.classList.add("hidden");
    }
  }

  const logEl = $("cadence-log");
  if (logEl) {
    logEl.replaceChildren();
    if (!Array.isArray(state.cadenceLog) || state.cadenceLog.length === 0) {
      logEl.textContent = "No bot moves recorded yet.";
    } else {
      for (const entry of state.cadenceLog) {
        const chip = document.createElement("span");
        chip.className = "cadence-chip";
        const delayVal = Number(entry.delay ?? entry.delay_s ?? 0);
        const regimeLabel = entry.regime || entry.clock_regime || "";
        const tag = regimeLabel
          ? String(regimeLabel).toUpperCase()
          : delayVal >= 3.0
            ? "MOCK-THINK"
            : delayVal > 0 && delayVal <= 0.25
              ? "SNAP"
              : "PACED";
        chip.textContent = `#${entry.ply} ${delayVal.toFixed(2)}s ${tag}`;
        logEl.appendChild(chip);
      }
    }
  }

  const tellEl = $("tell-timeline");
  if (tellEl) {
    tellEl.replaceChildren();
    if (!Array.isArray(state.tellTimeline) || state.tellTimeline.length === 0) {
      tellEl.textContent = "No tells or triggers recorded yet.";
    } else {
      for (const item of state.tellTimeline) {
        const chip = document.createElement("span");
        chip.className = "cadence-chip";
        const parts = [`#${item.ply ?? "?"}`];
        if (item.trigger) parts.push(String(item.trigger));
        if (item.clock_tell && item.clock_tell !== "any") parts.push(String(item.clock_tell));
        chip.textContent = parts.join(" · ");
        tellEl.appendChild(chip);
      }
    }
  }

  const dbgEl = $("debug-trigger-panel");
  if (dbgEl) {
    dbgEl.replaceChildren();
    const dbg = state.lastBanterDebug;
    if (!dbg || typeof dbg !== "object") {
      dbgEl.textContent = "No trigger metadata recorded yet.";
    } else {
      const fields = [
        ["trigger", dbg.trigger],
        ["line_id", dbg.line_id],
        ["pillar", dbg.pillar],
        ["mood", dbg.mood],
        ["clock_tell", dbg.clock_tell],
        ["tier", dbg.tier],
      ];
      let added = 0;
      for (const [k, v] of fields) {
        if (v !== undefined && v !== null && String(v).trim() !== "") {
          const badge = document.createElement("span");
          badge.className = "debug-kv";
          badge.textContent = `${k}: ${String(v)}`;
          dbgEl.appendChild(badge);
          added += 1;
        }
      }
      if (added === 0) {
        dbgEl.textContent = "No trigger metadata recorded yet.";
      }
    }
  }
}

async function fetchAutopsySnapshot(sid, expectedGen) {
  if (!isValidSessionId(sid)) return false;
  try {
    const res = await fetch(`/api/autopsy/${encodeURIComponent(sid)}`, {
      headers: apiHeaders(),
    });
    if (res.status === 404) {
      if (expectedGen === state.requestGen && sid === state.sessionId) {
        await recoverExpiredSession("Session expired — starting a fresh match...");
      }
      return false;
    }
    if (!res.ok) return false;
    const data = await res.json();
    if (expectedGen !== state.requestGen || sid !== state.sessionId) return false;

    if (typeof data.pgn === "string" && data.pgn) {
      state.pgn = data.pgn;
    }
    ingestTelemetryFromResponse(data, { preserveMode: true, recordCadence: false });
    if (state.autopsyOpen) {
      renderAutopsyDetails();
    }
    return true;
  } catch (_) {
    return false;
  }
}

function setAutopsyOpen(open, { fetchLive = false } = {}) {
  state.autopsyOpen = Boolean(open);
  const drawer = $("autopsy-drawer");
  if (!drawer) return;

  if (state.autopsyOpen) {
    renderAutopsyDetails();
    drawer.hidden = false;
    drawer.classList.remove("hidden");
    const evalBar = $("eval-bar");
    if (evalBar) {
      evalBar.classList.toggle("hidden", !state.autopsyEvalVisible);
    }
    const toggleBtn = $("toggle-eval-btn");
    if (toggleBtn) {
      toggleBtn.textContent = state.autopsyEvalVisible ? "Hide Eval Bar" : "Show Eval Bar";
    }
    if (fetchLive && state.sessionId) {
      fetchAutopsySnapshot(state.sessionId, state.requestGen);
    }
  } else {
    drawer.classList.add("hidden");
    drawer.hidden = true;
    clearAutopsyDOM();
  }
}

function toggleAutopsy() {
  if (!state.autopsyOpen) {
    setAutopsyOpen(true, { fetchLive: !state.gameOver || !state.evalHistory.length });
  } else {
    setAutopsyOpen(false);
  }
}

function updateGameOverUI() {
  const banner = $("game-over-banner");
  const summary = $("game-over-summary");
  const openBtn = $("open-autopsy-btn");
  const resignBtn = $("resign-btn");

  if (state.gameOver) {
    const term = (state.termination || "game over").replace(/_/g, " ");
    if (summary) summary.textContent = `Game Over — ${state.result} (${term})`;
    if (banner) banner.classList.remove("hidden");
    if (openBtn) openBtn.classList.remove("hidden");
    if (resignBtn) resignBtn.disabled = true;
  } else {
    if (banner) banner.classList.add("hidden");
    if (openBtn) openBtn.classList.add("hidden");
    if (resignBtn) resignBtn.disabled = !state.sessionId || state.resigning;
  }
}

/* ==================== SHARE HUMILIATION & PGN ==================== */
function pickTopRoast() {
  if (state.roastHistory.length === 0) {
    const current = $("banter-text")?.textContent?.trim();
    return current || "Better luck next game.";
  }
  const priority = state.roastHistory.findLast
    ? state.roastHistory.findLast((r) => r.dramatic)
    : [...state.roastHistory].reverse().find((r) => r.dramatic);
  return (priority || state.roastHistory[state.roastHistory.length - 1]).text;
}

function synthesizeMovetextFallback() {
  if (!Array.isArray(state.moveHistory) || state.moveHistory.length === 0) {
    return state.result || "*";
  }
  const tokens = [];
  for (let i = 0; i < state.moveHistory.length; i += 2) {
    const moveNo = Math.floor(i / 2) + 1;
    const w = state.moveHistory[i]?.san || state.moveHistory[i]?.uci || "";
    const b = state.moveHistory[i + 1]?.san || state.moveHistory[i + 1]?.uci || "";
    tokens.push(b ? `${moveNo}. ${w} ${b}` : `${moveNo}. ${w}`);
  }
  if (state.result) tokens.push(state.result);
  return tokens.join(" ");
}

function setShareFallbackOpen(open, text = "") {
  state.shareFallbackOpen = Boolean(open);
  const modal = $("share-fallback-modal");
  const ta = $("share-fallback-text");
  if (!modal) return;
  if (state.shareFallbackOpen) {
    if (ta) ta.value = text;
    modal.hidden = false;
    modal.classList.remove("hidden");
    if (ta) {
      ta.focus({ preventScroll: true });
      ta.select();
      try {
        ta.setSelectionRange(0, text.length);
      } catch (_) {}
    }
  } else {
    modal.classList.add("hidden");
    modal.hidden = true;
    if (ta) ta.value = "";
  }
}

async function copyTextSafe(text) {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_) {}

  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.focus({ preventScroll: true });
    ta.select();
    try {
      ta.setSelectionRange(0, text.length);
    } catch (_) {}
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return Boolean(ok);
  } catch (_) {
    return false;
  }
}

async function handleShareHumiliation() {
  // Strictly synchronous payload build (no await fetch before copyTextSafe) to preserve Safari/iframe user activation
  const pgnText = (state.pgn || "").trim() || synthesizeMovetextFallback();
  const term = (state.termination || "in progress").replace(/_/g, " ");
  const openingLine = state.openingName ? `Opening: ${state.openingName}\n` : "";
  const topRoast = pickTopRoast();
  const payload = [
    `RageBaitChessRL — ${state.result} (${term})`,
    `${openingLine}Villain's Top Roast: "${topRoast}"`,
    "",
    pgnText,
  ]
    .join("\n")
    .trim();

  const copied = await copyTextSafe(payload);
  if (copied) {
    showToast("Copied! Share your humiliation.");
  } else {
    setShareFallbackOpen(true, payload);
    showToast("Clipboard blocked — copy from the selected box.");
  }
}

/* ==================== PROMOTION MODAL ==================== */
function askPromotion(color) {
  return new Promise((resolve) => {
    const modal = $("promo-modal");
    const imgs = modal.querySelectorAll("img");
    const prefix = color === "w" ? "w" : "b";
    const pieces = ["Q", "R", "B", "N"];
    imgs.forEach((img, idx) => {
      img.src = `/static/assets/pieces/${prefix}${pieces[idx]}.svg`;
    });
    modal.classList.remove("hidden");

    let settled = false;
    const cleanup = (choice) => {
      if (settled) return;
      settled = true;
      modal.classList.add("hidden");
      modal.removeEventListener("click", onClick);
      window.removeEventListener("keydown", onKey);
      if (state.cancelPromo === cancelFn) {
        state.cancelPromo = null;
      }
      resolve(choice);
    };

    const cancelFn = () => cleanup(null);
    state.cancelPromo = cancelFn;
    // Lock board interaction while promotion modal is active
    state.cg?.set({ movable: { color: null, dests: new Map() } });

    const onClick = (ev) => {
      const btn = ev.target.closest("button[data-piece]");
      if (btn) {
        cleanup(btn.dataset.piece);
      } else if (ev.target === modal) {
        cleanup(null);
      }
    };

    const onKey = (ev) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        cleanup(null);
      }
    };

    modal.addEventListener("click", onClick);
    window.addEventListener("keydown", onKey);
  });
}

/* ==================== CORE GAMEPLAY FLOW ==================== */
async function recoverExpiredSession(message) {
  if (state.recoveringSession) return;
  state.recoveringSession = true;
  state.sessionId = null;
  state.sessionToken = null;
  showToast(message || "Session expired — starting a fresh match...");
  try {
    await startNewGame();
  } finally {
    state.recoveringSession = false;
  }
}

function ingestTelemetryFromResponse(data, { preserveMode = false, recordCadence = true } = {}) {
  if (!data || typeof data !== "object") return;

  if (typeof data.eval_cp === "number") {
    state.evalCp = data.eval_cp;
  }
  if (Array.isArray(data.eval_history) && data.eval_history.length > 0) {
    state.evalHistory = data.eval_history.map((v) => Number(v) || 0);
  }
  if (Array.isArray(data.blunder_plies)) {
    state.blunderPlies = data.blunder_plies.map((p) => Number(p));
  }
  if (Array.isArray(data.belief) && data.belief.length === 4) {
    state.belief = data.belief;
  }
  if (typeof data.map_tier === "string" && data.map_tier) {
    state.mapTier = data.map_tier;
  }
  if (typeof data.shark_lock_triggered === "boolean") {
    state.sharkLockTriggered = data.shark_lock_triggered;
  }
  if (data.shark_lock_ply !== undefined) {
    state.sharkLockPly = data.shark_lock_ply;
  }
  if (typeof data.traps_sprung === "number") state.trapsSprung = data.traps_sprung;
  if (typeof data.bm_promotions_done === "number") {
    state.bmPromotionsDone = data.bm_promotions_done;
  }
  if (data.clock_regime) state.clockRegime = data.clock_regime;
  if (data.clock_tell) state.clockTell = data.clock_tell;
  if (data.banter_debug !== undefined && data.banter_debug !== null) {
    state.lastBanterDebug = data.banter_debug;
  }
  if (Array.isArray(data.tell_timeline)) {
    state.tellTimeline = data.tell_timeline;
  }
  if (typeof data.opening_name === "string") {
    updateOpeningBadge(data.opening_name);
  }

  if (Array.isArray(data.cadence_log)) {
    state.cadenceLog = data.cadence_log.map((item) => ({
      ply: Number(item.ply ?? 0),
      delay: Number(item.delay_s ?? item.delay ?? 0),
      regime: item.clock_regime || "",
    }));
  } else if (recordCadence && data.bot_move_uci) {
    const delaySec = Number(data.cadence_delay_sec ?? data.bot_delay_sec ?? 0);
    state.cadenceLog.push({
      ply: Array.isArray(data.move_history) ? data.move_history.length : state.cadenceLog.length + 1,
      delay: delaySec,
      regime: "",
    });
  }

  if (!preserveMode) {
    syncSeriousModeUI();
    const mood =
      data.bot_mood || data.banter?.mood || (state.mode === "serious" ? "serious" : state.botMood);
    updateVillainMood(mood);
  } else if (state.mode === "serious") {
    syncSeriousModeUI();
    updateVillainMood("serious");
  }
}

async function reconcileSessionSnapshot(sid, expectedGen) {
  if (!isValidSessionId(sid)) return false;
  try {
    const res = await fetch(`/api/session/${encodeURIComponent(sid)}`, {
      headers: apiHeaders(),
    });
    if (res.status === 404) {
      if (expectedGen === state.requestGen && sid === state.sessionId) {
        await recoverExpiredSession();
      }
      return false;
    }
    if (!res.ok) return false;
    const snap = await res.json();
    if (expectedGen !== state.requestGen || sid !== state.sessionId) return false;

    if (snap.fen) {
      state.chess.load(snap.fen);
    }
    if (Array.isArray(snap.move_history)) {
      state.moveHistory = snap.move_history;
      rebuildFenHistory(state.moveHistory);
    }
    state.captured = normalizeCaptured(snap.captured);

    const lastMoveItem =
      state.moveHistory.length > 0 ? state.moveHistory[state.moveHistory.length - 1] : null;
    if (snap.bot_move_uci && snap.bot_move_uci.length >= 4) {
      state.lastLiveMove = [snap.bot_move_uci.slice(0, 2), snap.bot_move_uci.slice(2, 4)];
    } else if (lastMoveItem?.uci && lastMoveItem.uci.length >= 4) {
      state.lastLiveMove = [lastMoveItem.uci.slice(0, 2), lastMoveItem.uci.slice(2, 4)];
    }

    if (typeof snap.pgn === "string" && snap.pgn) state.pgn = snap.pgn;
    if (snap.legal_dests && typeof snap.legal_dests === "object") {
      state.legalDests = snap.legal_dests;
    }
    if (typeof snap.human_clock_sec === "number") {
      state.humanClockSec = snap.human_clock_sec;
      state.humanClockAtTurnStart = snap.human_clock_sec;
    }
    if (typeof snap.bot_clock_sec === "number") {
      state.botClockSec = snap.bot_clock_sec;
    }
    if (typeof snap.game_over === "boolean" && !state.gameOver) {
      state.gameOver = snap.game_over;
    }
    if (snap.result && state.result === "*") state.result = snap.result;
    if (snap.termination && !state.termination) state.termination = snap.termination;

    ingestTelemetryFromResponse(snap, { preserveMode: true, recordCadence: false });
    return true;
  } catch (_) {
    return false;
  }
}

async function syncModeToServer(reqSid, targetMode, myModeGen) {
  if (!isValidSessionId(reqSid)) return false;
  try {
    const res = await fetch("/api/mode", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        session_id: reqSid,
        game_id: reqSid,
        mode: targetMode,
      }),
    });
    if (res.status === 404) {
      if (reqSid === state.sessionId) {
        await recoverExpiredSession();
      }
      return false;
    }
    if (!res.ok) return false;
    const data = await res.json();
    if (reqSid !== state.sessionId || myModeGen !== state.modeGen) return false;
    syncSeriousModeUI();
    updateVillainMood(data.bot_mood || (state.mode === "serious" ? "serious" : "smug"));
    renderPlayerStrips();
    if (state.autopsyOpen) {
      await fetchAutopsySnapshot(reqSid, state.requestGen);
    }
    return true;
  } catch (_) {
    return false;
  }
}

async function handleHumanMove(orig, dest) {
  sfx.unlock();
  if (
    state.busy ||
    state.gameOver ||
    state.viewPly !== null ||
    state.cancelPromo !== null ||
    !state.sessionId
  ) {
    return;
  }

  const myGen = state.requestGen;
  const reqSid = state.sessionId;
  const piece = state.chess.get(orig);
  let promo;
  if (
    piece &&
    piece.type === "p" &&
    ((piece.color === "w" && dest[1] === "8") || (piece.color === "b" && dest[1] === "1"))
  ) {
    promo = await askPromotion(piece.color);
    if (myGen !== state.requestGen || reqSid !== state.sessionId) return;
    if (!promo) {
      renderBoardState();
      return;
    }
  }

  const moveTimeSec = Math.max(0.05, (performance.now() - state.turnStartMs) / 1000.0);
  state.humanClockSec = Math.max(0, state.humanClockAtTurnStart - moveTimeSec);
  state.humanClockAtTurnStart = state.humanClockSec;

  const uci = orig + dest + (promo || "");
  const prevLastLiveMove = state.lastLiveMove;
  let moveObj = null;
  try {
    moveObj = state.chess.move({ from: orig, to: dest, promotion: promo });
  } catch (_) {
    moveObj = null;
  }
  if (!moveObj) {
    renderBoardState();
    return;
  }

  const moveModeGen = state.modeGen;
  state.lastLiveMove = [orig, dest];
  state.captured = computeCapturedFromChess(state.chess);

  if (state.chess.inCheck()) {
    sfx.playCheck();
  } else if (moveObj.captured) {
    sfx.playCapture();
  } else {
    sfx.playMove();
  }

  state.busy = true;
  setPlotting(true);
  renderPlayerStrips();
  renderBoardState();

  const fetchStartMs = performance.now();
  try {
    const res = await fetch("/api/move", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        session_id: reqSid,
        game_id: reqSid,
        uci,
        human_move_time_sec: Number(moveTimeSec.toFixed(3)),
        human_clock_sec: Number(state.humanClockSec.toFixed(2)),
        bot_clock_sec: Number(state.botClockSec.toFixed(2)),
      }),
    });

    if (res.status === 404) {
      if (myGen !== state.requestGen || reqSid !== state.sessionId) return;
      setPlotting(false);
      state.busy = false;
      await recoverExpiredSession();
      return;
    }

    const data = await res.json();
    if (myGen !== state.requestGen || reqSid !== state.sessionId) return;
    if (!res.ok) throw new Error(data.detail || "Move rejected by server");

    // Honor cadence delay with animated "plotting..." indicator (capped <= 4.5s)
    const rawDelaySec = Number(data.cadence_delay_sec ?? data.bot_delay_sec ?? 0);
    const fetchElapsedMs = performance.now() - fetchStartMs;
    const targetVisualMs = Math.min(Math.max(0, rawDelaySec * 1000), 4500);
    const remainingWaitMs = data.bot_move_uci
      ? Math.max(rawDelaySec >= 0.12 ? 120 : 0, targetVisualMs - fetchElapsedMs)
      : 0;

    if (remainingWaitMs > 30) {
      const stillValid = await sleepCancellable(remainingWaitMs, myGen);
      if (!stillValid || reqSid !== state.sessionId) return;
    }

    setPlotting(false);

    if (typeof data.human_clock_sec === "number") {
      state.humanClockSec = data.human_clock_sec;
      state.humanClockAtTurnStart = data.human_clock_sec;
    }
    if (typeof data.bot_clock_sec === "number") {
      state.botClockSec = data.bot_clock_sec;
    }

    state.chess.load(data.fen);
    state.pgn = data.pgn || "";
    state.legalDests = data.legal_dests || {};
    state.gameOver = Boolean(data.game_over);
    state.result = data.result || "*";
    state.termination = data.termination || null;
    state.moveHistory = Array.isArray(data.move_history) ? data.move_history : state.moveHistory;
    rebuildFenHistory(state.moveHistory);
    state.captured = normalizeCaptured(data.captured);

    state.lastLiveMove = data.bot_move_uci
      ? [data.bot_move_uci.slice(0, 2), data.bot_move_uci.slice(2, 4)]
      : [orig, dest];

    // Fog-of-War contract (§2.1): consume server-computed boolean player_blunder (never live eval_cp)
    const isBlunder = Boolean(data.player_blunder);

    ingestTelemetryFromResponse(data, {
      preserveMode: state.modeGen !== moveModeGen,
      recordCadence: true,
    });

    if (data.bot_move_san) {
      if (data.bot_move_san.includes("+") || data.bot_move_san.includes("#")) {
        sfx.playCheck();
      } else if (data.bot_move_san.includes("x")) {
        sfx.playCapture();
      } else {
        sfx.playMove();
      }
    }
    if (isBlunder) {
      triggerBlunderJuice();
    }

    const dramatic =
      isBlunder ||
      state.gameOver ||
      state.botMood === "sadistic_bm" ||
      state.botMood === "predator";
    const roastText = data.banter?.text || data.banter_text || "";
    const revealed = recordAndRevealBanter(roastText, data.banter_debug, {
      dramatic,
      playAudio: !isBlunder,
      plyHint: data.banter?.ply ?? state.moveHistory.length,
    });

    if (!revealed && state.gameOver && !data.bot_move_uci) {
      const humanWon =
        (state.humanColor === "white" && state.result === "1-0") ||
        (state.humanColor === "black" && state.result === "0-1");
      const endLine = humanWon
        ? "Checkmate? Fine. Enjoy that fluke while it lasts."
        : "A draw? You escaped by the skin of your teeth.";
      recordAndRevealBanter(
        endLine,
        { line_id: `human_end_${state.result}` },
        { dramatic: true, playAudio: false }
      );
    }

    state.busy = false;
    state.viewPly = null;
    renderBoardState();
    renderPlayerStrips();
    renderMoveHistory();
    updateGameOverUI();

    if (state.gameOver) {
      const humanWon =
        (state.humanColor === "white" && state.result === "1-0") ||
        (state.humanColor === "black" && state.result === "0-1");
      sfx.playGameOver(humanWon);
      state.autopsyEvalVisible = true;
      setAutopsyOpen(true, { fetchLive: !data.autopsy_available });
    } else {
      state.turnStartMs = performance.now();
      state.humanClockAtTurnStart = state.humanClockSec;
      if (state.autopsyOpen) {
        await fetchAutopsySnapshot(reqSid, myGen);
      }
    }
  } catch (err) {
    if (myGen !== state.requestGen || reqSid !== state.sessionId) return;
    setPlotting(false);
    state.busy = false;
    state.chess.undo();
    state.lastLiveMove = prevLastLiveMove;
    state.captured = computeCapturedFromChess(state.chess);
    renderBoardState();
    renderPlayerStrips();
    showToast(err?.message || "Move failed — board restored.");
  }
}

async function startNewGame() {
  cancelPendingWork();
  const myGen = state.requestGen;
  state.modeGen += 1;
  state.resigning = false;
  setMobileMenuOpen(false);
  setShareFallbackOpen(false);

  state.sessionId = null;
  state.sessionToken = null;
  state.humanColor = $("side-select").value;
  state.boardOrientation = state.humanColor;
  state.mode = $("mode-select").value;
  const requestedMode = state.mode;
  state.seriousMode = state.mode === "serious";
  state.chess = new Chess();
  state.busy = true;
  state.gameOver = false;
  state.result = "*";
  state.termination = null;
  state.pgn = "";
  state.legalDests = {};
  state.lastLiveMove = undefined;
  state.humanClockSec = state.timeControlSec;
  state.humanClockAtTurnStart = state.timeControlSec;
  state.botClockSec = state.timeControlSec;
  state.lastHeartbeatSec = -1;
  state.evalCp = 0;
  state.evalHistory = [0];
  state.blunderPlies = null;
  state.belief = [0.25, 0.25, 0.25, 0.25];
  state.mapTier = "Uncertain";
  state.sharkLockTriggered = false;
  state.sharkLockPly = null;
  state.trapsSprung = 0;
  state.bmPromotionsDone = 0;
  state.clockRegime = "normal";
  state.clockTell = "any";
  state.cadenceLog = [];
  state.tellTimeline = [];
  state.lastBanterDebug = null;
  state.lastBanterKey = "";
  state.roastHistory = [];
  state.moveHistory = [];
  state.fenHistory = [START_FEN];
  state.viewPly = null;
  state.captured = { white: [], black: [], material_diff: 0 };
  state.autopsyEvalVisible = true;

  // Strict Fog-of-War & clean board/banter reset before fetch
  setAutopsyOpen(false);
  clearAutopsyDOM();
  updateOpeningBadge("");
  syncSeriousModeUI();
  updateVillainMood(state.seriousMode ? "serious" : "smug");
  updateGameOverUI();
  setPlotting(state.humanColor === "black");
  const bubbleInit = $("banter-text");
  if (bubbleInit) {
    bubbleInit.textContent =
      state.humanColor === "black"
        ? "Plotting opening move..."
        : "Fresh board. Make your move.";
  }
  renderBoardState();
  renderPlayerStrips();
  renderMoveHistory();

  const maxAttempts = WAKE_RETRY_DELAYS_MS.length + 1;
  let data = null;
  let lastErr = null;

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    if (myGen !== state.requestGen) return;
    try {
      const res = await fetch("/api/new_game", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          human_color: state.humanColor,
          mode: requestedMode,
          time_control_sec: state.timeControlSec,
          increment_sec: 0,
        }),
      });
      if (myGen !== state.requestGen) return;

      const contentType = res.headers.get("content-type") || "";
      const isWakeTransient =
        res.status === 502 ||
        res.status === 503 ||
        res.status === 504 ||
        !contentType.includes("application/json");

      if (isWakeTransient && attempt < maxAttempts - 1) {
        showToast("Waking engine...");
        setPlotting(true);
        const ok = await sleepCancellable(WAKE_RETRY_DELAYS_MS[attempt], myGen);
        if (!ok) return;
        continue;
      }

      const rawBody = await res.text();
      if (myGen !== state.requestGen) return;

      let parsed = null;
      try {
        parsed = JSON.parse(rawBody);
      } catch (_) {
        if (attempt < maxAttempts - 1) {
          showToast("Waking engine...");
          setPlotting(true);
          const ok = await sleepCancellable(WAKE_RETRY_DELAYS_MS[attempt], myGen);
          if (!ok) return;
          continue;
        }
        throw new Error("Engine is still starting up. Please retry.");
      }

      if (!res.ok) {
        throw new Error(parsed?.detail || "Failed to start new game");
      }
      data = parsed;
      lastErr = null;
      break;
    } catch (err) {
      if (myGen !== state.requestGen) return;
      lastErr = err;
      const isNetworkErr = err instanceof TypeError;
      if (isNetworkErr && attempt < maxAttempts - 1) {
        showToast("Waking engine...");
        setPlotting(true);
        const ok = await sleepCancellable(WAKE_RETRY_DELAYS_MS[attempt], myGen);
        if (!ok) return;
        continue;
      }
      break;
    }
  }

  if (myGen !== state.requestGen) return;
  if (!data) {
    setPlotting(false);
    state.busy = false;
    showToast(lastErr?.message || "Could not reach chess server.");
    return;
  }

  const rawSid = data.session_id || data.game_id;
  if (!isValidSessionId(rawSid)) {
    setPlotting(false);
    state.busy = false;
    showToast("Invalid session ID returned by server.");
    return;
  }

  setPlotting(false);
  state.sessionId = rawSid;
  state.sessionToken = typeof data.session_token === "string" ? data.session_token : null;
  state.chess.load(data.fen);
  state.pgn = data.pgn || "";
  state.legalDests = data.legal_dests || {};
  state.gameOver = Boolean(data.game_over);
  state.result = data.result || "*";
  state.termination = data.termination || null;
  state.moveHistory = Array.isArray(data.move_history) ? data.move_history : [];
  rebuildFenHistory(state.moveHistory);
  state.captured = normalizeCaptured(data.captured);
  if (typeof data.human_clock_sec === "number") {
    state.humanClockSec = data.human_clock_sec;
    state.humanClockAtTurnStart = data.human_clock_sec;
  }
  if (typeof data.bot_clock_sec === "number") {
    state.botClockSec = data.bot_clock_sec;
  }

  state.lastLiveMove = data.bot_move_uci
    ? [data.bot_move_uci.slice(0, 2), data.bot_move_uci.slice(2, 4)]
    : undefined;

  // T-076: Reconcile mid-fetch mode change if user toggled #mode-select during /api/new_game
  const modeChangedDuringFetch = state.mode !== requestedMode;
  ingestTelemetryFromResponse(data, {
    preserveMode: modeChangedDuringFetch,
    recordCadence: true,
  });

  if (modeChangedDuringFetch) {
    await syncModeToServer(state.sessionId, state.mode, state.modeGen);
    if (myGen !== state.requestGen) return;
  }

  const cfg = {
    fen: data.fen,
    orientation: state.boardOrientation,
    turnColor: state.chess.turn() === "w" ? "white" : "black",
    lastMove: state.lastLiveMove,
    check: state.chess.inCheck(),
    movable: {
      free: false,
      color: state.gameOver ? null : state.humanColor,
      dests: toCgDests(state.legalDests),
      showDests: true,
      events: {
        after: (orig, dest) => handleHumanMove(orig, dest),
      },
    },
    draggable: { enabled: true, showGhost: true },
    highlight: { lastMove: true, check: true },
  };

  if (!state.cg) {
    state.cg = Chessground($("board"), cfg);
  } else {
    state.cg.set(cfg);
  }

  const introBanter = data.banter?.text || data.banter_text || "";
  const revealed = recordAndRevealBanter(introBanter, data.banter_debug, {
    dramatic: false,
    playAudio: false,
    plyHint: data.banter?.ply ?? 0,
  });
  if (!revealed) {
    const bubble = $("banter-text");
    if (bubble) {
      bubble.textContent =
        state.mode === "serious"
          ? "Serious 3500+ mode locked in. No tricks—just calculation."
          : "Fresh board. Make your move and let's see what you've got.";
    }
  }

  state.busy = false;
  state.turnStartMs = performance.now();
  state.humanClockAtTurnStart = state.humanClockSec;
  renderPlayerStrips();
  renderMoveHistory();
  updateGameOverUI();

  if (state.autopsyOpen) {
    await fetchAutopsySnapshot(state.sessionId, myGen);
  }
}

async function handleResign() {
  sfx.unlock();
  if (!state.sessionId || state.gameOver || state.resigning) return;

  state.resigning = true;
  const resignBtn = $("resign-btn");
  if (resignBtn) resignBtn.disabled = true;

  const sid = state.sessionId;
  const wasBusy = state.busy;
  cancelPendingWork();
  const myGen = state.requestGen;
  state.busy = true;

  try {
    const res = await fetch("/api/resign", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        session_id: sid,
        game_id: sid,
      }),
    });

    if (res.status === 404) {
      if (myGen !== state.requestGen || sid !== state.sessionId) return;
      state.busy = false;
      state.resigning = false;
      await recoverExpiredSession();
      return;
    }

    const data = await res.json();
    if (myGen !== state.requestGen || sid !== state.sessionId) return;
    if (!res.ok) throw new Error(data.detail || "Resign failed");

    state.gameOver = true;
    state.result = data.result || (state.humanColor === "white" ? "0-1" : "1-0");
    state.termination = data.termination || "resignation";
    if (typeof data.pgn === "string" && data.pgn) state.pgn = data.pgn;

    if (data.fen) {
      state.chess.load(data.fen);
    }
    if (Array.isArray(data.move_history)) {
      state.moveHistory = data.move_history;
      rebuildFenHistory(state.moveHistory);
    }
    if (data.captured) {
      state.captured = normalizeCaptured(data.captured);
    }
    if (typeof data.human_clock_sec === "number") {
      state.humanClockSec = data.human_clock_sec;
      state.humanClockAtTurnStart = data.human_clock_sec;
    }
    if (typeof data.bot_clock_sec === "number") {
      state.botClockSec = data.bot_clock_sec;
    }

    // Per §2.1.3, POST /api/resign returns full Autopsy + fresh resignation banter directly.
    if (data.autopsy_available || Array.isArray(data.eval_history)) {
      ingestTelemetryFromResponse(data, { preserveMode: true, recordCadence: false });
    } else {
      await reconcileSessionSnapshot(sid, myGen);
      if (myGen !== state.requestGen || sid !== state.sessionId) return;
      state.gameOver = true;
      if (data.result) state.result = data.result;
      if (data.termination) state.termination = data.termination;
      if (data.pgn) state.pgn = data.pgn;
      if (data.banter_debug) state.lastBanterDebug = data.banter_debug;
    }

    const mood = data.banter?.mood || (state.mode === "serious" ? "serious" : "sadistic_bm");
    updateVillainMood(mood);

    const roastText = data.banter?.text || data.banter_text || "";
    const revealed = recordAndRevealBanter(roastText, data.banter_debug, {
      dramatic: true,
      playAudio: false,
      plyHint: `resign_${state.moveHistory.length}`,
    });
    if (!revealed) {
      recordAndRevealBanter(
        "Resigned? Smartest move you played all game.",
        { line_id: "resign_standard" },
        { dramatic: true, playAudio: false }
      );
    }

    sfx.playGameOver(false);
    state.busy = false;
    state.viewPly = null;
    state.autopsyEvalVisible = true;
    renderBoardState();
    renderPlayerStrips();
    renderMoveHistory();
    updateGameOverUI();
    setAutopsyOpen(true);
  } catch (err) {
    if (myGen !== state.requestGen || sid !== state.sessionId) return;
    if (wasBusy) {
      await reconcileSessionSnapshot(sid, myGen);
      if (myGen !== state.requestGen || sid !== state.sessionId) return;
    }
    state.busy = false;
    renderBoardState();
    renderPlayerStrips();
    renderMoveHistory();
    updateGameOverUI();
    if (state.gameOver) {
      state.autopsyEvalVisible = true;
      setAutopsyOpen(true);
    }
    showToast(err?.message || "Resign failed.");
  } finally {
    state.resigning = false;
    if (resignBtn) {
      resignBtn.disabled = state.gameOver || !state.sessionId;
    }
  }
}

/* ==================== EVENT WIRING & INIT ==================== */
function bindUserGestureAudioUnlock() {
  const unlockOnce = () => {
    sfx.unlock();
  };
  window.addEventListener("pointerdown", unlockOnce, { passive: true });
  window.addEventListener("keydown", unlockOnce, { passive: true });
}

function bindGlobalShortcuts() {
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (state.shareFallbackOpen) {
        e.preventDefault();
        setShareFallbackOpen(false);
        return;
      }
      // Prioritize promo modal over autopsy drawer on Escape
      if (state.cancelPromo !== null) {
        return;
      }
      if (state.autopsyOpen) {
        e.preventDefault();
        setAutopsyOpen(false);
        return;
      }
    }

    if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "d") {
      // Suppress Ctrl+Shift+D while promotion or share modal is open
      if (state.cancelPromo !== null || state.shareFallbackOpen) {
        e.preventDefault();
        return;
      }
      e.preventDefault();
      toggleAutopsy();
      return;
    }

    const tag = e.target?.tagName;
    if (
      tag === "INPUT" ||
      tag === "SELECT" ||
      tag === "TEXTAREA" ||
      e.target?.isContentEditable
    ) {
      return;
    }

    // T-079: Suppress board scrubbing while promo modal, autopsy drawer, or share modal is open
    if (state.autopsyOpen || state.cancelPromo !== null || state.shareFallbackOpen) {
      return;
    }

    const latestPly = state.fenHistory.length - 1;
    if (latestPly <= 0) return;
    const currentPly = state.viewPly === null ? latestPly : state.viewPly;

    if (e.key === "ArrowLeft") {
      e.preventDefault();
      jumpToPly(currentPly - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      jumpToPly(currentPly + 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      jumpToPly(0);
    } else if (e.key === "End") {
      e.preventDefault();
      jumpToPly(latestPly);
    }
  });
}

async function init() {
  bindUserGestureAudioUnlock();
  bindGlobalShortcuts();
  clearAutopsyDOM();

  // T-078: Sync #sound-btn with persisted mute state on load
  const soundBtn = $("sound-btn");
  if (soundBtn) {
    const initiallyMuted = sfx.isMuted();
    soundBtn.textContent = `SFX: ${initiallyMuted ? "Off" : "On"}`;
    soundBtn.setAttribute("aria-pressed", String(initiallyMuted));
  }

  try {
    const h = await fetch("/api/health").then((r) => r.json());
    const badge = $("cuda-badge");
    if (badge) {
      badge.textContent = h.cuda ? `CUDA: ${h.device}` : `CPU: ${h.device || "cpu"}`;
      if (h.cuda) badge.classList.add("pill-cuda");
    }
  } catch (_) {
    const badge = $("cuda-badge");
    if (badge) badge.textContent = "Engine: offline";
  }

  $("mobile-menu-btn")?.addEventListener("click", () => {
    const isOpen = $("topbar-controls")?.classList.contains("mobile-open");
    setMobileMenuOpen(!isOpen);
  });

  $("new-game-btn")?.addEventListener("click", () => {
    sfx.unlock();
    startNewGame();
  });

  $("side-select")?.addEventListener("change", () => {
    sfx.unlock();
    setMobileMenuOpen(false);
    startNewGame();
  });

  $("theme-select")?.addEventListener("change", (e) => {
    const theme = e.target.value;
    document.body.dataset.boardTheme = theme;
    setMobileMenuOpen(false);
  });

  $("sound-btn")?.addEventListener("click", () => {
    const muted = sfx.toggleMute();
    const btn = $("sound-btn");
    if (btn) {
      btn.textContent = `SFX: ${muted ? "Off" : "On"}`;
      btn.setAttribute("aria-pressed", String(muted));
    }
  });

  $("flip-board-btn")?.addEventListener("click", () => {
    state.boardOrientation = state.boardOrientation === "white" ? "black" : "white";
    renderBoardState();
    renderPlayerStrips();
  });

  $("resign-btn")?.addEventListener("click", handleResign);

  $("open-autopsy-btn")?.addEventListener("click", () => setAutopsyOpen(true));
  $("banner-autopsy-btn")?.addEventListener("click", () => setAutopsyOpen(true));
  $("close-autopsy-btn")?.addEventListener("click", () => setAutopsyOpen(false));
  $("autopsy-backdrop")?.addEventListener("click", () => setAutopsyOpen(false));

  $("close-share-fallback-btn")?.addEventListener("click", () => setShareFallbackOpen(false));
  $("share-fallback-modal")?.addEventListener("click", (ev) => {
    if (ev.target === $("share-fallback-modal")) {
      setShareFallbackOpen(false);
    }
  });

  $("toggle-eval-btn")?.addEventListener("click", () => {
    state.autopsyEvalVisible = !state.autopsyEvalVisible;
    $("eval-bar")?.classList.toggle("hidden", !state.autopsyEvalVisible);
    const btn = $("toggle-eval-btn");
    if (btn) {
      btn.textContent = state.autopsyEvalVisible ? "Hide Eval Bar" : "Show Eval Bar";
    }
  });

  $("share-humiliation-btn")?.addEventListener("click", handleShareHumiliation);
  $("autopsy-share-btn")?.addEventListener("click", handleShareHumiliation);

  $("scrub-first")?.addEventListener("click", () => jumpToPly(0));
  $("scrub-prev")?.addEventListener("click", () => {
    const latest = state.fenHistory.length - 1;
    jumpToPly((state.viewPly === null ? latest : state.viewPly) - 1);
  });
  $("scrub-next")?.addEventListener("click", () => {
    const latest = state.fenHistory.length - 1;
    jumpToPly((state.viewPly === null ? latest : state.viewPly) + 1);
  });
  $("scrub-live")?.addEventListener("click", () => jumpToPly(state.fenHistory.length - 1));
  $("jump-live-btn")?.addEventListener("click", () => jumpToPly(state.fenHistory.length - 1));

  $("mode-select")?.addEventListener("change", async () => {
    state.mode = $("mode-select").value;
    state.modeGen += 1;
    syncSeriousModeUI();
    renderPlayerStrips();
    setMobileMenuOpen(false);
    const reqSid = state.sessionId;
    const myModeGen = state.modeGen;
    if (!reqSid) return;
    await syncModeToServer(reqSid, state.mode, myModeGen);
  });

  $("export-pgn-btn")?.addEventListener("click", async () => {
    setMobileMenuOpen(false);
    if (!isValidSessionId(state.sessionId)) return;
    try {
      let pgn = state.pgn;
      if (!pgn) {
        const res = await fetch(`/api/pgn/${encodeURIComponent(state.sessionId)}`, {
          headers: apiHeaders(),
        });
        if (res.status === 404) {
          await recoverExpiredSession();
          return;
        }
        if (!res.ok) throw new Error("PGN fetch failed");
        pgn = await res.text();
      }
      const blob = new Blob([pgn], { type: "text/plain" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ragebait_match.pgn";
      a.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (_) {
      showToast("PGN export failed.");
    }
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    if (resizeTimer) window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(() => {
      state.cg?.redrawAll();
    }, 100);
  });

  // Live clock tick & low-clock heartbeat (< 30s) — updates clocks only without re-rendering capture trays
  window.setInterval(() => {
    if (state.gameOver || state.busy || !state.sessionId) return;
    const isHumanTurn =
      (state.chess.turn() === "w" && state.humanColor === "white") ||
      (state.chess.turn() === "b" && state.humanColor === "black");
    if (!isHumanTurn) return;

    const elapsed = (performance.now() - state.turnStartMs) / 1000.0;
    state.humanClockSec = Math.max(0, state.humanClockAtTurnStart - elapsed);
    updateClocksOnly();

    const wholeSec = Math.floor(state.humanClockSec);
    if (wholeSec < 30 && wholeSec > 0 && wholeSec !== state.lastHeartbeatSec) {
      state.lastHeartbeatSec = wholeSec;
      sfx.playHeartbeat();
    }
  }, 200);

  await startNewGame();
}

init();
