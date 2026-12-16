import { Chessground } from "/static/vendor/chessground.min.js";
import { Chess } from "/static/vendor/chess.js";

const $ = (id) => document.getElementById(id);

const state = {
  gameId: null,
  humanColor: "white",
  mode: "ragebait",
  chess: new Chess(),
  cg: null,
  soundOn: true,
  evalVisible: true,
  humanClockSec: 300,
  botClockSec: 300,
  turnStartMs: performance.now(),
  busy: false,
  gameOver: false,
  pgn: "",
};

const sounds = {
  move: new Audio("/static/assets/sounds/move.wav"),
  capture: new Audio("/static/assets/sounds/capture.wav"),
  check: new Audio("/static/assets/sounds/check.wav"),
  banter: new Audio("/static/assets/sounds/banter.wav"),
};

function playSound(name) {
  if (!state.soundOn || !sounds[name]) return;
  try {
    sounds[name].currentTime = 0;
    sounds[name].play().catch(() => {});
  } catch (_) {}
}

function fmtClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function toCgDests(legalDestsObj) {
  const dests = new Map();
  if (!legalDestsObj) return dests;
  for (const [orig, targets] of Object.entries(legalDestsObj)) {
    dests.set(orig, targets);
  }
  return dests;
}

function updateEvalBar(evalCp) {
  const cp = Number(evalCp || 0);
  let whitePct = 50;
  let label = "0.0";
  if (Math.abs(cp) >= 9000) {
    const mateIn = Math.max(1, Math.round((11000 - Math.abs(cp)) / 10));
    whitePct = cp > 0 ? 98 : 2;
    label = (cp > 0 ? "+M" : "-M") + mateIn;
  } else {
    const clamped = Math.max(-1000, Math.min(1000, cp));
    whitePct = 50 + (clamped / 1000) * 46;
    label = (cp >= 0 ? "+" : "") + (cp / 100).toFixed(1);
  }
  $("eval-fill").style.height = `${whitePct.toFixed(1)}%`;
  $("eval-readout").textContent = label;
}

function updateBelief(belief, mapTier, seriousMode) {
  const probs = Array.isArray(belief) && belief.length === 4 ? belief : [0.25, 0.25, 0.25, 0.25];
  for (let i = 0; i < 4; i++) {
    const pct = Math.round(probs[i] * 100);
    $(`bar-${i}`).style.width = `${pct}%`;
    $(`pct-${i}`).textContent = `${pct}%`;
  }
  $("map-tier-badge").textContent = `MAP: ${mapTier || "Intermediate"}`;
  $("serious-pill").classList.toggle("hidden", !seriousMode);
}

function updateCadenceBadge(delaySec) {
  const d = Number(delaySec || 0);
  let label = "NORMAL";
  if (d >= 3.0) label = "MOCK-THINK";
  else if (d > 0 && d <= 0.25) label = "SNAP";
  $("cadence-badge").textContent = `${d.toFixed(2)}s ${label}`;
}

function updateBanter(banter, clockTell) {
  $("clock-tell-badge").textContent = `tell: ${clockTell || "any"}`;
  if (banter && banter.text) {
    $("banter-text").textContent = banter.text;
    $("trigger-badge").textContent = `trigger: ${banter.trigger_event || "quip"}`;
    playSound("banter");
  }
}

function updateMoveHistory(history) {
  const list = $("move-list");
  list.innerHTML = "";
  if (!Array.isArray(history)) return;
  for (let i = 0; i < history.length; i += 2) {
    const num = document.createElement("span");
    num.textContent = `${Math.floor(i / 2) + 1}.`;
    const w = document.createElement("span");
    w.textContent = history[i]?.san || "";
    const b = document.createElement("span");
    b.textContent = history[i + 1]?.san || "";
    list.append(num, w, b);
  }
  list.scrollTop = list.scrollHeight;
}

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
    const onClick = (ev) => {
      const btn = ev.target.closest("button[data-piece]");
      if (!btn) return;
      modal.classList.add("hidden");
      modal.removeEventListener("click", onClick);
      resolve(btn.dataset.piece);
    };
    modal.addEventListener("click", onClick);
  });
}

async function handleHumanMove(orig, dest) {
  if (state.busy || state.gameOver) return;

  const piece = state.chess.get(orig);
  let promo = undefined;
  if (piece && piece.type === "p" && ((piece.color === "w" && dest[1] === "8") || (piece.color === "b" && dest[1] === "1"))) {
    promo = await askPromotion(piece.color);
  }

  const moveTimeSec = Math.max(0.05, (performance.now() - state.turnStartMs) / 1000.0);
  state.humanClockSec = Math.max(0, state.humanClockSec - moveTimeSec);
  $("human-clock").textContent = fmtClock(state.humanClockSec);

  const uci = orig + dest + (promo || "");
  const moveObj = state.chess.move({ from: orig, to: dest, promotion: promo });
  if (!moveObj) return;

  playSound(moveObj.captured ? "capture" : "move");
  state.busy = true;
  state.cg.set({
    fen: state.chess.fen(),
    turnColor: state.chess.turn() === "w" ? "white" : "black",
    movable: { color: null, dests: new Map() },
  });

  try {
    const res = await fetch("/api/move", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        game_id: state.gameId,
        uci,
        human_move_time_sec: Number(moveTimeSec.toFixed(3)),
        human_clock_sec: Number(state.humanClockSec.toFixed(2)),
        bot_clock_sec: Number(state.botClockSec.toFixed(2)),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Move failed");

    // Visual cadence disrespect delay (capped smoothly for responsive UX)
    const visualMs = Math.min(Number(data.bot_delay_sec || 0) * 1000, 650);
    updateCadenceBadge(data.bot_delay_sec);
    if (data.bot_move_uci && visualMs > 40) {
      await new Promise((r) => setTimeout(r, visualMs));
    }

    state.chess.load(data.fen);
    state.pgn = data.pgn || "";
    state.gameOver = Boolean(data.game_over);

    const lastMove = data.bot_move_uci
      ? [data.bot_move_uci.slice(0, 2), data.bot_move_uci.slice(2, 4)]
      : [orig, dest];

    state.cg.set({
      fen: data.fen,
      lastMove,
      check: state.chess.inCheck(),
      turnColor: state.chess.turn() === "w" ? "white" : "black",
      movable: {
        color: state.gameOver ? null : state.humanColor,
        dests: toCgDests(data.legal_dests),
      },
    });

    if (data.bot_move_san) {
      if (data.bot_move_san.includes("+") || data.bot_move_san.includes("#")) {
        playSound("check");
      } else if (data.bot_move_san.includes("x")) {
        playSound("capture");
      } else {
        playSound("move");
      }
    }

    updateEvalBar(data.eval_cp);
    updateBelief(data.belief, data.map_tier, data.serious_mode);
    updateBanter(data.banter, data.clock_tell);
    updateMoveHistory(data.move_history);

    if (state.gameOver) {
      $("game-status-badge").textContent = `${data.result} (${data.termination || "over"})`;
    } else {
      state.turnStartMs = performance.now();
    }
  } catch (err) {
    $("banter-text").textContent = `Error: ${err.message}`;
  } finally {
    state.busy = false;
  }
}

async function startNewGame() {
  state.humanColor = $("side-select").value;
  state.mode = $("mode-select").value;
  state.busy = true;
  state.gameOver = false;
  state.humanClockSec = 300;
  state.botClockSec = 300;
  $("human-clock").textContent = fmtClock(300);
  $("bot-clock").textContent = fmtClock(300);
  $("game-status-badge").textContent = "in progress";

  try {
    const res = await fetch("/api/new_game", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        human_color: state.humanColor,
        mode: state.mode,
        time_control_sec: 300,
        increment_sec: 0,
      }),
    });
    const data = await res.json();
    state.gameId = data.game_id;
    state.chess.load(data.fen);
    state.pgn = data.pgn || "";

    const cfg = {
      fen: data.fen,
      orientation: state.humanColor,
      turnColor: state.chess.turn() === "w" ? "white" : "black",
      lastMove: data.bot_move_uci ? [data.bot_move_uci.slice(0, 2), data.bot_move_uci.slice(2, 4)] : undefined,
      check: state.chess.inCheck(),
      movable: {
        free: false,
        color: state.humanColor,
        dests: toCgDests(data.legal_dests),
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

    updateEvalBar(data.eval_cp);
    updateBelief(data.belief, data.map_tier, data.serious_mode);
    updateCadenceBadge(data.bot_delay_sec);
    updateMoveHistory(data.move_history);
    if (data.banter && data.banter.text) {
      updateBanter(data.banter, data.clock_tell);
    } else {
      $("banter-text").textContent = "New game started. Make your move.";
      $("trigger-badge").textContent = "trigger: start";
    }
    state.turnStartMs = performance.now();
  } finally {
    state.busy = false;
  }
}

async function init() {
  try {
    const h = await fetch("/api/health").then((r) => r.json());
    const badge = $("cuda-badge");
    badge.textContent = h.cuda ? `CUDA: ${h.device}` : "CPU";
    if (h.cuda) badge.classList.add("cuda");
  } catch (_) {}

  $("new-game-btn").addEventListener("click", startNewGame);
  $("toggle-eval-btn").addEventListener("click", () => {
    state.evalVisible = !state.evalVisible;
    $("eval-bar").classList.toggle("hidden", !state.evalVisible);
  });
  $("sound-btn").addEventListener("click", () => {
    state.soundOn = !state.soundOn;
    $("sound-btn").textContent = `Sound: ${state.soundOn ? "On" : "Off"}`;
  });
  $("mode-select").addEventListener("change", async () => {
    state.mode = $("mode-select").value;
    if (!state.gameId) return;
    const res = await fetch("/api/mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ game_id: state.gameId, mode: state.mode }),
    });
    const data = await res.json();
    $("serious-pill").classList.toggle("hidden", !data.serious_mode);
  });
  $("export-pgn-btn").addEventListener("click", async () => {
    if (!state.gameId) return;
    const pgn = await fetch(`/api/pgn/${state.gameId}`).then((r) => r.text());
    const blob = new Blob([pgn], { type: "text/plain" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `ragebait_${state.gameId}.pgn`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  setInterval(() => {
    if (!state.gameOver && !state.busy && state.gameId) {
      const dt = (performance.now() - state.turnStartMs) / 1000.0;
      $("think-timer").textContent = `think: ${dt.toFixed(1)}s`;
    }
  }, 200);

  await startNewGame();
}

init();
