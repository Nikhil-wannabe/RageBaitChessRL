/**
 * Pure Web Audio API Villain Sound Engine for RageBaitChessRL v1.2.
 * Lazily initializes and resumes AudioContext strictly after a user gesture,
 * routes all voices through a DynamicsCompressor + masterGain for clean audio
 * and instant mute silence, and persists mute state in localStorage (try/catch).
 */

const MUTE_STORAGE_KEY = "ragebait_sfx_muted";

function readPersistedMute() {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      return window.localStorage.getItem(MUTE_STORAGE_KEY) === "1";
    }
  } catch (_) {}
  return false;
}

function writePersistedMute(muted) {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.setItem(MUTE_STORAGE_KEY, muted ? "1" : "0");
    }
  } catch (_) {}
}

export class VillainSFX {
  constructor() {
    this._ctx = null;
    this._masterGain = null;
    this._compressor = null;
    this._muted = readPersistedMute();
    this._unlocked = false;
  }

  unlock() {
    this._unlocked = true;
    if (this._muted) return;
    try {
      const ctx = this._ensureContext();
      if (ctx && this._masterGain) {
        this._masterGain.gain.cancelScheduledValues(ctx.currentTime);
        this._masterGain.gain.setValueAtTime(0.85, ctx.currentTime);
      }
      if (ctx && ctx.state === "suspended") {
        const maybePromise = ctx.resume();
        if (maybePromise && typeof maybePromise.catch === "function") {
          maybePromise.catch(() => {});
        }
      }
    } catch (_) {
      // Safe no-op in restricted or headless environments
    }
  }

  silenceNow() {
    try {
      if (this._ctx && this._masterGain) {
        this._masterGain.gain.cancelScheduledValues(this._ctx.currentTime);
        this._masterGain.gain.setValueAtTime(0, this._ctx.currentTime);
      }
      if (this._ctx && this._ctx.state === "running") {
        const p = this._ctx.suspend();
        if (p && typeof p.catch === "function") {
          p.catch(() => {});
        }
      }
    } catch (_) {}
  }

  isMuted() {
    return this._muted;
  }

  setMuted(muted) {
    this._muted = Boolean(muted);
    writePersistedMute(this._muted);
    if (this._muted) {
      this.silenceNow();
    } else if (this._unlocked) {
      this.unlock();
    }
  }

  toggleMute() {
    this.setMuted(!this._muted);
    if (!this._muted) {
      this.unlock();
    }
    return this._muted;
  }

  _ensureContext() {
    if (this._muted || !this._unlocked) return null;
    try {
      if (!this._ctx) {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return null;
        this._ctx = new AudioCtx();
        this._masterGain = this._ctx.createGain();
        this._masterGain.gain.setValueAtTime(0.85, this._ctx.currentTime);
        if (typeof this._ctx.createDynamicsCompressor === "function") {
          this._compressor = this._ctx.createDynamicsCompressor();
          this._masterGain.connect(this._compressor);
          this._compressor.connect(this._ctx.destination);
        } else {
          this._masterGain.connect(this._ctx.destination);
        }
      }
      if (this._masterGain) {
        this._masterGain.gain.setValueAtTime(0.85, this._ctx.currentTime);
      }
      if (this._ctx.state === "suspended") {
        const p = this._ctx.resume();
        if (p && typeof p.catch === "function") {
          p.catch(() => {});
        }
      }
      return this._ctx;
    } catch (_) {
      return null;
    }
  }

  _outputNode(ctx) {
    return this._masterGain || ctx.destination;
  }

  _noiseBuffer(ctx, durationSec) {
    const length = Math.max(1, Math.floor(ctx.sampleRate * durationSec));
    const buffer = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (length * 0.35));
    }
    return buffer;
  }

  /** Crisp wooden piece click */
  playMove() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const now = ctx.currentTime;
      const out = this._outputNode(ctx);

      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(240, now);
      osc.frequency.exponentialRampToValueAtTime(92, now + 0.045);

      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.22, now + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.055);

      osc.connect(gain);
      gain.connect(out);
      osc.start(now);
      osc.stop(now + 0.06);

      const noise = ctx.createBufferSource();
      noise.buffer = this._noiseBuffer(ctx, 0.032);
      const filter = ctx.createBiquadFilter();
      filter.type = "bandpass";
      filter.frequency.setValueAtTime(1250, now);
      filter.Q.setValueAtTime(2.2, now);

      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(0.18, now);
      nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.032);

      noise.connect(filter);
      filter.connect(nGain);
      nGain.connect(out);
      noise.start(now);
    } catch (_) {}
  }

  /** Heavier woody capture thud */
  playCapture() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const now = ctx.currentTime;
      const out = this._outputNode(ctx);

      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(175, now);
      osc.frequency.exponentialRampToValueAtTime(48, now + 0.095);

      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.32, now + 0.005);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.11);

      osc.connect(gain);
      gain.connect(out);
      osc.start(now);
      osc.stop(now + 0.12);

      const noise = ctx.createBufferSource();
      noise.buffer = this._noiseBuffer(ctx, 0.055);
      const filter = ctx.createBiquadFilter();
      filter.type = "bandpass";
      filter.frequency.setValueAtTime(760, now);
      filter.Q.setValueAtTime(1.4, now);

      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(0.28, now);
      nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.055);

      noise.connect(filter);
      filter.connect(nGain);
      nGain.connect(out);
      noise.start(now);
    } catch (_) {}
  }

  /** Sharp check tension ping */
  playCheck() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const now = ctx.currentTime;
      const out = this._outputNode(ctx);
      const freqs = [659.25, 932.33];
      for (const freq of freqs) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, now);
        osc.frequency.exponentialRampToValueAtTime(freq * 0.96, now + 0.18);

        gain.gain.setValueAtTime(0.001, now);
        gain.gain.linearRampToValueAtTime(0.11, now + 0.008);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.19);

        osc.connect(gain);
        gain.connect(out);
        osc.start(now);
        osc.stop(now + 0.2);
      }
    } catch (_) {}
  }

  /** Discordant low-brass blunder sting */
  playBlunder() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const now = ctx.currentTime;
      const out = this._outputNode(ctx);
      const filter = ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(920, now);
      filter.frequency.exponentialRampToValueAtTime(210, now + 0.48);
      filter.Q.setValueAtTime(3.0, now);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.001, now);
      env.gain.linearRampToValueAtTime(0.22, now + 0.03);
      env.gain.exponentialRampToValueAtTime(0.001, now + 0.52);

      filter.connect(env);
      env.connect(out);

      const tones = [98.0, 103.83, 138.59];
      for (const freq of tones) {
        const osc = ctx.createOscillator();
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(freq, now);
        osc.frequency.exponentialRampToValueAtTime(freq * 0.92, now + 0.5);
        osc.connect(filter);
        osc.start(now);
        osc.stop(now + 0.54);
      }
    } catch (_) {}
  }

  /** Subtle sinister chime on roast reveal */
  playRoast() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const now = ctx.currentTime;
      const out = this._outputNode(ctx);
      const notes = [
        { f: 587.33, t: 0.0, d: 0.22, g: 0.065 },
        { f: 554.37, t: 0.075, d: 0.28, g: 0.055 },
      ];
      for (const n of notes) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(n.f, now + n.t);

        gain.gain.setValueAtTime(0.001, now + n.t);
        gain.gain.linearRampToValueAtTime(n.g, now + n.t + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.001, now + n.t + n.d);

        osc.connect(gain);
        gain.connect(out);
        osc.start(now + n.t);
        osc.stop(now + n.t + n.d + 0.02);
      }
    } catch (_) {}
  }

  /** Low-clock heartbeat double-thump (< 30s remaining) */
  playHeartbeat() {
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const now = ctx.currentTime;
      const out = this._outputNode(ctx);
      const beats = [
        { offset: 0.0, fStart: 68, fEnd: 36, peak: 0.14 },
        { offset: 0.16, fStart: 58, fEnd: 32, peak: 0.10 },
      ];
      for (const b of beats) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(b.fStart, now + b.offset);
        osc.frequency.exponentialRampToValueAtTime(b.fEnd, now + b.offset + 0.11);

        gain.gain.setValueAtTime(0.001, now + b.offset);
        gain.gain.linearRampToValueAtTime(b.peak, now + b.offset + 0.018);
        gain.gain.exponentialRampToValueAtTime(0.001, now + b.offset + 0.13);

        osc.connect(gain);
        gain.connect(out);
        osc.start(now + b.offset);
        osc.stop(now + b.offset + 0.14);
      }
    } catch (_) {}
  }

  /** Dramatic match resolution cadence */
  playGameOver(humanWon = false) {
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const now = ctx.currentTime;
      const out = this._outputNode(ctx);
      const chord = humanWon ? [392.0, 493.88, 587.33] : [220.0, 207.65, 164.81];
      chord.forEach((freq, i) => {
        const start = now + i * 0.09;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = humanWon ? "triangle" : "sawtooth";

        const filter = ctx.createBiquadFilter();
        filter.type = "lowpass";
        filter.frequency.setValueAtTime(humanWon ? 1800 : 650, start);

        osc.frequency.setValueAtTime(freq, start);
        gain.gain.setValueAtTime(0.001, start);
        gain.gain.linearRampToValueAtTime(0.11, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, start + 0.42);

        osc.connect(filter);
        filter.connect(gain);
        gain.connect(out);
        osc.start(start);
        osc.stop(start + 0.45);
      });
    } catch (_) {}
  }
}

export const sfx = new VillainSFX();

if (typeof window !== "undefined") {
  window.VillainSFX = VillainSFX;
}
