"""Psychological banter selection engine backed by transcript + humiliation corpora."""

from __future__ import annotations

import json
import math
import random
import re
import threading
from collections import deque
from pathlib import Path
from typing import Any, Optional

from src.config import (
    BANTER_DEDUP_WINDOW,
    BOT_MOODS,
    HUMILIATION_CORPUS_PATH,
    TIERS,
    TRANSCRIPT_CORPUS_PATH,
)
from src.types import BanterEvent

_BOT_MOOD_SET: frozenset[str] = frozenset(BOT_MOODS)
_SLOT_PATTERN = re.compile(r"\{([a-zA-Z0-9_]+)\}")
_RAW_TAG_PATTERN = re.compile(r"\b(?:STYLE_[A-Z0-9_]*|TELL:[A-Za-z0-9_]*)")
_NONFINITE_STRINGS: frozenset[str] = frozenset(
    {"none", "nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}
)
_GENERIC_FALLBACK_TRIGGERS: tuple[str, ...] = (
    "mittens_psyop",
    "clock_disrespect",
    "inaccuracy_20cp",
    "passive_retreat",
    "queen_trap_bait",
    "blunder_or_comeback",
)

_TRIGGER_TO_DEFAULT_MOOD: dict[str, str] = {
    "opening_shame": "smug",
    "inaccuracy_20cp": "smug",
    "mistake_80cp": "mocking",
    "blunder_200cp": "mocking",
    "hung_piece": "mocking",
    "missed_mate": "mocking",
    "passive_retreat": "mocking",
    "long_tank": "smug",
    "rage_premove": "mocking",
    "poisoned_candy_accepted": "predator",
    "check_delivered": "predator",
    "bm_promotion_farm": "sadistic_bm",
    "serious_mode_activated": "serious",
    "checkmate_execution": "sadistic_bm",
    "en_passant": "sadistic_bm",
    "style_mate_or_underpromotion": "sadistic_bm",
    "bongcloud_opening": "mocking",
    "queen_trap_bait": "scheming",
    "rook_sacrifice": "predator",
    "clock_disrespect": "smug",
    "blunder_or_comeback": "mocking",
    "mittens_psyop": "scheming",
}

_TRIGGER_ALIASES: dict[str, str] = {
    "blunder_punish": "blunder_200cp",
    "knight_underpromotion": "bm_promotion_farm",
    "mate_threat": "checkmate_execution",
    "en_passant_bm": "en_passant",
    "serious_mode_shark": "serious_mode_activated",
    "poisoned_candy_bait": "queen_trap_bait",
    "neutral_squeeze": "mittens_psyop",
    "positional_squeeze": "mittens_psyop",
}

_SLOT_DEFAULTS: dict[str, str] = {
    "move_san": "that move",
    "cpl_loss": "50",
    "think_sec": "1.5",
    "piece": "piece",
    "square": "the board",
    "inferred_tier": "Intermediate",
    "promo_piece": "Queen",
    "eval_pawns": "+1.0",
}


def _normalize_mood(raw_mood: Any, trigger_event: str) -> str:
    mood_str = str(raw_mood or "").strip()
    if mood_str in _BOT_MOOD_SET:
        return mood_str
    return _TRIGGER_TO_DEFAULT_MOOD.get(trigger_event, "smug")


def _clean_slot_value(key: str, raw_val: Any, target_tier: str, eval_cp: int) -> str:
    if isinstance(raw_val, float) and not math.isfinite(raw_val):
        raw_val = None

    if raw_val is None:
        if key == "inferred_tier" and target_tier in TIERS:
            return target_tier
        if key == "eval_pawns":
            clamped_cp = max(-2500, min(2500, int(eval_cp)))
            return f"{clamped_cp / 100.0:+.1f}"
        return _SLOT_DEFAULTS.get(key, "")

    if key == "cpl_loss":
        try:
            num = float(raw_val)
            if not math.isfinite(num):
                return _SLOT_DEFAULTS["cpl_loss"]
            return str(max(0, int(round(num))))
        except (TypeError, ValueError, OverflowError):
            return _SLOT_DEFAULTS["cpl_loss"]

    if key == "think_sec":
        try:
            num = float(raw_val)
            if not math.isfinite(num):
                return _SLOT_DEFAULTS["think_sec"]
            return f"{max(0.1, num):.1f}"
        except (TypeError, ValueError, OverflowError):
            return _SLOT_DEFAULTS["think_sec"]

    if key == "eval_pawns":
        if isinstance(raw_val, (int, float)):
            try:
                num = float(raw_val)
                if math.isfinite(num):
                    clamped = max(-25.0, min(25.0, num))
                    return f"{clamped:+.1f}"
            except (TypeError, ValueError, OverflowError):
                pass
        else:
            s_val = str(raw_val).strip()
            if s_val and s_val.lower() not in _NONFINITE_STRINGS:
                return s_val.replace("{", "").replace("}", "")
        clamped_cp = max(-2500, min(2500, int(eval_cp)))
        return f"{clamped_cp / 100.0:+.1f}"

    s_val = str(raw_val).strip()
    if not s_val or s_val.lower() in _NONFINITE_STRINGS:
        if key == "inferred_tier" and target_tier in TIERS:
            return target_tier
        return _SLOT_DEFAULTS.get(key, "")

    return s_val.replace("{", "").replace("}", "")


def _render_banter_text(
    template: str,
    slots: Optional[dict[str, Any]],
    target_tier: str,
    eval_cp: int,
) -> str:
    slot_map = slots or {}

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return _clean_slot_value(key, slot_map.get(key), target_tier, eval_cp)

    rendered = _SLOT_PATTERN.sub(_replace, template)
    rendered = _RAW_TAG_PATTERN.sub("", rendered)
    rendered = rendered.replace("{", "").replace("}", "")
    rendered = re.sub(r"\s{2,}", " ", rendered).strip()
    return rendered


class BanterEngine:
    """Loads verified transcript + humiliation banter lines with 40-move deduplication."""

    def __init__(
        self,
        corpus_path: Path | str = TRANSCRIPT_CORPUS_PATH,
        history_size: int = BANTER_DEDUP_WINDOW,
        humiliation_path: Optional[Path | str] = HUMILIATION_CORPUS_PATH,
    ) -> None:
        self.corpus_path: Path = Path(corpus_path)
        self.humiliation_path: Optional[Path] = (
            Path(humiliation_path) if humiliation_path is not None else None
        )
        self.history_size: int = max(1, int(history_size))
        self.lines: list[dict[str, Any]] = self._load_all_corpora(
            self.corpus_path, self.humiliation_path
        )
        self._recent_ids: deque[str] = deque(maxlen=self.history_size)
        self._lock = threading.Lock()

    def reset_history(self) -> None:
        """Clear the default sliding deduplication window."""
        with self._lock:
            self._recent_ids.clear()

    @staticmethod
    def _validate_no_icbm(entry_id: str, text: str) -> None:
        if "icbm" in text.lower() or "icbm" in entry_id.lower():
            raise ValueError(f"Illegal-move meme ('ICBM') found in {entry_id}")

    @classmethod
    def _load_corpus(cls, path: Path) -> list[dict[str, Any]]:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        raw_lines = payload.get("banter_bank", [])
        if not raw_lines:
            raise ValueError(f"Empty banter_bank in {path}")
        normalized: list[dict[str, Any]] = []
        for entry in raw_lines:
            entry_id = str(entry.get("id", ""))
            text = str(entry.get("text", ""))
            cls._validate_no_icbm(entry_id, text)
            trigger = str(entry.get("trigger_event", ""))
            item = dict(entry)
            item["mood"] = _normalize_mood(entry.get("mood"), trigger)
            item["pillar"] = str(entry.get("pillar", "") or entry.get("tone", ""))
            normalized.append(item)
        return normalized

    @classmethod
    def _load_humiliation_corpus(cls, path: Path) -> list[dict[str, Any]]:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        triggers_dict = payload.get("triggers", {})
        if not isinstance(triggers_dict, dict) or not triggers_dict:
            raise ValueError(f"Empty triggers map in {path}")
        normalized: list[dict[str, Any]] = []
        for trigger_name, entries in triggers_dict.items():
            if not isinstance(entries, list):
                continue
            default_tell = (
                "long_tank"
                if trigger_name == "long_tank"
                else ("rage_premove" if trigger_name == "rage_premove" else "any")
            )
            for entry in entries:
                entry_id = str(entry.get("id", ""))
                text = str(entry.get("text", ""))
                cls._validate_no_icbm(entry_id, text)
                mood = _normalize_mood(entry.get("mood"), str(trigger_name))
                normalized.append(
                    {
                        "id": entry_id,
                        "text": text,
                        "trigger_event": str(trigger_name),
                        "target_tier": "All",
                        "clock_tell": default_tell,
                        "tone": mood,
                        "mood": mood,
                        "pillar": str(entry.get("pillar", "")),
                        "corpus_source": "humiliation_corpus",
                    }
                )
        return normalized

    @classmethod
    def _load_all_corpora(
        cls,
        corpus_path: Path,
        humiliation_path: Optional[Path],
    ) -> list[dict[str, Any]]:
        combined: list[dict[str, Any]] = []
        seen_texts: set[str] = set()

        for entry in cls._load_corpus(corpus_path):
            key = str(entry.get("text", "")).strip().lower()
            if key and key not in seen_texts:
                seen_texts.add(key)
                combined.append(entry)

        if humiliation_path is not None and humiliation_path.exists():
            for entry in cls._load_humiliation_corpus(humiliation_path):
                key = str(entry.get("text", "")).strip().lower()
                if key and key not in seen_texts:
                    seen_texts.add(key)
                    combined.append(entry)

        return combined

    def _filter_candidates(
        self,
        trigger_event: Optional[str],
        target_tier: Optional[str],
        clock_tell: Optional[str],
    ) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for entry in self.lines:
            if trigger_event is not None and entry.get("trigger_event") != trigger_event:
                continue
            if target_tier is not None and entry.get("target_tier") != target_tier:
                continue
            if clock_tell is not None and entry.get("clock_tell") != clock_tell:
                continue
            matches.append(entry)
        return matches

    def select_banter(
        self,
        trigger_event: str,
        target_tier: str = "All",
        clock_tell: str = "any",
        rng: Optional[random.Random] = None,
        ply: int = 0,
        move_uci: str = "",
        eval_cp: int = 0,
        slots: Optional[dict[str, Any]] = None,
        recent_ids: Optional[deque[str]] = None,
    ) -> BanterEvent:
        """Select a non-repeating context-matched banter line with safe slot interpolation."""
        chooser = rng if rng is not None else random.Random()
        resolved_trigger = _TRIGGER_ALIASES.get(trigger_event, trigger_event)

        tier_chain: list[tuple[Optional[str], Optional[str], Optional[str]]] = [
            (resolved_trigger, target_tier, clock_tell),
            (resolved_trigger, target_tier, "any"),
            (resolved_trigger, "All", clock_tell),
            (resolved_trigger, "All", "any"),
            (resolved_trigger, None, None),
        ]
        if resolved_trigger != trigger_event:
            tier_chain.insert(0, (trigger_event, target_tier, clock_tell))
            tier_chain.insert(1, (trigger_event, "All", "any"))
            tier_chain.insert(2, (trigger_event, None, None))
        for fallback_trig in _GENERIC_FALLBACK_TRIGGERS:
            if fallback_trig in (trigger_event, resolved_trigger):
                continue
            tier_chain.extend(
                [
                    (fallback_trig, target_tier, clock_tell),
                    (fallback_trig, "All", "any"),
                    (fallback_trig, None, None),
                ]
            )
        tier_chain.extend(
            [
                (None, target_tier, clock_tell),
                (None, "All", "any"),
                (None, None, None),
            ]
        )

        def _pick_with_history(history: deque[str]) -> dict[str, Any]:
            # Pass 1: strictly require fresh lines not in sliding window (0 repeats across 40 moves)
            for trig, tier, tell in tier_chain:
                candidates = self._filter_candidates(trig, tier, tell)
                if not candidates:
                    continue
                fresh = [c for c in candidates if c.get("id") not in history]
                if fresh:
                    chosen_entry = chooser.choice(fresh)
                    line_id = str(chosen_entry.get("id", ""))
                    if line_id:
                        history.append(line_id)
                    return chosen_entry

            # Pass 2: only reached if sliding window exceeds entire corpus size
            for trig, tier, tell in tier_chain:
                candidates = self._filter_candidates(trig, tier, tell)
                if candidates:
                    chosen_entry = chooser.choice(candidates)
                    line_id = str(chosen_entry.get("id", ""))
                    if line_id:
                        history.append(line_id)
                    return chosen_entry

            return self.lines[0]

        if recent_ids is not None:
            chosen = _pick_with_history(recent_ids)
        else:
            with self._lock:
                chosen = _pick_with_history(self._recent_ids)

        line_id = str(chosen.get("id", ""))
        chosen_trigger = str(chosen.get("trigger_event", resolved_trigger))
        chosen_mood = _normalize_mood(chosen.get("mood"), chosen_trigger)
        chosen_pillar = str(chosen.get("pillar", "") or chosen.get("tone", ""))

        rendered_text = _render_banter_text(
            template=str(chosen.get("text", "")),
            slots=slots,
            target_tier=target_tier,
            eval_cp=eval_cp,
        )
        if not rendered_text:
            rendered_text = "Interesting choice. Let's see how you defend this."

        return BanterEvent(
            ply=ply,
            trigger_tag=chosen_trigger,
            clock_tell=str(chosen.get("clock_tell", clock_tell)),
            tier_estimate=target_tier,
            text=rendered_text,
            move_uci=move_uci,
            eval_cp=eval_cp,
            metadata={
                "id": line_id,
                "tone": chosen.get("tone", ""),
                "corpus_source": chosen.get("corpus_source", ""),
            },
            mood=chosen_mood,
            pillar=chosen_pillar,
        )
