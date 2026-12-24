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
_RAW_TAG_PATTERN = re.compile(
    r"(?:\b(?:STYLE|TELL|TRIGGER)[_:][A-Za-z0-9_]*|\b(?:shark_lock|serious_mode|clock_tell|centipawns?)\b)",
    re.IGNORECASE,
)
_ILLEGAL_MEME_PATTERN = re.compile(
    r"\b(?:icbm|knook|il\s+vaticano|vaticano|siberian\s+swipe|omnipotent|brick(?:ed|ing|s)?)\b",
    re.IGNORECASE,
)
_ABUSE_GUARDRAIL_PATTERN = re.compile(
    r"\b(?:"
    r"fuck\w*|shit\w*|bitch\w*|cunt\w*|asshole\w*|motherfuck\w*|bastard\w*|"
    r"retard\w*|faggot\w*|fag|nigger\w*|nigga\w*|kike\w*|chink\w*|spic\w*|tranny\w*|dyke\w*|"
    r"kill\s+yourself|kys|commit\s+suicide|suicide|hang\s+yourself|end\s+your\s+life|self[- ]?harm"
    r")\b",
    re.IGNORECASE,
)
_BANNED_LIVE_SLOTS: frozenset[str] = frozenset({"cpl_loss", "eval_pawns", "inferred_tier"})
_BANNED_SLOT_PATTERN = re.compile(r"\{(?:cpl_loss|eval_pawns|inferred_tier)\}")
_POV_SLIP_PATTERN = re.compile(
    r"\byour\s+opponent(?:'s|\s+(?:is|was|has|had|can|will))\b",
    re.IGNORECASE,
)
_BOT_YOUR_PIECE_PATTERN = re.compile(r"\byour\s+\{piece\}", re.IGNORECASE)

_NONFINITE_STRINGS: frozenset[str] = frozenset(
    {"none", "nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}
)

_BOT_ACTION_TRIGGERS: frozenset[str] = frozenset(
    {
        "bm_promotion_farm",
        "underpromotion_bm",
        "multi_queen_bm",
        "check_delivered",
        "checkmate_execution",
        "serious_mode_activated",
        "en_passant",
        "style_mate_or_underpromotion",
        "rook_sacrifice",
        "queen_trap_bait",
        "bongcloud_opening",
    }
)

_HIGH_PRIORITY_TRIGGERS: frozenset[str] = frozenset(
    {
        "checkmate_execution",
        "bm_promotion_farm",
        "underpromotion_bm",
        "multi_queen_bm",
        "missed_mate",
        "hung_piece",
        "blunder_200cp",
        "serious_mode_activated",
        "resignation",
        "en_passant",
        "poisoned_candy_accepted",
        "opening_blunder",
        "rage_premove",
        "long_tank",
        "clock_panic",
    }
)

_GENERIC_FALLBACK_TRIGGERS: tuple[str, ...] = (
    "quiet_move_taunt",
    "inaccuracy_20cp",
    "passive_retreat",
)

_SHARP_ZERO_SLOT_FALLBACKS: tuple[str, ...] = (
    "Bold click. Awful move.",
    "All 64 squares and you picked that.",
    "I'd ask what the plan is, but we both know there isn't one.",
    "Your pieces look as confused as you are.",
)

_TRIGGER_TO_DEFAULT_MOOD: dict[str, str] = {
    "opening_shame": "smug",
    "opening_blunder": "mocking",
    "inaccuracy_20cp": "smug",
    "mistake_80cp": "mocking",
    "blunder_200cp": "mocking",
    "hung_piece": "mocking",
    "missed_mate": "sadistic_bm",
    "passive_retreat": "mocking",
    "long_tank": "smug",
    "rage_premove": "mocking",
    "clock_panic": "predator",
    "poisoned_candy_accepted": "scheming",
    "check_delivered": "predator",
    "bm_promotion_farm": "sadistic_bm",
    "underpromotion_bm": "sadistic_bm",
    "multi_queen_bm": "sadistic_bm",
    "serious_mode_activated": "serious",
    "checkmate_execution": "sadistic_bm",
    "resignation": "sadistic_bm",
    "quiet_move_taunt": "scheming",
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
    "knight_underpromotion": "underpromotion_bm",
    "mate_threat": "check_delivered",
    "en_passant_bm": "en_passant",
    "serious_mode_shark": "serious_mode_activated",
    "poisoned_candy_bait": "queen_trap_bait",
    "neutral_squeeze": "quiet_move_taunt",
    "positional_squeeze": "quiet_move_taunt",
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

_PLACEHOLDER_DEFAULTS: dict[str, frozenset[str]] = {
    "move_san": frozenset({"that move"}),
    "piece": frozenset({"piece"}),
    "square": frozenset({"the board"}),
}


def _normalize_mood(raw_mood: Any, trigger_event: str) -> str:
    mood_str = str(raw_mood or "").strip()
    if mood_str in _BOT_MOOD_SET:
        return mood_str
    return _TRIGGER_TO_DEFAULT_MOOD.get(trigger_event, "smug")


def _is_slot_present(key: str, slot_map: dict[str, Any]) -> bool:
    """Return True iff *key* has a genuine, finite, non-placeholder value in *slot_map*."""
    if key in _BANNED_LIVE_SLOTS:
        return False
    if key not in slot_map:
        return False
    raw_val = slot_map.get(key)
    if raw_val is None:
        return False
    if isinstance(raw_val, float) and not math.isfinite(raw_val):
        return False
    if key == "think_sec":
        try:
            num = float(raw_val)
            return math.isfinite(num) and num > 0.0
        except (TypeError, ValueError, OverflowError):
            return False
    s_val = str(raw_val).strip()
    if not s_val or s_val.lower() in _NONFINITE_STRINGS:
        return False
    s_clean = _RAW_TAG_PATTERN.sub("", s_val).replace("{", "").replace("}", "").strip()
    if not s_clean or s_clean.lower() in _NONFINITE_STRINGS:
        return False
    if s_clean.lower() in _PLACEHOLDER_DEFAULTS.get(key, frozenset()):
        return False
    return True


def _template_slots_satisfied(template: str, slot_map: dict[str, Any]) -> bool:
    """Ensure templates requiring contextual slots are skipped when those slots are missing."""
    tokens = _SLOT_PATTERN.findall(template)
    if not tokens:
        return True
    for key in tokens:
        if not _is_slot_present(key, slot_map):
            return False
    return True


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
        try:
            num = float(raw_val)
            if math.isfinite(num):
                clamped = max(-25.0, min(25.0, num))
                return f"{clamped:+.1f}"
        except (TypeError, ValueError, OverflowError):
            pass
        clamped_cp = max(-2500, min(2500, int(eval_cp)))
        return f"{clamped_cp / 100.0:+.1f}"

    s_val = str(raw_val).strip()
    s_val = _RAW_TAG_PATTERN.sub("", s_val).replace("{", "").replace("}", "").strip()
    if not s_val or s_val.lower() in _NONFINITE_STRINGS:
        if key == "inferred_tier" and target_tier in TIERS:
            return target_tier
        return _SLOT_DEFAULTS.get(key, "")

    return s_val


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
    def _validate_guardrails(entry_id: str, text: str, trigger_event: str = "") -> None:
        if "icbm" in entry_id.lower() or _ILLEGAL_MEME_PATTERN.search(text):
            raise ValueError(f"Illegal-move meme or banned term found in {entry_id}: {text!r}")
        if _ABUSE_GUARDRAIL_PATTERN.search(text):
            raise ValueError(f"Abuse/profanity/self-harm guardrail violation in {entry_id}")
        if _BANNED_SLOT_PATTERN.search(text):
            raise ValueError(f"Fog-of-War banned slot found in live template {entry_id}: {text!r}")
        if _RAW_TAG_PATTERN.search(text):
            raise ValueError(f"Internal tag or centipawn leak found in {entry_id}: {text!r}")
        if _POV_SLIP_PATTERN.search(text):
            raise ValueError(f"3rd-person POV leak found in {entry_id}: {text!r}")
        if trigger_event in _BOT_ACTION_TRIGGERS and _BOT_YOUR_PIECE_PATTERN.search(text):
            raise ValueError(
                f"Slot-owner inversion ('your {{piece}}') in bot trigger {trigger_event} ({entry_id})"
            )

    @classmethod
    def _validate_no_icbm(cls, entry_id: str, text: str) -> None:
        cls._validate_guardrails(entry_id, text)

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
            trigger = str(entry.get("trigger_event", ""))
            cls._validate_guardrails(entry_id, text, trigger)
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
                cls._validate_guardrails(entry_id, text, str(trigger_name))
                mood = _normalize_mood(entry.get("mood"), str(trigger_name))
                normalized.append(
                    {
                        "id": entry_id,
                        "text": text,
                        "trigger_event": str(trigger_name),
                        "target_tier": "All",
                        "clock_tell": str(entry.get("clock_tell", default_tell) or default_tell),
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
        slot_map = slots or {}
        req_tell = str(clock_tell or "any").strip() or "any"
        resolved_trigger = _TRIGGER_ALIASES.get(trigger_event, trigger_event)
        is_high_priority = (
            trigger_event in _HIGH_PRIORITY_TRIGGERS
            or resolved_trigger in _HIGH_PRIORITY_TRIGGERS
        )

        def _tells_for_trigger(trig: Optional[str]) -> list[str]:
            if req_tell != "any":
                return [req_tell, "any"]
            tells = ["any"]
            if trig in ("rage_premove", "long_tank"):
                tells.append(trig)
            return tells

        def _build_trig_chain(trig: str) -> list[tuple[Optional[str], Optional[str], str]]:
            tells = _tells_for_trigger(trig)
            tiers: list[Optional[str]] = []
            if target_tier and target_tier != "All":
                tiers.append(target_tier)
            tiers.append("All")
            tiers.append(None)
            chain: list[tuple[Optional[str], Optional[str], str]] = []
            for tier in tiers:
                for tell in tells:
                    chain.append((trig, tier, tell))
            return chain

        primary_chain: list[tuple[Optional[str], Optional[str], str]] = []
        if resolved_trigger != trigger_event:
            primary_chain.extend(_build_trig_chain(trigger_event))
        primary_chain.extend(_build_trig_chain(resolved_trigger))

        fallback_chain: list[tuple[Optional[str], Optional[str], str]] = []
        for fb_trig in _GENERIC_FALLBACK_TRIGGERS:
            if fb_trig in (trigger_event, resolved_trigger):
                continue
            fallback_chain.extend(_build_trig_chain(fb_trig))
        fallback_tells = [req_tell, "any"] if req_tell != "any" else ["any"]
        for tell in fallback_tells:
            if target_tier and target_tier != "All":
                fallback_chain.append((None, target_tier, tell))
            fallback_chain.append((None, "All", tell))
            fallback_chain.append((None, None, tell))

        def _slot_ok(entry: dict[str, Any]) -> bool:
            return _template_slots_satisfied(str(entry.get("text", "")), slot_map)

        def _collect_unique(
            chain: list[tuple[Optional[str], Optional[str], str]],
            require_slots: bool,
        ) -> list[dict[str, Any]]:
            seen_ids: set[str] = set()
            collected: list[dict[str, Any]] = []
            for trig, tier, tell in chain:
                for cand in self._filter_candidates(trig, tier, tell):
                    if require_slots and not _slot_ok(cand):
                        continue
                    cid = str(cand.get("id", ""))
                    if cid and cid in seen_ids:
                        continue
                    if cid:
                        seen_ids.add(cid)
                    collected.append(cand)
            return collected

        def _pick_lru(candidates: list[dict[str, Any]], history: deque[str]) -> dict[str, Any]:
            last_pos: dict[str, int] = {}
            for idx, hid in enumerate(history):
                last_pos[hid] = idx
            min_pos = min(last_pos.get(str(c.get("id", "")), -1) for c in candidates)
            oldest = [c for c in candidates if last_pos.get(str(c.get("id", "")), -1) == min_pos]
            return chooser.choice(oldest)

        def _record(entry: dict[str, Any], history: deque[str]) -> dict[str, Any]:
            line_id = str(entry.get("id", ""))
            if line_id:
                history.append(line_id)
            return entry

        def _pick_fresh_from_chain(
            chain: list[tuple[Optional[str], Optional[str], str]],
            history: deque[str],
            require_slots: bool,
        ) -> Optional[dict[str, Any]]:
            for trig, tier, tell in chain:
                candidates = self._filter_candidates(trig, tier, tell)
                if not candidates:
                    continue
                fresh = [
                    c
                    for c in candidates
                    if c.get("id") not in history and (not require_slots or _slot_ok(c))
                ]
                if fresh:
                    return _record(chooser.choice(fresh), history)
            return None

        def _pick_with_history(history: deque[str]) -> dict[str, Any]:
            if is_high_priority:
                # High-priority triggers NEVER leak into unrelated generic fallback triggers:
                # prefer fresh slot-satisfied lines, then same-trigger LRU.
                pick = _pick_fresh_from_chain(primary_chain, history, require_slots=True)
                if pick is not None:
                    return pick
                same_trig_pool = _collect_unique(primary_chain, require_slots=True)
                if same_trig_pool:
                    return _record(_pick_lru(same_trig_pool, history), history)
                pick = _pick_fresh_from_chain(primary_chain, history, require_slots=False)
                if pick is not None:
                    return pick
                same_trig_any = _collect_unique(primary_chain, require_slots=False)
                if same_trig_any:
                    return _record(_pick_lru(same_trig_any, history), history)

            full_chain = primary_chain + fallback_chain
            pick = _pick_fresh_from_chain(full_chain, history, require_slots=True)
            if pick is not None:
                return pick

            for pool_chain in (primary_chain, fallback_chain):
                pool = _collect_unique(pool_chain, require_slots=True)
                if pool:
                    return _record(_pick_lru(pool, history), history)

            pick = _pick_fresh_from_chain(full_chain, history, require_slots=False)
            if pick is not None:
                return pick

            any_pool = _collect_unique(full_chain, require_slots=False)
            if any_pool:
                return _record(_pick_lru(any_pool, history), history)

            return self.lines[0]

        target_history = recent_ids if recent_ids is not None else self._recent_ids
        with self._lock:
            chosen = _pick_with_history(target_history)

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
            rendered_text = chooser.choice(_SHARP_ZERO_SLOT_FALLBACKS)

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
