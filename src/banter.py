"""Psychological banter selection engine backed by data/transcript_corpus.json."""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path
from typing import Any, Optional

from src.config import TRANSCRIPT_CORPUS_PATH
from src.types import BanterEvent


class BanterEngine:
    """Loads verified banter lines and selects non-repeating context-matched quips."""

    def __init__(
        self,
        corpus_path: Path | str = TRANSCRIPT_CORPUS_PATH,
        history_size: int = 12,
    ) -> None:
        self.corpus_path: Path = Path(corpus_path)
        self.lines: list[dict[str, Any]] = self._load_corpus(self.corpus_path)
        self._recent_ids: deque[str] = deque(maxlen=history_size)

    @staticmethod
    def _load_corpus(path: Path) -> list[dict[str, Any]]:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        raw_lines = payload.get("banter_bank", [])
        if not raw_lines:
            raise ValueError(f"Empty banter_bank in {path}")
        for entry in raw_lines:
            text_lower = str(entry.get("text", "")).lower()
            id_lower = str(entry.get("id", "")).lower()
            if "icbm" in text_lower or "icbm" in id_lower:
                raise ValueError(f"Illegal-move meme ('ICBM') found in {entry.get('id')}")
        return list(raw_lines)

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
    ) -> BanterEvent:
        """Select a banter line with graceful fallback and recent-ID deduplication."""
        chooser = rng if rng is not None else random.Random()

        fallback_tiers = [
            (trigger_event, target_tier, clock_tell),
            (trigger_event, target_tier, "any"),
            (trigger_event, "All", clock_tell),
            (trigger_event, "All", "any"),
            (trigger_event, None, None),
            (None, target_tier, clock_tell),
            (None, "All", "any"),
            (None, None, None),
        ]

        pool: list[dict[str, Any]] = []
        for trig, tier, tell in fallback_tiers:
            candidates = self._filter_candidates(trig, tier, tell)
            if not candidates:
                continue
            fresh = [c for c in candidates if c.get("id") not in self._recent_ids]
            pool = fresh if fresh else candidates
            if pool:
                break

        chosen = chooser.choice(pool)
        line_id = str(chosen.get("id", ""))
        if line_id:
            self._recent_ids.append(line_id)

        return BanterEvent(
            ply=ply,
            trigger_tag=str(chosen.get("trigger_event", trigger_event)),
            clock_tell=str(chosen.get("clock_tell", clock_tell)),
            tier_estimate=target_tier,
            text=str(chosen.get("text", "")),
            move_uci=move_uci,
            eval_cp=eval_cp,
            metadata={
                "id": line_id,
                "tone": chosen.get("tone", ""),
                "corpus_source": chosen.get("corpus_source", ""),
            },
        )
