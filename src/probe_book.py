"""Diagnostic opening probes and tier-stratified FIDE-legal gambit book."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import chess

from src.config import (
    ACTIVE_PROBES,
    PROBE_RESPONSE_LIKELIHOOD,
    TIERS,
)
from src.types import BayesianState


@dataclass(frozen=True)
class ProbeLine:
    """A single FIDE-legal opening or diagnostic probe line."""

    probe_id: str
    line_name: str
    moves: tuple[str, ...]
    target_tiers: tuple[str, ...]
    banter_trigger: str
    max_shark_prob: float = 1.0
    requires_bongcloud_flag: bool = False


# >= 20 distinct FIDE-legal lines for White and Black (moves 1-6), grounded in
# data/elo_tilt_stats.json and data/transcript_corpus.json. Zero illegal memes.
DEFAULT_PROBE_LINES: tuple[ProbeLine, ...] = (
    # --- White Active Diagnostic Probes & Sound/Venomous Gambits ---
    ProbeLine(
        probe_id="vienna_gambit",
        line_name="Vienna Gambit",
        moves=("e2e4", "e7e5", "b1c3", "g8f6", "f2f4"),
        target_tiers=("Beginner", "Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="vienna_gambit_nc6",
        line_name="Vienna Gambit vs Nc6",
        moves=("e2e4", "e7e5", "b1c3", "b8c6", "f2f4"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="fried_liver",
        line_name="Fried Liver Probe",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5"),
        target_tiers=("Beginner", "Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="scotch_gambit",
        line_name="Scotch Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f1c4"),
        target_tiers=("Beginner", "Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="smith_morra",
        line_name="Smith-Morra Gambit",
        moves=("e2e4", "c7c5", "d2d4", "c5d4", "c2c3"),
        target_tiers=("Beginner", "Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="wayward_queen",
        line_name="Wayward Queen Probe",
        moves=("e2e4", "e7e5", "d1h5"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="mittens_psyop",
        max_shark_prob=0.25,
    ),
    ProbeLine(
        probe_id="scholars_mate_setup",
        line_name="Scholar's Mate Hope-Chess Check",
        moves=("e2e4", "e7e5", "f1c4", "b8c6", "d1h5"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="mittens_psyop",
        max_shark_prob=0.25,
    ),
    ProbeLine(
        probe_id="ruy_lopez_mainline",
        line_name="Ruy Lopez Mainline",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
    ),
    ProbeLine(
        probe_id="open_sicilian_mainline",
        line_name="Open Sicilian Mainline",
        moves=("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
    ),
    ProbeLine(
        probe_id="french_advance_ep_setup",
        line_name="French Advance En Passant Setup",
        moves=("e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5", "c2c3"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="en_passant",
    ),
    ProbeLine(
        probe_id="caro_kann_smothered",
        line_name="Caro-Kann Smothered Mate Setup",
        moves=("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "b8d7", "d1e2"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="style_mate_or_underpromotion",
    ),
    ProbeLine(
        probe_id="kings_gambit",
        line_name="King's Gambit",
        moves=("e2e4", "e7e5", "f2f4", "e5f4", "g1f3"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="evans_gambit",
        line_name="Evans Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4"),
        target_tiers=("Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="queens_gambit_white",
        line_name="Queen's Gambit Mainline",
        moves=("d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
    ),
    ProbeLine(
        probe_id="bongcloud_beginner",
        line_name="Bongcloud Attack",
        moves=("e2e4", "e7e5", "e1e2"),
        target_tiers=("Beginner",),
        banter_trigger="bongcloud_opening",
        max_shark_prob=0.15,
        requires_bongcloud_flag=True,
    ),
    # --- Black Traps, Gambits & Sound Mainlines ---
    ProbeLine(
        probe_id="stafford_gambit",
        line_name="Stafford Gambit",
        moves=("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6", "d7c6"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="queen_trap_bait",
    ),
    ProbeLine(
        probe_id="rousseau_gambit",
        line_name="Rousseau Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f7f5"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="queen_trap_bait",
        max_shark_prob=0.35,
    ),
    ProbeLine(
        probe_id="blackburne_shilling",
        line_name="Blackburne Shilling Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "c6d4"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="queen_trap_bait",
        max_shark_prob=0.35,
    ),
    ProbeLine(
        probe_id="englund_trap",
        line_name="Englund Gambit Queen Trap",
        moves=("d2d4", "e7e5", "d4e5", "b8c6", "g1f3", "d8e7"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="queen_trap_bait",
        max_shark_prob=0.25,
    ),
    ProbeLine(
        probe_id="sicilian_najdorf_black",
        line_name="Sicilian Najdorf Mainline",
        moves=("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
    ),
    ProbeLine(
        probe_id="caro_kann_classical_black",
        line_name="Caro-Kann Classical Mainline",
        moves=("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
    ),
    ProbeLine(
        probe_id="qgd_black",
        line_name="Queen's Gambit Declined",
        moves=("d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
    ),
    ProbeLine(
        probe_id="nimzo_indian_black",
        line_name="Nimzo-Indian Defense",
        moves=("d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
    ),
    ProbeLine(
        probe_id="dutch_staunton_counter",
        line_name="Dutch Defense Counter",
        moves=("d2d4", "f7f5", "e2e4", "f5e4", "b1c3", "g8f6"),
        target_tiers=("Intermediate", "Club"),
        banter_trigger="queen_trap_bait",
    ),
)

# Trap-fall moves vs sidelines for the 5 active diagnostic probes in config.py
_PROBE_TRAP_REPLIES: dict[str, set[str]] = {
    "vienna_gambit": {"e5f4", "f6e4"},
    "fried_liver": {"f8c5", "f6e4"},
    "scotch_gambit": {"d4c3", "d7d6"},
    "smith_morra": {"e7e5", "b8c6"},
    "wayward_queen": {"g7g6", "f7f6"},
}


def _extract_tier_and_shark(
    belief: Sequence[float] | BayesianState | None,
) -> tuple[str, float]:
    """Extract MAP tier name and P(Shark) from belief."""
    if belief is None:
        return "Intermediate", 0.25
    if isinstance(belief, BayesianState):
        return belief.map_tier, belief.shark_prob
    probs = list(belief)
    if len(probs) != 4:
        return "Intermediate", 0.25
    idx = max(range(4), key=lambda i: float(probs[i]))
    return TIERS[idx], float(probs[3])


class ProbeBook:
    """Tier-stratified FIDE-legal opening & diagnostic probe book."""

    def __init__(
        self,
        lines: Sequence[ProbeLine] = DEFAULT_PROBE_LINES,
        allow_bongcloud_opening: bool = False,
    ) -> None:
        self.lines: tuple[ProbeLine, ...] = tuple(lines)
        self.allow_bongcloud_opening: bool = bool(allow_bongcloud_opening)
        self._position_index: dict[str, list[tuple[ProbeLine, str]]] = {}
        self._active_probe_index: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._build_indices()

    def _build_indices(self) -> None:
        for line in self.lines:
            if "icbm" in line.probe_id.lower() or "icbm" in line.line_name.lower():
                raise ValueError(f"Illegal-move meme banned: {line.probe_id}")
            board = chess.Board()
            for uci in line.moves:
                epd = board.epd()
                self._position_index.setdefault(epd, []).append((line, uci))
                board.push_uci(uci)

        for probe_id, spec in ACTIVE_PROBES.items():
            board = chess.Board()
            for uci in spec["prefix"]:  # type: ignore[union-attr]
                board.push_uci(uci)
            board.push_uci(str(spec["move"]))
            refutations = tuple(str(r) for r in spec["refutations"])  # type: ignore[union-attr]
            self._active_probe_index[board.epd()] = (probe_id, refutations)

    def verify_all_lines(self) -> dict[str, int]:
        """Replay every line from chess.Board() via push_uci(); raise on any violation."""
        total_plies = 0
        passed = 0
        for line in self.lines:
            if "icbm" in line.probe_id.lower() or "icbm" in line.line_name.lower():
                raise ValueError(f"Illegal-move meme banned: {line.probe_id}")
            board = chess.Board()
            for uci in line.moves:
                board.push_uci(uci)
                total_plies += 1
            passed += 1
        return {
            "total_lines": len(self.lines),
            "total_plies": total_plies,
            "passed": passed,
            "failed": 0,
        }

    def is_in_book(self, board: chess.Board) -> bool:
        """Return True iff at least one legal book continuation exists from board."""
        entries = self._position_index.get(board.epd(), [])
        for _, uci in entries:
            try:
                if chess.Move.from_uci(uci) in board.legal_moves:
                    return True
            except ValueError:
                continue
        return False

    def lookup(
        self,
        board: chess.Board,
        belief: Sequence[float] | BayesianState | None = None,
        serious_mode: bool = False,
        eval_cp: Optional[float] = None,
    ) -> Optional[dict[str, object]]:
        """Return a legal tier-appropriate book/probe move or None if serious/out-of-book."""
        if serious_mode:
            return None

        entries = self._position_index.get(board.epd(), [])
        if not entries:
            return None

        map_tier, shark_prob = _extract_tier_and_shark(belief)
        eligible: list[tuple[int, ProbeLine, str]] = []

        for line, uci in entries:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                continue
            if move not in board.legal_moves:
                continue
            if shark_prob > line.max_shark_prob:
                continue
            if line.requires_bongcloud_flag:
                if not self.allow_bongcloud_opening:
                    continue
                if map_tier != "Beginner" or shark_prob >= 0.15:
                    continue
                if eval_cp is not None and eval_cp < -50.0:
                    continue

            tier_match = 1 if map_tier in line.target_tiers else 0
            # Prefer active diagnostic probes & exact tier matches
            is_active_probe = 1 if line.probe_id in ACTIVE_PROBES else 0
            score = tier_match * 2 + is_active_probe
            eligible.append((score, line, uci))

        if not eligible:
            return None

        eligible.sort(key=lambda item: item[0], reverse=True)
        _, chosen_line, chosen_uci = eligible[0]
        return {
            "uci": chosen_uci,
            "line_name": chosen_line.line_name,
            "target_tiers": list(chosen_line.target_tiers),
            "probe_id": chosen_line.probe_id,
            "banter_trigger": chosen_line.banter_trigger,
        }

    def get_probe_likelihood(
        self,
        move_uci: str,
        board_before: chess.Board,
    ) -> Optional[tuple[float, float, float, float]]:
        """Return 4-tier empirical likelihoods for an opponent's reply to an active probe."""
        probe_info = self._active_probe_index.get(board_before.epd())
        if probe_info is None:
            return None

        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            return None
        if move not in board_before.legal_moves:
            return None

        probe_id, refutations = probe_info
        if move_uci in refutations:
            return PROBE_RESPONSE_LIKELIHOOD["Refute"]
        if move_uci in _PROBE_TRAP_REPLIES.get(probe_id, set()):
            return PROBE_RESPONSE_LIKELIHOOD["FallIntoTrap"]
        return PROBE_RESPONSE_LIKELIHOOD["Sideline"]
