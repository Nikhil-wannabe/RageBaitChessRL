"""Diagnostic opening probes and tier-stratified FIDE-legal gambit book."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Optional, Sequence

import chess

from src.config import (
    ACTIVE_PROBES,
    PROBE_REFUTE_MAX_CP,
    PROBE_RESPONSE_LIKELIHOOD,
    PROBE_SIDELINE_MAX_CP,
    TIERS,
)
from src.types import BayesianState

_BANNED_MEME_SUBSTRINGS: tuple[str, ...] = (
    "icbm",
    "knook",
    "vaticano",
    "siberian swipe",
    "omnipotent",
    "brick",
)


@dataclass(frozen=True)
class ProbeLine:
    """A single FIDE-legal opening or diagnostic probe line owned by ``side``."""

    probe_id: str
    line_name: str
    moves: tuple[str, ...]
    target_tiers: tuple[str, ...]
    banter_trigger: str
    side: chess.Color = chess.WHITE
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
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="vienna_gambit_nc6",
        line_name="Vienna Gambit vs Nc6",
        moves=("e2e4", "e7e5", "b1c3", "b8c6", "f2f4"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="queen_trap_bait",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="fried_liver",
        line_name="Fried Liver Probe",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5"),
        target_tiers=("Beginner", "Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="scotch_gambit",
        line_name="Scotch Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f1c4"),
        target_tiers=("Beginner", "Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="smith_morra",
        line_name="Smith-Morra Gambit",
        moves=("e2e4", "c7c5", "d2d4", "c5d4", "c2c3"),
        target_tiers=("Beginner", "Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="wayward_queen",
        line_name="Wayward Queen Probe",
        moves=("e2e4", "e7e5", "d1h5"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="mittens_psyop",
        side=chess.WHITE,
        max_shark_prob=0.25,
    ),
    ProbeLine(
        probe_id="scholars_mate_setup",
        line_name="Scholar's Mate Hope-Chess Check",
        moves=("e2e4", "e7e5", "f1c4", "b8c6", "d1h5"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="mittens_psyop",
        side=chess.WHITE,
        max_shark_prob=0.25,
    ),
    ProbeLine(
        probe_id="ruy_lopez_mainline",
        line_name="Ruy Lopez Mainline",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="open_sicilian_mainline",
        line_name="Open Sicilian Mainline",
        moves=("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="french_advance_ep_setup",
        line_name="French Advance En Passant Setup",
        moves=("e2e4", "e7e6", "d2d4", "d7d5", "e4e5", "c7c5", "c2c3"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="en_passant",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="caro_kann_smothered",
        line_name="Caro-Kann Smothered Mate Setup",
        moves=("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "b8d7", "d1e2"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="style_mate_or_underpromotion",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="kings_gambit",
        line_name="King's Gambit",
        moves=("e2e4", "e7e5", "f2f4", "e5f4", "g1f3"),
        target_tiers=("Beginner", "Intermediate", "Club"),
        banter_trigger="queen_trap_bait",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="evans_gambit",
        line_name="Evans Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4"),
        target_tiers=("Intermediate", "Club", "Shark"),
        banter_trigger="queen_trap_bait",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="queens_gambit_white",
        line_name="Queen's Gambit Mainline",
        moves=("d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
        side=chess.WHITE,
    ),
    ProbeLine(
        probe_id="bongcloud_beginner",
        line_name="Bongcloud Attack",
        moves=("e2e4", "e7e5", "e1e2"),
        target_tiers=("Beginner",),
        banter_trigger="bongcloud_opening",
        side=chess.WHITE,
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
        side=chess.BLACK,
    ),
    ProbeLine(
        probe_id="rousseau_gambit",
        line_name="Rousseau Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f7f5"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="queen_trap_bait",
        side=chess.BLACK,
        max_shark_prob=0.35,
    ),
    ProbeLine(
        probe_id="blackburne_shilling",
        line_name="Blackburne Shilling Gambit",
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "c6d4"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="queen_trap_bait",
        side=chess.BLACK,
        max_shark_prob=0.35,
    ),
    ProbeLine(
        probe_id="englund_trap",
        line_name="Englund Gambit Queen Trap",
        moves=("d2d4", "e7e5", "d4e5", "b8c6", "g1f3", "d8e7"),
        target_tiers=("Beginner", "Intermediate"),
        banter_trigger="queen_trap_bait",
        side=chess.BLACK,
        max_shark_prob=0.25,
    ),
    ProbeLine(
        probe_id="sicilian_najdorf_black",
        line_name="Sicilian Najdorf Mainline",
        moves=("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
        side=chess.BLACK,
    ),
    ProbeLine(
        probe_id="caro_kann_classical_black",
        line_name="Caro-Kann Classical Mainline",
        moves=("e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
        side=chess.BLACK,
    ),
    ProbeLine(
        probe_id="qgd_black",
        line_name="Queen's Gambit Declined",
        moves=("d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
        side=chess.BLACK,
    ),
    ProbeLine(
        probe_id="nimzo_indian_black",
        line_name="Nimzo-Indian Defense",
        moves=("d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"),
        target_tiers=("Club", "Shark"),
        banter_trigger="mittens_psyop",
        side=chess.BLACK,
    ),
    ProbeLine(
        probe_id="dutch_staunton_counter",
        line_name="Dutch Defense Counter",
        moves=("d2d4", "f7f5", "e2e4", "f5e4", "b1c3", "g8f6"),
        target_tiers=("Intermediate", "Club"),
        banter_trigger="queen_trap_bait",
        side=chess.BLACK,
    ),
)

# Strictly legal FIDE losing/dubious trap replies for the 5 active diagnostic probes (T-017)
_PROBE_TRAP_REPLIES: dict[str, set[str]] = {
    "vienna_gambit": {"e5f4", "f6e4"},
    "fried_liver": {"f6e4", "h7h6"},
    "scotch_gambit": {"d7d6", "d8e7"},
    "smith_morra": {"e7e5", "d4d3"},
    "wayward_queen": {"g7g6", "g8f6"},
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

    def _validate_line_name(self, line: ProbeLine) -> None:
        low_id = line.probe_id.lower()
        low_name = line.line_name.lower()
        for banned in _BANNED_MEME_SUBSTRINGS:
            if banned in low_id or banned in low_name:
                raise ValueError(f"Illegal-move meme banned ({banned!r}): {line.probe_id}")

    def _build_indices(self) -> None:
        for line in self.lines:
            self._validate_line_name(line)
            board = chess.Board()
            for uci in line.moves:
                if board.turn == line.side:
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
        """Replay every line and active probe refutation/trap via push_uci(); raise on any violation."""
        total_plies = 0
        passed = 0
        for line in self.lines:
            self._validate_line_name(line)
            board = chess.Board()
            indexed_for_side = 0
            for uci in line.moves:
                if board.turn == line.side:
                    indexed_for_side += 1
                board.push_uci(uci)
                total_plies += 1
            if indexed_for_side == 0:
                raise ValueError(f"ProbeLine {line.probe_id} has zero moves for side {line.side}")
            passed += 1

        # Verify all active probe prefixes, moves, refutations, and trap replies are 100% legal FIDE
        for probe_id, spec in ACTIVE_PROBES.items():
            board = chess.Board()
            for uci in spec["prefix"]:  # type: ignore[union-attr]
                board.push_uci(uci)
            board.push_uci(str(spec["move"]))
            refutations = tuple(str(r) for r in spec["refutations"])  # type: ignore[union-attr]
            for ref_uci in refutations:
                mv = chess.Move.from_uci(ref_uci)
                if mv not in board.legal_moves:
                    raise ValueError(
                        f"Illegal refutation {ref_uci!r} for active probe {probe_id!r} at {board.fen()}"
                    )
            for trap_uci in _PROBE_TRAP_REPLIES.get(probe_id, set()):
                mv = chess.Move.from_uci(trap_uci)
                if mv not in board.legal_moves:
                    raise ValueError(
                        f"Illegal trap reply {trap_uci!r} for active probe {probe_id!r} at {board.fen()}"
                    )
                if trap_uci in refutations:
                    raise ValueError(
                        f"Trap reply {trap_uci!r} collides with refutation in probe {probe_id!r}"
                    )

        return {
            "total_lines": len(self.lines),
            "total_plies": total_plies,
            "passed": passed,
            "failed": 0,
        }

    def is_in_book(self, board: chess.Board) -> bool:
        """Return True iff at least one legal side-owned book continuation exists from board."""
        entries = self._position_index.get(board.epd(), [])
        for line, uci in entries:
            if line.side != board.turn:
                continue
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
        rng: Optional[random.Random] = None,
    ) -> Optional[dict[str, object]]:
        """Return a legal side-owned, tier-matched book/probe move or None if serious/out-of-book."""
        if serious_mode:
            return None

        entries = self._position_index.get(board.epd(), [])
        if not entries:
            return None

        map_tier, shark_prob = _extract_tier_and_shark(belief)
        eligible: list[tuple[int, ProbeLine, str]] = []

        for line, uci in entries:
            if line.side != board.turn:
                continue
            if map_tier not in line.target_tiers:
                continue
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

            # Prefer active diagnostic probes while diversifying across eligible tier lines
            is_active_probe = 1 if line.probe_id in ACTIVE_PROBES else 0
            score = 2 + is_active_probe
            eligible.append((score, line, uci))

        if not eligible:
            return None

        best_score = max(item[0] for item in eligible)
        top_entries = [item for item in eligible if item[0] == best_score]
        if len(top_entries) == 1:
            _, chosen_line, chosen_uci = top_entries[0]
        else:
            chooser = rng if rng is not None else random.Random()
            _, chosen_line, chosen_uci = chooser.choice(top_entries)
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
        delta_eff: Optional[float] = None,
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
            if delta_eff is not None and delta_eff > PROBE_REFUTE_MAX_CP:
                return PROBE_RESPONSE_LIKELIHOOD["Sideline"]
            return PROBE_RESPONSE_LIKELIHOOD["Refute"]
        if move_uci in _PROBE_TRAP_REPLIES.get(probe_id, set()):
            return PROBE_RESPONSE_LIKELIHOOD["FallIntoTrap"]
        if delta_eff is not None and delta_eff > PROBE_SIDELINE_MAX_CP:
            return PROBE_RESPONSE_LIKELIHOOD["FallIntoTrap"]
        return PROBE_RESPONSE_LIKELIHOOD["Sideline"]
