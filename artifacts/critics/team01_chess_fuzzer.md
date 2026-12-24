# Team 01 Chess Fuzzer Report (`c01-chess-fuzzer`)

## Empirical Summary Metrics (CPU Mode)
- **Model / Device**: `models/ragebait_policy_cycle_3.pt` | `device="cpu"` | `CUDA_VISIBLE_DEVICES=""` | `mode="ragebait"` | `use_poisoned_candy=True`
- **Total Valid Pathological FENs Tested**: 165 (en passant & pinned-king horizontal EP, promotions/underpromotions, castling edge cases, bare-king & near-stalemate winning endgames, halfmove_clock 96..99, 2-fold repetition `board.push()` stacks, forced mates 1/2/3, single-legal-move, check evasions, double check, diverse midgames/endgames)
- **Illegal Moves**: 0
- **Crashes / Exceptions (valid FENs)**: 0
- **NaN / None Returns**: 0
- **Thrown Wins (pre >= +300 cp -> draw/stalemate or post <= +50 cp)**: 0
- **CPU Latency (`RageBaitAgent.select_move`)**: `p50 = 38.01 ms` | `p95 = 113.09 ms` | `max = 979.69 ms`

## Tickets

`[C01F-01] | [P1] | src/uci_pool.py:347-360 | Root Cause & Executed Repro/Evidence: Passing an invalid FEN where the non-side-to-move king is already in check (e.g., `2q1k3/3P4/8/8/8/8/8/4K3 w - - 0 1`) causes Stockfish to exit (`RuntimeError('Stockfish process terminated unexpectedly (exit code None)')` at `src/uci_pool.py:359` / `475`). Because `_closed` is not set when `_readline()` detects termination, `engine.is_alive` / subsequent `analyze_multipv()` calls write to a broken stdin pipe at `src/uci_pool.py:350` and raise `OSError(22, 'Invalid argument')` across all 145 subsequent calls. | Exact Surgical Fix: (1) Guard `analyze_multipv` with `if not board.is_valid(): raise ValueError(...)`; (2) in `_readline()` (`src/uci_pool.py:355-360`), call `self.close()` (or set `self._closed = True`) before raising `RuntimeError` on unexpected EOF so subsequent calls fail cleanly or trigger respawn.`
