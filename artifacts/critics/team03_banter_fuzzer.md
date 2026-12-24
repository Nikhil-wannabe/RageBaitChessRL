# Team 03 — Banter Fuzzer Audit (`c03-banter-fuzzer`)

## Empirical Metrics Summary

### 1. Corpus & Slot Fuzz Matrix (`506` templates x `7` edge payloads = `3,542` renders)
- **Templates audited**: `506` total (`350` from `data/humiliation_corpus.json`, `156` from `data/transcript_corpus.json`; `BanterEngine().lines` loaded `506`, `0` dropped).
- **Slot tokens discovered**: `move_san` (285), `square` (70), `think_sec` (68), `piece` (47), `cpl_loss` (43), `inferred_tier` (37), `eval_pawns` (27), `promo_piece` (25). Unknown slots not in `_SLOT_DEFAULTS`: `0`.
- **Edge payloads tested**: `all_none` (`{}`), `piece_none_sq_none` (`piece=None, square=None, move_san="", blunder_san=None`), `piece_empty` (`piece="", square="", move_san="", cpl_loss=0, think_sec=0.05`), `cpl_0_think_none` (`cpl_loss=0, think_sec=None, promo_piece="Knight", eval_pawns=+15.0`), `cpl_999_eval_neg02` (`cpl_loss=999, think_sec=0.05, eval_pawns=-0.2, promo_piece="Knight", move_san="Nxf7+"`), `nan_inf_strings` (`piece="nan", square="None", cpl_loss=NaN, think_sec=inf, eval_pawns=NaN, move_san="{bad}"`), `normal_realistic`.
- **Results**:
  - `KeyError`/`ValueError`/`TypeError` exceptions: `0`
  - Empty renders: `0`
  - Unexpanded `{slot}` braces: `0`
  - Literal `"None"` / `"nan"` / `"inf"` leakage: `0`
  - Literal `"0.0s"` / `"0.0 sec"`: `0` (clamped to `0.1` via `max(0.1, num)`)
  - Raw enum/tag leakage (`STYLE_`, `TELL:`, `archetype_`, `UPPER_CONST`): `0`
  - Double spaces: `0`
  - Awkward `0cp` / `0 centipawn` grammar: `0`
  - Broken punctuation: `0` (42 regex hits on `bn_019` were valid ellipsis `AND HE SACRIFICES... THE ROOK!`)

### 2. 10-Game Simulation (`300` plies / `150` bot moves across `Novice`, `Intermediate`, `Club`, `Expert`, `Master`)
- **Trigger rate**: `138 / 150` (`92.00%` — within `85–95%` target)
- **Repeat rate within 40 moves**: `0 / 138` (`0.00%`)
- **Fallback rate**: `0 / 138` (`0.00%`)
- **Raw enum leakage count**: `0`
- **Broken grammar count**: `0`

---

## Structured Tickets

`C03F-01` | `P2` | `src/banter.py:132-135` | `_clean_slot_value` parses and clamps `eval_pawns` to `[-25.0, +25.0]` when passed as `int`/`float`, but for `str` inputs (other than `_NONFINITE_STRINGS`) it returns `s_val` verbatim without numeric parsing/clamping, so an unformatted or out-of-range string (e.g. `"+99.0"` or `"abc"`) bypasses clamping/sign formatting. | Parse `s_val` with `float(s_val)` first inside `try/except ValueError` so finite numeric strings use the same `max(-25.0, min(25.0, num))` and `f"{clamped:+.1f}"` path, falling back to `eval_cp` only on non-numeric strings.

`C03F-02` | `P2` | `src/banter.py:364-368` | When `select_banter` is called with an explicit `recent_ids` `deque` (as in `src/ragebait_agent.py:1471`), `_pick_with_history(recent_ids)` runs outside `with self._lock:`, whereas `recent_ids is None` acquires `self._lock`; concurrent callers sharing a `recent_ids` deque across threads would race on `deque` iteration/append. | Wrap `_pick_with_history` in `with self._lock:` unconditionally or document `recent_ids` as caller-owned/single-thread only.

## Verdict
**PASS (0 P0, 0 P1, 2 P2)**. All 506 templates across `humiliation_corpus.json` and `transcript_corpus.json` and all 150 simulated bot moves rendered cleanly with 0 exceptions, 0 unexpanded tokens, 0 raw tag leaks, 0 repeats within 40 moves, and 92.00% trigger rate.
