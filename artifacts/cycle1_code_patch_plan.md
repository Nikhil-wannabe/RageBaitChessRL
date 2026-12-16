# Cycle 1 Surgical Code Patch Plan (`artifacts/cycle1_code_patch_plan.md`)

**Author:** `@critic-code` | **Sources:** `#59` (`artifacts/audit_gaokao_cycle_1.json`), `#60` (`artifacts/audit_rl_cycle_1.json`), live code audit  
**Scope:** Conflict-free hotfix blueprint for Phase 3 Cycle 2, split strictly by SOP-03 Separation of Duties.

---

## 0. Protocol 03 Ownership Matrix & Conflict Prevention

| Worker | Exclusive Write Scope | Strictly Read-Only |
|---|---|---|
| `@prog-rl-policy-2` (**Patch Set A**) | `src/ragebait_agent.py`, `src/bayesian_profiler.py`, `src/features.py` *(no shape change)*, `src/policy_net.py` *(no shape change)*, `tests/test_policy.py`, **`src/config.py`*** | `src/arena.py`, `src/human_sim.py`, `src/train_rl.py`, `scripts/*`, `src/types.py`, `tests/test_arena.py` |
| `@prog-arena-2` (**Patch Set B**) | `src/arena.py`, `src/human_sim.py`, `src/train_rl.py`, `scripts/wac50.json`, `scripts/gaokao.py`, `tests/test_arena.py` | `src/ragebait_agent.py`, `src/bayesian_profiler.py`, `src/features.py`, `src/policy_net.py`, `src/config.py`, `src/types.py`, `tests/test_policy.py` |

> **Coordinator Action (`src/config.py` & `src/types.py`):**
> 1. **Assign `src/config.py` exclusively to `@prog-rl-policy-2`** to apply `@contrarian-math-2`'s calibrated constants from `artifacts/cycle1_math_tuning.md` (`CP_MIX_*`, `BOOK_EXIT_*`, `CLOCK_*`, `TAU_TAC_*`, `DELTA_TIER_CP`, `DEFAULT_PPO_CONFIG`, reward scales). `@prog-arena-2` must NOT edit `src/config.py` (any PPO override in `src/train_rl.py` reads from `DEFAULT_PPO_CONFIG` or CLI defaults).
> 2. **Neither worker edits `src/types.py`** (all dataclass contracts stay backward-compatible; dynamic attributes on `BayesianState` handle `last_clock_tell` / `last_delta_eff`).
> 3. **`models/init.pt` Compatibility Invariant:** **DO NOT change** `K_MULTIPV=8`, `D_IN=56`, layer dimensions, or `state_dict` keys in `src/features.py` or `src/policy_net.py`. `models/init.pt` (`actor=297,857`, `critic=87,010`, `sha256: 3d5b464a...`) remains 100% valid for Cycle 2 and 3-Way A/B.

---

## 1. Frozen Cross-Worker Interface Contracts (Patch Set A <-> Patch Set B)

### Contract 1 — `precomputed_opp_eval` Schema (`human_sim.py` -> `arena.py` -> `ragebait_agent.py`)
```python
precomp_eval = {
    "best_eval_cp": float,            # PV1 eval (opponent POV, before opponent move)
    "chosen_eval_cp": float,          # chosen move eval (opponent POV)
    "second_eval_cp": Optional[float],# PV2 eval (None if <2 legal moves)
    "fourth_eval_cp": Optional[float],# PV4 eval (or last PV if 2-3 moves; None if <2)
    "raw_cpl_cp": float,              # max(0.0, best_eval_cp - chosen_eval_cp) -- RAW, NOT effective!
    "cpl_eff": float,                 # effective_cp_loss(best_eval_cp, chosen_eval_cp) -- for Arena tracker
    "gamma_t": float,                 # complexity score (informational; profiler derives from 2nd/4th)
}
```
*Invariant:* `BayesianOpponentProfiler.update()` (`src/bayesian_profiler.py:248`) calls `effective_cp_loss(best_cp, best_cp - raw_cpl)` **once**. Therefore `observe_opponent_move()` MUST pass **raw** CPL (`raw_cpl_cp` or `max(0, best_eval_cp - chosen_eval_cp)`) to `self.profiler.update()`, NEVER double-applying `effective_cp_loss`.

### Contract 2 — `observe_opponent_move()` Return & Telemetry (`ragebait_agent.py` -> `arena.py`)
- `observe_opponent_move()` continues returning `BayesianState` (`src/ragebait_agent.py:509`).
- Before returning, `RageBaitAgent` attaches `state.last_clock_tell = tell` and `state.last_delta_eff = self.profiler.last_delta_eff` (also kept on `self.last_clock_telemetry.clock_tell` and `self.profiler.last_delta_eff`).
- `arena.py` reads `last_clock_tell` and `last_opp_cpl` from `obs` / `agent.last_clock_telemetry` / `agent.profiler.last_delta_eff` (fixing both `human_sim` clock tells AND `stockfish_skill` zeroed `last_opp_cpl=0.0`).

### Contract 3 — Full Board Move Stack (`arena.py` -> `ragebait_agent.py` & `bayesian_profiler.py`)
- `arena.py` MUST pass `board.copy(stack=True)` for both `board_after` (`L526`) and `board_before_opp` (`L536`) so `_is_trivial_recapture`, `_detect_white_move_one`, `_match_active_probe_likelihood`, and `is_repetition(2)` operate on true game history.

---

## 2. PATCH SET A (`@prog-rl-policy-2` ONLY)

**Files:** `src/ragebait_agent.py`, `src/bayesian_profiler.py`, `src/config.py` *(per Coordinator approval)*, `tests/test_policy.py`  
**Untouched (verified compatible):** `src/features.py`, `src/policy_net.py` *(zero tensor-shape changes; `models/init.pt` unchanged)*

### A1. Fix `observe_opponent_move()` Key Parsing, Double-`effective_cp_loss`, & `last_clock_tell`
- **`src/ragebait_agent.py:346-367`**: Replace key lookup with canonical Contract 1 keys + legacy aliases (strict priority to avoid double `effective_cp_loss`):
  ```python
  _BEST_KEYS = ("best_eval_cp", "best_cp", "opp_best_cp")
  _SEC_KEYS = ("second_eval_cp", "second_cp", "opp_second_cp")
  _FTH_KEYS = ("fourth_eval_cp", "fourth_cp", "opp_fourth_cp")
  _CHOSEN_KEYS = ("chosen_eval_cp", "move_cp")
  ```
  1. If `isinstance(precomputed_opp_eval, dict)` and `"candidates"` not in dict:
     - Check whether ANY key in `_BEST_KEYS` exists. If none exists, **fall back to live Stockfish analysis** (`L375-384`) instead of silently defaulting to `0.0` CPL!
     - `opp_best_cp = float(first_present(_BEST_KEYS))`
     - `opp_second_cp = float(sec) if (sec := first_present(_SEC_KEYS)) is not None else None`
     - `opp_fourth_cp = float(fth) if (fth := first_present(_FTH_KEYS)) is not None else None`
     - Compute **RAW** `opp_cpl_cp` in strict priority:
       1. `"raw_cpl_cp"` -> `max(0.0, float(d["raw_cpl_cp"]))`
       2. `"chosen_eval_cp"` or `"move_cp"` -> `max(0.0, opp_best_cp - float(chosen))`
       3. `"cpl_cp"` or `"opp_cpl_cp"` -> `max(0.0, float(val))` *(legacy test compat)*
       4. `"cpl_eff"` *(last resort only if no raw/chosen key)* -> `max(0.0, float(d["cpl_eff"]))`
- **`src/bayesian_profiler.py`**:
  1. Verify/expose `@property def last_delta_eff(self) -> float: return float(self._last_delta_eff)` (backing field already set at `L482`).
  2. Expose `self._last_clock_tell: str = "any"` / property if helpful, or keep canonical storage on `BayesianState` via dynamic attr + `ClockTelemetry`.
  3. **Math Calibration Plug-in (`@contrarian-math-2` `artifacts/cycle1_math_tuning.md`)**:
     - Fix `L298-315` (`ell_book`) per `cycle1_math_tuning.md`: `ProbeBook.is_in_book()` only indexes 24 probe lines, causing immediate Move 1–2 false book-exits against `BOOK_EXIT_MU=(2.6, 4.3, 6.5, 9.4)`. Apply `@contrarian-math-2`'s exact gate/weight fix (e.g., disable/re-weight `ell_book` when `ProbeBook` lacks master ECO coverage or gate on `in_book` / calibrated `BOOK_EXIT_WEIGHT`).
     - Update `CP_MIX_PI_BASE`, `CP_MIX_BETA`, `CP_MIX_KAPPA`, `BOOK_EXIT_*`, `CLOCK_*` in `src/config.py` with `@contrarian-math-2`'s validated constants so Move-10 accuracy is `>85%` across all 4 tiers (`Beginner`, `Intermediate`, `Club`, `Shark`) while keeping `P(Shark) >= 0.80` on Skill 20 by Move 10.
- **`src/ragebait_agent.py:495-509`**: Right before `return state`:
  ```python
  setattr(state, "last_clock_tell", tell)
  setattr(state, "last_delta_eff", float(self.profiler.last_delta_eff))
  self.last_clock_tell = tell  # initialize self.last_clock_tell = "any" in __init__ and reset_game()
  return state
  ```

### A2. Fix `MultiPV=8` Node Starvation in `shark_lock` / `serious_mode` (with Anti-Draw `MultiPV=3` Fallback)
- **`src/ragebait_agent.py:600-618`**:
  - Line `614` currently reads `multipv=1 if is_pv1_only else K_MULTIPV`. When `shark_lock=True` in `mode="ragebait"`, this splits `24,000` nodes across 8 PVs (~`3,000` nodes/PV vs Skill 20's `12,000` nodes/PV).
  - **Change `L614`** to **`multipv=1`** unconditionally for the entire `elif is_pv1_only or self.profiler.state.shark_lock:` branch!
  - Use full focused node budget: `nodes = nodes_override if nodes_override is not None else (None if depth_override is not None else PC_TRAIN_ROOT_NODES)` (`24,000` nodes focused on PV1 -> 2x parity vs SF Skill 20's `12,000` nodes!).
- **Post-search `serious_mode` re-search (`src/ragebait_agent.py:672-680`)**:
  - If `serious_mode` becomes `True` AFTER an initial `MultiPV=8` search (triggered by `disadvantage`, `ratchet_tripped`, or `halfmove_guard`, NOT `shark_lock`), and `not is_wac` and `not emergency_blitz`:
    Re-search with **`multipv=1`** at full budget (`PC_TRAIN_ROOT_NODES` / `nodes_override` or live `compute_serious_movetime_ms`) so `serious_mode` NEVER plays a starved 3k-node move (directly prevents `skill_10_game_006.pgn` mate blunder!).
- **Anti-Draw `MultiPV=3` Escalation when PV1 Repeats/Stalemates while Winning**:
  - Right after obtaining `candidates` (and computing `v1 = candidates[0].score_cp`), if `(not is_wac)` and `len(candidates) == 1` and `v1 >= ANTI_DRAW_MASK_MIN_EVAL_CP` (`150.0` cp, covering all `V1 >= +200 cp` positions):
    Check `is_stale, is_insuff, is_rep = _move_creates_structural_draw(board, candidates[0].uci)`.
    If `is_stale or is_insuff or is_rep` and `board.legal_moves.count() >= 2`:
    Re-search with **`multipv=min(3, board.legal_moves.count())`** at full budget (`PC_TRAIN_ROOT_NODES` or `nodes_override` / `depth_override`) so non-drawing PV2/PV3 alternatives exist! (If all 3 PVs draw and legal moves > 3, one final fallback to `multipv=min(K_MULTIPV, board.legal_moves.count())`.)

### A3. Enforce `anti_draw_ok` INSIDE `serious_mode` and `tactical_override`
- **`src/ragebait_agent.py:719-742`**:
  - Currently `anti_draw_ok` is ONLY applied in the `else` branch (`L728-737`), allowing `serious_mode` (`L721-722`) and `tactical_override` (`L723-727`) to repeat `Qg7-e5-g7` at `+786 cp` (`skill_15_game_018.pgn`, `skill_15_game_009.pgn`).
  - **Fix**: Before the `for i, cand in enumerate(candidates)` loop, compute:
    ```python
    need_anti_draw = (not is_wac) and (v1 >= ANTI_DRAW_MASK_MIN_EVAL_CP)
    best_non_draw_idx: Optional[int] = None
    if need_anti_draw and draw_flags[0]:
        # Prefer highest-eval non-drawing move that stays non-losing (>= 0 cp, else >= SERIOUS_DISADVANTAGE_CP)
        non_draw = [j for j, c in enumerate(candidates) if (not draw_flags[j]) and c.score_cp >= 0]
        if not non_draw:
            non_draw = [j for j, c in enumerate(candidates) if (not draw_flags[j]) and c.score_cp >= SERIOUS_DISADVANTAGE_CP]
        if non_draw:
            best_non_draw_idx = max(non_draw, key=lambda j: candidates[j].score_cp)
    ```
  - Apply in ALL non-WAC branches:
    1. `if is_pv1_only or serious_mode:`:
       `target_idx = best_non_draw_idx if best_non_draw_idx is not None else 0`
       `cand.safe_mask = (i == target_idx)`
    2. `elif tactical_override:`:
       - If `is_wac`: `cand.safe_mask = (i == 0)`
       - Else: `target_idx = best_non_draw_idx if best_non_draw_idx is not None else 0`; `cand.safe_mask = (i == target_idx) or (cand.bm_eligible and (not draw_flags[i]))`
    3. `else:` (free-choice ragebait branch):
       Keep existing `anti_draw_ok`, AND if `draw_flags[0]` and `best_non_draw_idx is not None`, ensure `candidates[best_non_draw_idx].safe_mask = True`.
  - Fallback at `L740`: if `not any(c.safe_mask for c in candidates)`: set `candidates[best_non_draw_idx if best_non_draw_idx is not None else 0].safe_mask = True`.

### A4. Fix `is_wac=True` Search (`src/ragebait_agent.py:581-589`)
- **Bug at `L585`:** `multipv=2 if depth_override is None else K_MULTIPV` flipped WAC into `MultiPV=8` whenever `gaokao.py` passed `depth_override=16`!
- **Fix:**
  ```python
  if is_wac:
      wac_depth = depth_override if depth_override is not None else WAC_DEPTH
      candidates = self.engine.analyze_multipv(
          board,
          multipv=1,
          nodes=nodes_override,
          depth=wac_depth if nodes_override is None else depth_override,
          populate_flags=True,
      )
  ```
- Note: `tactical_override` (`L714`) is unconditionally `True` when `is_wac=True`, so PV1 from focused `multipv=1` at depth `16..18` is selected directly with zero node dilution.

### A5. Verify Free-Choice Policy Engagement (`src/ragebait_agent.py:709-812`) & Math Plug-ins
- **Root trap-choking conflict found at `L710-714` vs `L717`**:
  - Currently `TAU_TAC_UNCALIBRATED_CP = 35.0` and `TAU_TAC_DEFAULT_CP = 50.0`, while `DELTA_TIER_CP = (75.0, 55.0, 30.0, 0.0)`.
  - Against Beginner (`delta_max=75 cp`) or Intermediate (`delta_max=55 cp`), ANY safe Poisoned-Candy candidate with `35 <= v1 - v2 <= 75` triggers `sharp_gap -> tactical_override=True` and is **masked out**, starving `free_choice` even after RF1-A is fixed!
- **Fix (`src/ragebait_agent.py:710-714` + `src/config.py`):**
  1. Plug in `@contrarian-math-2`'s calibrated `TAU_TAC_DEFAULT_CP`, `TAU_TAC_UNCALIBRATED_CP`, and `DELTA_TIER_CP` from `artifacts/cycle1_math_tuning.md` into `src/config.py`.
  2. Enforce in `src/ragebait_agent.py:710-717`: compute `delta_max = compute_delta_max(self.profiler.state.probs, v1)` **BEFORE** `sharp_gap`, and set:
     `effective_tau_tac = max(tau_tac, delta_max + 1.0)` when `(not is_wac) and (not serious_mode) and (delta_max > 0.0)` (or use `@contrarian-math-2`'s exact calibrated `tau_tac >= 80–120 cp`), so `sharp_gap` catches genuine tactical only-moves (`v1 - v2 >= ~90-120 cp`) without cannibalizing safe Poisoned-Candy candidates inside `delta_max`!
  3. Keep `forced_mate = v1 >= MATE_SCORE_BASE`, `is_wac`, and winning clamps (`delta_max -> 0` above winning clamp in `compute_delta_max`) strictly intact so `0%` thrown wins is preserved.
  4. Verify `ProbeBook` (`L746-766`) does not override beyond `ply <= 10` (or keep `ply <= 12` only when `probe_hit` actually matches a probe line — since ProbeBook only covers 24 lines, non-probe middlegames from Move 4+ will naturally yield `>= 15-30%` `free_choice` transitions -> **3,500–6,000+ rich free-choice PPO samples per 512 games**!).
- **Network shapes (`src/policy_net.py`, `src/features.py`):** Confirmed **NO changes needed**. `models/init.pt` stays valid.

### A6. Unit Tests (`tests/test_policy.py`)
Add targeted regression tests covering:
1. `precomputed_opp_eval` canonical schema (`best_eval_cp`, `chosen_eval_cp`, `second_eval_cp`, `fourth_eval_cp`, `raw_cpl_cp`) produces exact single-applied `delta_eff`, accurate `gamma_t`, and sets `state.last_clock_tell` + `state.last_delta_eff`.
2. `shark_lock=True` in `mode="ragebait"` searches `multipv=1` (spy/assert `analyze_multipv` called with `multipv=1`), AND when PV1 creates 2-fold repetition/stalemate at `V1 >= +200 cp`, escalates to `multipv=3` and picks a non-drawing move (`anti_draw_ok` enforced inside `serious_mode` AND `tactical_override`).
3. `is_wac=True` with `depth_override=16` calls `analyze_multipv` with `multipv=1` (NOT `K_MULTIPV=8`).
4. Non-Shark middlegame position with `v1 - v2 = 45 cp` against Beginner belief (`delta_max=75`) yields `free_choice=True`, `num_safe >= 2`, and invokes `policy_net.act()`.

---

## 3. PATCH SET B (`@prog-arena-2` ONLY)

**Files:** `src/arena.py`, `src/human_sim.py`, `src/train_rl.py`, `scripts/wac50.json`, `scripts/gaokao.py`, `tests/test_arena.py`

### B1. Fix `human_sim.py` & `arena.py` Schema, Board Stack, Clock Tell, Flagging Zeroing, & Total Reward
- **`src/human_sim.py:160, 186-191, 254-259`**:
  - Compute explicit `second_eval_cp = float(core_cands[1].score_cp) if len(core_cands) >= 2 else None` and `fourth_eval_cp = float(core_cands[3].score_cp) if len(core_cands) >= 4 else (float(core_cands[-1].score_cp) if len(core_cands) >= 2 else None)`.
  - In **BOTH** return dicts (`L186-191` opening move AND `L254-259` quantal response move), include:
    `"second_eval_cp": second_eval_cp`, `"fourth_eval_cp": fourth_eval_cp`, `"raw_cpl_cp": max(0.0, best_cp - chosen_cp)`.
  - Plug in any calibrated `_TEMP_SCALE_BY_TIER` / `_BLUNDER_GREED_BOOST_BY_TIER` adjustments ONLY if specified by `@contrarian-math-2` in `artifacts/cycle1_math_tuning.md` (note: keep opponent tiers realistic & un-cheated per SOP-01!).
- **`src/arena.py`**:
  1. **`L526`**: `board_after = board.copy(stack=True)` *(was `stack=False` -> fixes `is_repetition(2)` in `_is_bm_eligible` `L159-160`)*.
  2. **`L536`**: `board_before_opp = board.copy(stack=True)` *(was `stack=False` -> restores `_is_trivial_recapture` and `_match_active_probe_likelihood`)*.
  3. **`L546-551`**: Populate `precomp_eval` per **Contract 1** (`best_eval_cp`, `chosen_eval_cp`, `second_eval_cp`, `fourth_eval_cp`, `raw_cpl_cp`, `cpl_eff`, `gamma_t`).
  4. **`L575-580`**: Replace `isinstance(obs, dict)` branch so `BayesianState` return works for BOTH `human_sim` and `stockfish_skill`:
     ```python
     if isinstance(obs, dict):
         last_opp_cpl = float(obs.get("cpl_eff", opp_cpl))
         last_clock_tell = str(obs.get("clock_tell", "any"))
     else:
         prof_delta = getattr(obs, "last_delta_eff", None)
         if prof_delta is None and hasattr(agent, "profiler"):
             prof_delta = getattr(agent.profiler, "last_delta_eff", None)
         last_opp_cpl = float(prof_delta) if (human_opp is None and prof_delta is not None) else float(opp_cpl)
         tell_attr = getattr(obs, "last_clock_tell", None)
         if tell_attr is None and hasattr(agent, "last_clock_telemetry"):
             tell_attr = getattr(agent.last_clock_telemetry, "clock_tell", "any")
         last_clock_tell = str(tell_attr or "any")
     ```
  5. **`L596`**: Guard non-terminal step finalization with clock checks so opponent flagging triggers terminal zeroing (`phi_next = 0`):
     `if pending is not None and not board.is_game_over(claim_draw=True) and board.ply() < effective_max_plies and opp_clock > 0.0 and agent_clock > 0.0:`
  6. **`L456, 601-694` (`total_reward` when `collect_transitions=False`)**:
     - Track `episode_total_reward: float = 0.0` and `terminal_step_recorded: bool = False`.
     - Accumulate `episode_total_reward += float(step_r)` after BOTH `tracker.compute_step(..., done=False)` (`L601`) AND `tracker.compute_step(..., done=True)` (`L645-661`, setting `terminal_step_recorded = True`).
     - At `L689-693`: if `not terminal_step_recorded`: `episode_total_reward += float(term_r)` (and preserve `transitions[-1].done = True; transitions[-1].reward += term_r` if `transitions and not transitions[-1].done`).
     - Set **`total_reward = episode_total_reward`** (never discard step rewards when `collect_transitions=False`).

### B2. Fix `max_plies=220` Truncation & Engine Ladder Parity / Diversity
- **`src/arena.py:393, 462`**:
  1. Raise `ArenaGameSpec.max_plies: int = 360` (was `220`). Add `opponent_nodes: int = 12000` and `opening_uci: tuple[str, ...] = ()` fields on `ArenaGameSpec`.
  2. For long games (`spec.max_plies >= 200`), allow an automatic winning-endgame extension up to `hard_ply_cap = spec.max_plies + 80` (`440` plies) while `tracker.v_prev is not None and tracker.v_prev >= WINNING_PEAK_CP and board.halfmove_clock < 96` (do NOT extend short `max_plies=30` Bayesian benchmark games!).
  3. At `L556`, pass `nodes=spec.opponent_nodes` into `engine.play_with_skill(board, skill_level=spec.opponent_skill, nodes=spec.opponent_nodes)` (keeping genuine unmodified Stockfish 19 Skill 5/10/15/20 at `12,000` nodes MultiPV=1, while Serious Mode Agent now runs `24,000` nodes MultiPV=1 via Patch Set A2!).
  4. If `spec.opening_uci` is non-empty, push each legal UCI move onto `board` before the main loop (and call `agent.observe_opponent_move(board_before, mv, ...)` on opponent's opening move so Bayesian Move-1 state stays accurate and PGN replays cleanly from the FIDE start position!).
- **`scripts/gaokao.py:105-158` (`run_engine_ladder`)**:
  - Eliminate Skill 20's 10x identical deterministic clone games by assigning 10 standard, balanced 2-ply ECO openings (`("e2e4","e7e5")`, `("e2e4","c7c5")`, `("e2e4","e7e6")`, `("e2e4","c7c6")`, `("d2d4","d7d5")`, `("d2d4","g8f6")`, `("c2c4","e7e5")`, `("g1f3","d7d5")`, `("e2e4","d7d6")`, `("d2d4","e7e6")`) paired across White & Black (`20` unique color-balanced legal games per skill tier).
  - Log `agent_serious_nodes=24000`, `agent_serious_multipv=1`, `opponent_nodes=12000`, `opponent_multipv=1` in the ladder report for full audit transparency.

### B3. Replace Broken/Losing FENs in `scripts/wac50.json` + Clean WAC Search in `scripts/gaokao.py`
- **Audit finding in `scripts/wac50.json`:** 16/55 positions have `orig_matched=False` and ~20 positions are either **losing** (`WAC.012: -674`, `WAC.024: -656`, `WAC.025: -751`, `WAC.027: -766`, `WAC.054: -296`, `WAC.039: -101`, `WAC.049: -52`, `WAC.038: -45`, `WAC.044: -1`) or **dead-equal quiet/opening positions** (`WAC.046: +12` bare K+P endgame, `WAC.047: +113` Move 3 Italian Game, `WAC.040: +12`, `WAC.048: +19`, `WAC.050: +20`, `WAC.026: +26`).
- **Fix (`scripts/wac50.json`):**
  1. Replace every corrupted/losing/non-tactical entry (`orig_matched == False` OR `sf_cp < 200`) with **authentic, verified Fred Reinfeld "Win At Chess" (WAC.001–WAC.300) EPD positions** (keeping all genuine winning WAC entries already verified with `orig_matched=True` and `sf_cp >= 200`).
  2. Run a live Stockfish 19 depth-18 `MultiPV=2` verification pass asserting for **ALL 55/55 entries**:
     - Valid FIDE FEN & 100% legal `best_moves_uci` (`python-chess`, SOP-05)
     - `orig_matched == True` (matches authentic Reinfeld WAC solution)
     - `sf_cp >= +200` (genuine winning tactic, zero negative/quiet positions!)
     - Clear tactical separation `v1 - v2 >= 80 cp` (or include co-optimal winning moves within `<= 20 cp` of PV1 when both win by `>= +500 cp`, e.g. `WAC.031`, so depth-16/18 search has zero 3-cp tie ambiguity).
- **`scripts/gaokao.py:48-75` (`run_wac_gauntlet`)**:
  - Pass `depth_override=18` (with Patch Set A4 `multipv=1`, 55 puzzles on 6 workers takes ~15s) and clear engine hash (`engine.new_game()` / `ucinewgame` if supported by `StockfishEngine`) before each puzzle so puzzle N cannot pollute puzzle N+1's TT hash.

### B4. Fix `src/train_rl.py` PPO Free-Choice Advantage Scaling & Actor-Only Updates
- **`src/train_rl.py:333-339` (`_robust_scale_advantages`)**:
  - Update signature to accept `free_mask: Optional[np.ndarray] = None`.
  - Compute median/MAD/IQR scale **STRICTLY over `adv_raw[free_mask]`** (when `free_mask is not None and free_mask.any()`), scale & clip `adv_scaled[free_mask]`, and set **`adv_scaled[~free_mask] = 0.0`** so 97% forced PV1 steps never compress or distort free-choice advantages!
- **`src/train_rl.py:372-431` (Decouple Critic Loop vs Free-Choice-Only Actor Loop)**:
  - **Critic updates:** Run `cfg.ppo_epochs` over ALL `n_steps` transitions (`batch_size = min(cfg.batch_size, n_steps)`), updating `value_net` on every state.
  - **Actor updates:** Extract `free_idx = torch.nonzero(free_t, as_tuple=False).squeeze(-1)`.
    - **DELETE** the broken fallback `actor_mask = b_free if b_free.any() else torch.ones_like(b_free)` (`L396`)!
    - If `free_idx.numel() == 0`: skip actor updates cleanly and log `"actor_updates": 0`.
    - Otherwise, run `cfg.ppo_epochs` (or `@contrarian-math-2`'s calibrated `actor_ppo_epochs`, e.g. `6-8`) shuffling **ONLY `free_idx`** with minibatch size `actor_bs = min(256, max(32, free_idx.numel() // 4))` (capped at `free_idx.numel()`), applying clipped surrogate + entropy bonus + KL early stopping (`1.5 * cfg.target_kl`).
  - Plug in `@contrarian-math-2`'s calibrated PPO hyperparameters (`ppo_epochs`, `actor_lr`, `entropy_coef_start/end`, `target_kl`, `gae_lambda`) from `DEFAULT_PPO_CONFIG` / `artifacts/cycle1_math_tuning.md`.
  - Record `free_choice_transitions`, `free_choice_pct`, `actor_updates`, `free_adv_median`, `free_adv_mad` in `train_metrics_cycle_N.json`.

### B5. Upgrade `scripts/gaokao.py` 3-Way A/B Proof (Held-Out Seeds + Statistical Significance)
- **`scripts/gaokao.py:228-315` (`run_ab_proof` & CLI defaults)**:
  1. Raise default `--ab-games` from `24` to **`36`** (12 games × 3 tiers: Beginner, Intermediate, Club; evenly split White/Black).
  2. Use strictly held-out paired seeds `ab_seed = seed + 90000 + i * 17` (verified disjoint from `train_rl.py` rollout seeds, ladder seeds, and Bayesian seeds) and log `ab_seed_range` in `GAOKAO_REPORT.json`.
  3. Report per-arm metrics (`games`, `win_rate`, `thrown_win_rate`, `blunder_induction_rate`, `mean_trap_reward`, `std_trap_reward`, `mean_drama_reward`, `mean_bm_reward`, `mean_total_reward`, `std_total_reward`, `mean_plies`).
  4. Add a pure-Python/NumPy paired significance block `"significance"` comparing `trained_policy vs init_policy` and `trained_policy vs stockfish_pv1` on BOTH `trap_reward` and `total_reward`:
     - `mean_diff`, `paired_wins`, `paired_ties`, `paired_losses`
     - Deterministic 10,000-resample paired bootstrap 95% CI `[ci95_low, ci95_high]` (fixed RNG seed `2026`)
     - Exact/Monte-Carlo one-sided paired sign-flip permutation `p_value` (`H1: trained > baseline`).

### B6. Unit Tests (`tests/test_arena.py`)
Add targeted regression tests covering:
1. `HumanSimOpponent.select_move()` returns `second_eval_cp`, `fourth_eval_cp`, `raw_cpl_cp` on BOTH Move-1 opening and middlegame paths; `arena.py` preserves full `move_stack` (`stack=True`) for `board_after` and `board_before_opp`.
2. `total_reward` with `collect_transitions=False` matches `collect_transitions=True` (includes all step trap/drama/BM/shaping rewards, never drops to bare `100.0`).
3. Opponent clock flag (`opp_clock <= 0`) triggers terminal zeroing (`done=True`, zero Ng-Harada-Russell potential leak).
4. `scripts/wac50.json` passes 55/55 schema + legality + `orig_matched=True` + `sf_cp >= 200` checks.
5. `train_rl._robust_scale_advantages(..., free_mask=...)` scales strictly over `free_mask` and zeroes forced advantages.

---

## 4. `@contrarian-math-2` Calibration Plug-In Table

Once `artifacts/cycle1_math_tuning.md` lands, plug its validated constants directly into these exact locations without touching logic:

| Parameter Group | Target File (Owner) | Purpose |
|---|---|---|
| `CP_MIX_PI_BASE`, `CP_MIX_BETA`, `CP_MIX_KAPPA`, `BOOK_EXIT_*`, `CLOCK_*` | `src/config.py` + `src/bayesian_profiler.py` (`@prog-rl-policy-2`) | `>85%` Move-10 Bayesian accuracy across all 4 tiers + Skill-20 Shark lock |
| `TAU_TAC_DEFAULT_CP`, `TAU_TAC_UNCALIBRATED_CP`, `DELTA_TIER_CP` | `src/config.py` + `src/ragebait_agent.py` (`@prog-rl-policy-2`) | `>=15-25%` safe free-choice middlegame exposure + `0%` thrown wins |
| `STEP_TRAP_CAP`, `EPISODE_TRAP_CAP`, trap slope/weight, `DEFAULT_PPO_CONFIG` (`actor_lr`, `ppo_epochs`, `entropy_coef_*`, `target_kl`) | `src/config.py` (`@prog-rl-policy-2`) consumed by `src/train_rl.py` (`@prog-arena-2`) | Sharp PPO convergence in 512 games so `Trained > Init & PV1` on held-out A/B while preserving `-1000` draw-from-winning monotonicity |

---

## 5. Post-Patch Acceptance Gates (Before Launching Cycle 2 Rollout)
1. `pytest tests/test_policy.py tests/test_arena.py` -> **100% PASS**, `0` zombie `stockfish.exe` processes.
2. Live 60-game Bayesian Move-10 smoke check -> **`>80%` accuracy across all 4 tiers** (zero collapse to Shark).
3. Live 55-puzzle WAC-55 check -> **`>=94%` (`>=52/55`)** on 100% authentic winning Reinfeld FENs.
4. Live 10-game Serious Mode smoke vs Stockfish Skill 15/20 -> **`0` thrown wins**, `0` 3-fold draws from winning, `0` 220-ply truncations.
5. Live 20-game training smoke -> **`free_choice_pct >= 15%`**, `models/init.pt` loads cleanly, `actor_updates > 0`, peak VRAM `< 1 GB`.
