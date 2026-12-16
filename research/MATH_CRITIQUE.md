# Adversarial Mathematical & RL Critique — `RageBaitChessRL`

**Target Audited:** `research/RL_PSYCH_MATH.md` (Phase 0B, 385 lines)  
**Reviewer:** `@contrarian-math` (Phase 0B Ruthless Adversarial Critique)  
**Environment Verified:** Local Windows laptop — `12` logical CPU cores (`os.cpu_count()`), `PyTorch 2.14.1+cpu` (`CUDA: False` in current default venv; CUDA wheel required in Phase 1 for RTX 4050 6 GB).

## Executive Verdict: **REJECTED — 7 P0 Blockers & 4 P1 Flaws Require Patching Before Phase 1**

While the empirical grounding and `RageBaitPolicyNet` parameter/VRAM footprint (`306,307` exact params, `<0.8 GB` VRAM, `<0.5 ms` CPU forward) check out, **`research/RL_PSYCH_MATH.md` has 7 severe P0 blockers** that will (1) invert win/draw/loss monotonicity, (2) misclassify 3500-Elo Stockfish Skill 20 as 89% Club, (3) blow up 512-game RL rollout time by 20x–45x (`30–90 min/cycle` vs claimed `60–90 s`), (4) flag itself on time under `T_agent < 15s`, (5) bleed `+490 cp` wins into draws, and (6) collapse PPO actor gradients via `-1000` advantage-normalization sign flips and 100x shared-trunk critic dominance.

| ID | Sev | Vector | Flaw Summary | Target Lines |
| :--- | :---: | :--- | :--- | :--- |
| **P0-1** | **P0** | V1: Reward Hack | **Loss-From-Winning (`-120`) beats Draw-From-Winning (`-1000`) by `+880`!** | §4.1 L239–240 |
| **P0-2** | **P0** | V1: Reward Hack | **Trap-farming (`+67` cap) beats Quick-Win (`+12`); zero causal gating & zero stall tax `< +700`** | §4.1–4.2 L238, L254–280 |
| **P0-3** | **P0** | V2: Bayesian | **Stockfish Skill 20 (`dt=0.05s`, `t_exit=4`) classified `89.0% Club / 8.6% Shark` at Move 10!** | §1.2 L40, L99, L117–127 |
| **P0-4** | **P0** | V3: Compute | **23–35 Stockfish searches/ply -> `30–90 min/cycle` (20x–45x slower than `60–90s`) & breaks `0.15s` snap** | §2.1 L157–158, §3.2 L221, §6.4 L385 |
| **P0-5** | **P0** | V4: Thrown Wins | **Emergency Clock (`T < 15s`) triggers Serious Mode `d_serious=18` -> guaranteed timeout loss!** | §5.1 L289–290 |
| **P0-6** | **P0** | V4: WAC & Safety | **3 holes: `+490 -> +185` bleed, off-by-one rep/late 50-move, WAC fails when `V_2 >= +700` or `V1-V2 in [35,84]`** | §5.2–5.3 L297–318 |
| **P0-7** | **P0** | V5: PPO/Critic | **`-1000` flips blunder advantages positive (`clean_std=0.123`) + 100x shared-trunk critic dominance** | §6.2 L346–351, §6.4 L376–384 |
| **P1-1** | **P1** | V1: Shaping/Cliff | **1-ply `d=10` horizon mirage falsely arms `-1000`; terminal `Phi(s_T)` undefined (breaks Ng 1999)** | §4.1 L232, L240, §4.2.1 L248 |
| **P1-2** | **P1** | V1/V4: BM Dead Code | **`S_tac` (`V_1 >= 10000`) makes `+8/+4` mate-BM unreachable; `V_1-V_i<=100` & `R_self` make underpromo net `-4.30`!** | §4.2.2 L252, §4.2.5 L273–278, §5.2 L297, §5.3 L307 |
| **P1-3** | **P1** | V2: Sandbagger | **CUSUM (`n_sharp>=3`, `gamma>=1.1`) never fires on positional Sharks (`gamma=0.5`); circular MC proof** | §1.3.4 L140–147 |
| **P1-4** | **P1** | V5: PyTorch API | **`activation='silu'` throws `RuntimeError` in PyTorch 2.14; `-1e9` unsafe for FP16 AMP; CPU torch installed** | §6.2 L347–349, §6.3 L367 |

---

## Vector 1: Reward-Hacking Loopholes (`§4` & `§5`)

### [P0-1] Loss-From-Winning vs. Draw-From-Winning Monotonicity Inversion (`§4.1`, L239–240)
- **Bug:** Drawing after reaching $\max(V_{\text{peak}}, V_{T-1}) \ge +300\text{ cp}$ yields **`-1000.0`**, whereas **LOSING** after the exact same $+400\text{ cp}$ peak yields only **`-120.0`** (`+880.0` higher!).
- **Exploit:** Violates $R(\text{Win}) > R(\text{Draw}) > R(\text{Loss})$. Whenever an advantage slips toward a draw/fortress, RL strictly prefers trajectories that blunder into a **loss** (`-120`) over trajectories that hold a **draw** (`-1000`), and learns reckless variance-maximizing throws (`50% Win / 50% Loss = -10` beats `10% Win / 90% Draw = -890`).
- **Required Patch:** Add a mandatory Loss-From-Winning terminal branch strictly worse than `-1000.0`:
  $$R_T^{\text{term}} = \begin{cases} -1200.0 & \text{if Loss AND } \max(V_{\text{peak},T}^{\text{conf}}, V_{T-1}) \ge +300\text{ cp} \\ -1000.0 & \text{if Draw AND } \max(V_{\text{peak},T}^{\text{conf}}, V_{T-1}) \ge +300\text{ cp} \\ -120.0 & \text{if Loss AND } \max(V_{\text{peak},T}^{\text{conf}}, V_{T-1}) < +300\text{ cp.} \end{cases}$$

### [P0-2] "Cat-and-Mouse" Trap-Farming & Anti-Quick-Win Exploitation (`§4.1–4.2`, L238, L254–280)
- **Bug:**
  1. Non-terminal style bonuses sum to **`67.0`** (`45.0` trap + `12.0` drama + `10.0` BM), while Quick-Collapse is only `+12.0` and $\gamma_{\text{RL}}=0.99$ loses only $100(1-0.99^{10}) = 9.56$ over 10 stalled moves.
  2. `r_t^trap` (L255) rewards **any** opponent blunder ($\Delta_{\text{opp}}^{\text{eff}} > 50$) even when `H_bait == 0` and `PC == 0`. Beginners average `125.4 cp` loss/move naturally, so passive stalling in $[+200, +499]\text{ cp}$ (where `R_t^stall == 0`, `R_t^drama` stays active, and `R_t^self_loss` is only `0.04 * Delta`) harvests `+45 + 12 + 10 = +67` vs mating in 20 plies (`+12` quick + `~15` trap = `+27` $\implies$ **`+30` to `+40` net reward for NOT winning quickly**!).
  3. Worse: deliberate "eval edging" at $+250..+290\text{ cp}$ avoids arming the $+300\text{ cp}$ `-1000` cliff while farming traps and drama indefinitely!
- **Required Patch:**
  1. **Causal Trap Gate:** Multiply `r_t^trap` by $\mathbb{I}[H_{\text{bait}}(s_t, a_t)=1 \;\vee\; \text{PC}(s_t, a_i; b_t) \ge 25 \;\vee\; \nu(s'_t) \ge 0.35]$ so passive PV1 moves get zero trap credit from random Beginner blunders.
  2. **Slash Style Caps:** Reduce caps to `S_trap <= 20.0`, `S_drama <= 8.0`, `S_bm <= 8.0` (total non-terminal cap **`<= 36.0`**).
  3. **Continuous Winning Conversion Tax:** Replace the late `$V_t >= +700$` stalling tax with:
     $$R_t^{\text{stall}} = 0.15 \cdot \mathbb{I}[+300 \le V_t < +700 \wedge \neg\text{mate\_progress}] + 0.75 \cdot \mathbb{I}[V_t \ge +700 \wedge (\text{ply}_t - \text{ply}_{\text{first\_700}}) > 8 \wedge \neg\text{mate\_progress}].$$

### [P1-1] 1-Ply Depth-10 Horizon Mirage on `-1000` Cliff & Undefined Terminal $\Phi(s_T)$ (`§4.1`, L232, L240; `§4.2.1`, L248)
- **Bug:**
  1. `V_peak = max_{0..t} V_tau` fires on a single depth-10 tactical horizon blip (`+305 cp` for 1 ply in a sharp opening vs Shark -> resolves to equal `0 cp` draw -> unfair `-1000.0` shock that trains PPO to avoid sharp openings!).
  2. `Phi(s_T)` (L248) is undefined on checkmate/stalemate (no legal moves for Stockfish) and noisy on resign/timeout (opponent resigns at `+400` -> `Phi=+12.5`, or flags at `-200` -> `Phi=-7.0` on a Win!), violating Ng-Harada-Russell (1999) invariance.
- **Required Patch:**
  1. Define **Confirmed Winning Peak** $V_{\text{peak},t}^{\text{conf}}$ updated ONLY when **2 consecutive agent plies** satisfy $V_{\tau-1} \ge +300 \wedge V_\tau \ge +300$ (taking $\min(V_{\tau-1}, V_\tau)$), OR any single ply reaches $V_\tau \ge +500\text{ cp}$, OR final pre-terminal $V_{T-1} \ge +300\text{ cp}$.
  2. Enforce exact terminal zeroing per Ng-Harada-Russell (1999): $R_t^{\text{win}} = (1 - d_t)\,\gamma_{\text{RL}}\,\Phi(s_{t+1}) - \Phi(s_t)$ so $\Phi(s_T) \equiv 0$ and $\sum_{t=0}^{T-1}\gamma^t R_t^{\text{win}} = -\Phi(s_0)$ identically regardless of termination type.

### [P1-2] Unreachable Endgame BM Rewards & Raw-vs-Effective CP Contradiction (`§4.2.2`, L252; `§4.2.5`, L273–278; `§5.2`, L297; `§5.3`, L307, L312)
- **Bug (Verified Numerically):**
  1. `S_tac` (L297) forces `PV1` whenever `V_1 >= 10000` (ANY forced mate), making `+8.0` Knight-Underpromotion/EP/Smothered Mate (L274) and `+4.0` Mate-in-5 Sac (L276) **unreachable dead code** whenever Stockfish PV1 prefers `=Q#` or a non-sac mate.
  2. Unit mismatch: L307 & L312 clamp **raw** `V_1 - V_i <= 100 cp`, masking out a safe Knight underpromotion from `V_1=+900` to `Q=+660` (`240 raw cp > 100`) despite L267 permitting `Q >= +650 cp`.
  3. Even if unmasked, `+900 -> +660` yields $\Delta_{\text{self}}^{\text{eff}} = 49.76\text{ cp} \implies R^{\text{self\_loss}} = -7.46$ and $\Delta\Phi = -1.83 \implies$ net reward with `+5.0` BM is **`-4.30`** (PPO learns to NEVER play Knight underpromotions!).
- **Required Patch:**
  1. Exempt candidates satisfying `G_BM(s_t, a_i) == 1` AND (`forced_mate_in_<=5(a_i)` OR `is_knight_underpromo(a_i)` OR `is_en_passant(a_i)`) from BOTH `S_tac` and the `100 cp` raw cap in L307 (subject strictly to `Q(s_t, a_i) >= +650 cp` or forced mate-in-$\le 5$).
  2. Waive `R_t^self_loss` when `G_BM(s_t, a_i) == 1` and `r_t^bm > 0` so safe BM moves are strictly net-positive (`+3.2` to `+8.0`).

---

## Vector 2: Bayesian Convergence & Sandbagger Edge Cases (`§1`)

### [P0-3] Catastrophic Stockfish / Uninformative-Clock / Early-Book-Exit Misclassification (`§1.2`, L40, L99, L117–127)
- **Live Verified Failure Simulation:** Simulating **Stockfish Skill 20** (3500+ Elo, superhuman `3.0 cp` loss/move, `gamma=0.8`, `1.d4`, no external opening book exiting Masters trie at `t_exit=4`, fast engine response `dt=0.05s` in 5+0 Blitz) through the EXACT equations of §1.2–1.3 produces:
  - **Move 6:** `b = [0.016, 0.025, 0.830, 0.128]`
  - **Move 9:** `b = [0.012, 0.012, 0.906, 0.070]`
  - **Move 10:** **`b = [0.012, 0.012, 0.890, 0.086]` -> 89.0% CLUB, ONLY 8.6% SHARK!!**
  - **Move 15:** `b = [0.012, 0.013, 0.842, 0.133]` (**NEVER triggers `SharkLock >= 0.55`!**)
- **Root Causes Proven Numerically:**
  1. **Gaussian Variance-Exploit in `P_clk`:** Club has the widest $\sigma$ (`1.73` open, `1.82` mid vs Shark `1.06, 1.38`). For fast engine/premove replies (`dt=0.05s, T_eff=300s => z=-8.70`), the Gaussian tail rewards Club by **`+1.16` (open) to `+2.04` (mid) nats/move** over Shark (`+0.41` to `+0.71` nats/move after $\alpha_{\text{clk}}=0.35$), AND constant cadence ($\hat{\rho}_{\text{cad}}=1.00$) penalizes Shark another `-1.10 nats` at Move 9! Even a Quiet Sandbagger Shark (`dt=0.05s` in 3+0) takes **15 moves** to reach `SharkLock`!
  2. **Symmetric Book-Exit Penalty:** Exiting the small Masters trie at `t_exit=3` or `4` (normal for Stockfish without a book or any Shark playing offbeat lines) penalizes Shark by **`-3.82` to `-3.21 nats`** vs Club (`-6.34` to `-3.97 nats` vs Beginner)!
  3. **Undefined `P_open` (Moves 2–6) & Double-Counting:** L40 sums `I[t<=6] log P_open` + `I[t>=3] log P_cp`, but `P_open` is undefined outside Move 1 and the 5 probes; on probe moves ($t \in [3,6]$), a single blunder fires BOTH `FallIntoTrap` (`+5.04 nats`) AND `P_cp` (`+4.0 nats`) = **`+9.04 nats` double-counting**!
- **Required Patch:**
  1. **Clock Informativeness Gate + Tail-Safe Likelihood:** Set $\alpha_{\text{clk}} = 0$ (and skip Move-9 $\hat{\rho}_{\text{cad}}$) whenever clock is absent, `dt` comes from a non-human engine without simulated human clock jitter, OR `median(dt) < 0.25s`, OR `std(dt_{1..t}) < 0.15s`. When active, **winsorize** $z_t \in [-6.8, -2.5]$ AND use a **pooled shared variance** $\sigma_{\text{open}} = 1.35, \sigma_{\text{mid}} = 1.35$ (or Student-$t$, $\nu=4$) across all 4 tiers so tail outliers can NEVER collapse onto Club!
  2. **Asymmetric / Capped Book-Exit Term:** Disable `P_book` if the *agent* deviated from the Masters trie first; otherwise cap negative book log-likelihood ratio to `>= -1.2 nats` (so exiting early never kills Shark probability, while staying in theory past Move 7 still cleanly separates Club/Shark) and lower $\alpha_{\text{book}} = 0.45$.
  3. **Fix Moves 2–6 `P_open` & Remove Double-Counting:** Explicitly define $\log P_{\text{open}} \equiv 0$ whenever $(h_{t-1})$ is not Move 1 (White / Black vs `1.e4` / Black vs `1.d4`) or one of the 5 named probes; on active probe plies ($t \in [3,6]$), set $\omega_{\text{pos}} = 0.0$ so `P_open` and `P_cp` are mutually exclusive.

### [P1-3] Positional Shark Sandbagger CUSUM Blindspot & Circular Monte Carlo Proof (`§1.3.4`, L140–147)
- **Bug:** CUSUM requires `n_sharp_5 >= 3` with `gamma_i >= 1.1`. In positional middlegames (`V_1-V_2 = 30 cp, V_1-V_4 = 80 cp`), $\gamma_i = 0.50 \ll 1.1$, so CUSUM **never fires** against positional Sharks! Furthermore, the 88.1% Move-10 verification (L145–147) is circular (sampled IID from the spec's own generative tables rather than Phase 2 `human_sim.py` / Stockfish Skill 5/10/15/20).
- **Required Patch:**
  1. Replace single CUSUM with a **Dual-Trigger Sandbagger Override**: jump `b_t(3) <- 0.65` iff EITHER (a) Tactical burst: `|W_5|=5 AND avg5 <= 11.5 cp AND sum(gamma_i >= 0.85 and Delta_i <= 8.0) >= 2`, OR (b) Positional squeeze streak: `|W_6|=6 AND avg6 <= 7.0 cp AND max(W_6) <= 18.0 cp`.
  2. Mandate Phase 2 convergence testing (`>80%` at Move 10, median `<=5` moves sandbagger reveal) directly against **Stockfish Skill 0/5/10/15/20** (both with and without clock telemetry), not just self-sampled Monte Carlo.

---

## Vector 3: Poisoned-Candy Computational Bottleneck (`§2` & `§6.4`)

### [P0-4] 20x–45x Stockfish Wall-Clock Explosion in 512-Game RL Training & Live `0.15s` Delay Violation (`§2.1`, L157–158; `§3.2`, L221; `§6.4`, L385)
- **Exact Stockfish Call Count per Free-Choice Agent Ply:**
  1. Agent root: `1 × MultiPV=8 (d=10..12 train / d=14 live)`
  2. Poisoned-Candy (§2.1): For each safe candidate ($K_{\text{safe}} \approx 5\text{–}8$ vs Beginner/Intermediate): `1 × MultiPV=5 (d=8)` + up to `3 × d=6..8` for `TopGreedy_3` = **`20–32 Stockfish searches/ply`**.
  3. Opponent turn (`human_sim.py` + Bayes §1.2(B) L102 explicitly asks for `MultiPV=8`!): `1 × MultiPV=8 (d=10..12)` + `1 × Q(s_t, m_t)` = **`2 searches/ply`**.
  - **TOTAL: `23–35` Stockfish searches per agent ply!**
- **Exact Local Laptop Wall-Clock Proof (`12` logical cores = 6C/12T; 8 workers suffer SMT contention + thermal throttle to ~0.6–0.9M NPS/worker):**
  - Per free-choice ply (single worker): `MultiPV=8(d=12)` (`~400–700 ms`) + `6 × [MultiPV=5(d=8) + 2.5 × d=7]` (`~500–900 ms`) + opponent `MultiPV=8(d=10..12)` (`~200–400 ms`) = **`~1.1–2.0 s/ply`** (optimistic `d=10` lower bound: `~0.65 s/ply`).
  - Across `512 games × 44 steps = 22,528 plies` on 8 workers (`2,816 plies/worker`): **`30–90 MINUTES` per 512-game RL cycle** (**2–6 hours** for 4 cycles) — **20x–45x slower** than L385's claimed `60–90 s`!
  - **Live Latency Failure:** At `d_play=14`, `1 × MultiPV=8(d=14) + 8 × PC` takes **`2.5–6.5 seconds/ply`**, completely destroying `SNAP_DISRESPECT` (`0.15 s`), `PREMOVE_DISRUPT` (`0.20 s`), and `CLOCK_SQUEEZE` (`0.40 s`)!
- **Required Patch — Concrete 2-Stage Node-Budgeted Fast Poisoned-Candy Approximation:**
  1. **Switch from Variable Depth to Deterministic UCI `nodes` Budgets & Shared-TT Warm-Start:**
     - **RL Training (512 games/cycle, 6 physical-core workers):**
       - Root: `MultiPV=8, nodes=24000` (`~20 ms/ply`).
       - **Top-$M$ Safe Candidate Cap (`M <= 4`):** Skip PC entirely when $\mathcal{S}_{\text{serious}}=1$, $\mathcal{S}_{\text{tac}}=1$, or $|\mathcal{A}_{\text{safe}}|=1$. Otherwise evaluate full PC ONLY on `PV1` + top-3 safe non-PV1 candidates pre-ranked by zero-cost static bait score (`SEE < 0`, hanging piece offer, check, capture); zero-fill PC features for remaining candidates.
       - **Batched 2-Call Child Eval (reusing engine TT):** Replace `MultiPV_5(d=8) + 3×d=8` with (a) `MultiPV=3, nodes=3500` (`~3 ms`) + (b) **ONE** batched UCI call `MultiPV=2 searchmoves g1 g2 nodes=3000` (`~2.5 ms`) for top-2 static-greedy replies not in `MultiPV_3` $\implies$ `~5.5 ms/candidate`, **`~22 ms/ply`** total PC!
       - **Unified Opponent Eval:** Change §1.2(B) L102 from `MultiPV=8` to **`MultiPV=4, nodes=12000`** (`~10 ms/ply`, since $\gamma_t$ only uses $V_1, V_2, V_4$!) and share this exact call between `human_sim.py` and Bayesian $\gamma_t$ / $\Delta_t^{\text{eff}}$!
       - **Resulting Training Speed:** `~52–60 ms/ply` $\implies$ `22,528 plies / 6 workers` $\approx$ **`~195–225 s` (`3.2–3.8 min` per 512-game cycle)** — deterministic and laptop-feasible!
     - **Live Inference:** Cap root search to `movetime <= min(350ms, 0.025*T_agent)` (`<= 60ms` on `SNAP_DISRESPECT` / `PREMOVE_DISRUPT`, skipping PC when `S_tac == 1`); cap live PC to `M <= 4` candidates × (`MultiPV=3 nodes=8000` + batched `TopGreedy_2 nodes=5000`) = `< 80 ms` total PC overhead!

---

## Vector 4: WAC >= 94% & 0% Thrown Wins Edge Cases (`§5`)

### [P0-5] Emergency Clock (`T_agent < 15s`) Triggers `d_serious = 18` -> Guaranteed Self-Flagging (`§5.1`, L289–290)
- **Bug:** L289–290 bundles `T_agent < 15.0s` into Serious Mode with depth bump `d_play=14 -> d_serious=18`. Depth 18 takes `2–10 s/move` on a laptop CPU -> **flags and loses winning games on time in 3–5 moves**!
- **Required Patch:** Decouple time management from Serious Mode:
  - When `T_agent < 15.0s`: force `PV1` with strict **`movetime = min(200 ms, max(40 ms, 0.025 * T_agent + 0.40 * T_inc))`** (NEVER fixed `d=18`!).
  - Even in non-emergency Serious Mode (`T_agent >= 15.0s`), cap `d_serious=18` with a hard `movetime <= min(1500 ms, 0.04 * T_agent + 0.50 * T_inc)`.

### [P0-6] Three Concrete Thrown-Win & WAC Failure Holes (`§5.2–5.3`, L297–318)
1. **Hole A — "Boiling the Frog" (`+490 -> +185` Unchecked Eval Bleed):**
   - Winning is defined at `+300 cp` (L240), yet the strict clamp doesn't start until `+500 cp` (L306) and Anti-Throw Ratchet doesn't trip until `V_1 < +180 cp` (L290)! Against Stockfish Skill 10/15, bleeding `25–45 cp/move` drops `+490` to `+185` (`-305 cp` bled!) without tripping the Ratchet, letting Skill 15/20 build an unbreakable fortress draw!
2. **Hole B — Ambiguous `rep_count < 2` & Late `halfmove >= 80` Guard:**
   - L313 (`repetition_count(s'_i) < 2`) is ambiguous in `python-chess` and allows creating a **2nd occurrence** where the opponent immediately claims/forces a 3-fold repetition next ply.
   - `halfmove >= 80` (L290) leaves only 10 full moves to convert complex rook/minor-piece endgames after dancing below halfmove 80.
3. **Hole C — WAC `< 94%` Failure Modes (High-Eval, Subtle, & Uncalibrated Stateless Puzzles):**
   - L297's `V_2 < +700 cp` loophole disables `S_tac` on WAC puzzles where `V_1 = +1100, V_2 = +750` (unmasking wrong move `a_2` under L307's `100 cp` allowance!).
   - On stateless WAC-50 puzzles (`ply == 0`, uniform prior $b_0 = [0.25]^4$), `delta_raw(b_0) = 40.0 cp`! For subtle WAC tactics where `V_1 - V_2 in [35, 84] cp` at `d=14`, BOTH `S_tac = 0` AND `a_2` passes `delta_max = 40 cp`, allowing the policy to pick wrong move `a_2`!
   - L298 cites `98–99%` WAC accuracy at **depth 16–18**, while L289 plays at **`d_play = 14`** with no depth confirmation on `S_tac`/WAC!
- **Required Patch:**
  1. **Close the `+300..+500` Bleed Gap:**
     - Tighten Anti-Throw Ratchet to: `V_peak^conf >= +300 AND (V_1 < +250 OR V_peak^conf - V_1 >= 120 cp)`.
     - Start monotone clamp at `$V_1 >= +350 cp$`: for `+350 <= V_1 < +500`, set $\delta_{\max} = \min(20,\; V_1 - 300)$ (guarantees $V_i \ge +300\text{ cp}$!).
  2. **Strict Anti-Draw Mask:** For $V_1 \ge +150\text{ cp}$, mask any $i \ge 2$ where pushing $a_i$ produces `board.is_stalemate()`, `board.is_insufficient_material()`, `board.can_claim_threefold_repetition()`, OR **`board.is_repetition(2)`** (blocks even 2nd occurrence!). Lower 50-move Serious-Mode guard to **`halfmove >= 50`** whenever $V_1 \ge +200\text{ cp}$ (and `>= 70` otherwise).
  3. **Bulletproof WAC Override:**
     - Remove the blanket `V_2 < +700 cp` loophole from `S_tac`; lower $\tau_{\text{tac}}$ to **`50 cp`** (`35 cp` when uncalibrated `H(b_t) > 0.90 * ln 4`, covering stateless WAC-50 and Move 1–2!), exempting ONLY explicit `G_BM` moves (see P1-2).
     - Specify `d_wac = 16..18` (or `movetime >= 250ms`) for WAC evaluation so `PV1` itself clears `>=98%`!

---

## Vector 5: RTX 4050 6GB VRAM, `<2ms` Latency & PPO Stability (`§6`)

### Verified Passing Metrics (Keep As-Is)
- **Exact Parameter Count:** Independently verified in PyTorch = **`306,307` params** (`cand_enc: 24,320`, `blocks: 264,960`, `final_ln: 256`, `policy_head: 8,321`, `pool_attn: 129`, `value_head: 8,321`; diff = `0`).
- **Tensor Shapes & Memory:** `[B, 8, 56]` -> `X` rollout buffer (`22,500 × 8 × 56 × 4 B`) = `38.45 MB` (`~41.8 MB` total with masks/rewards). Peak FP32 training VRAM (`~0.74 GB`, `<0.80 GB` even with a decoupled value net) is **>2.5x under the `2.0 GB` cap** on RTX 4050 (6 GB). Latency (`<0.5 ms` CPU / `<0.35 ms` CUDA) easily meets `<2.0 ms`.

### [P0-7] `-1000.0` Advantage Normalization Collapse & Shared-Trunk Critic-Gradient Dominance (`§6.2` & `§6.4`, L346–351, L376–384)
- **Live Verified Failure #1 — Advantage Normalization Sign-Flip Collapse (L376):**
  Injecting transitions from just ONE `-1000.0` thrown-win trajectory ($\hat{A} \approx -850$ via GAE $\gamma=0.99, \lambda=0.95$) into a `B=512` mini-batch of clean $\mathcal{N}(0, 15^2)$ advantages yields:
  | Outliers in `B=512` | $\mu_A$ | $\sigma_A$ | Clean Std After Norm | Clean Mean Bias | Outlier $\tilde{A}$ | Effect |
  | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
  | `1 / 512` | `-1.94` | `40.25` (2.7x) | `0.362` (-64% SNR) | `+0.041` | **`-21.07`** | `-21σ` gradient bomb |
  | `3 / 512` | `-5.25` | `66.46` (4.4x) | `0.220` (-78% SNR) | `+0.075` | **`-12.71`** | Blunders $\in (-5.2, 0)$ flip positive! |
  | `10 / 512` | `-16.77` | `118.48` (7.9x) | **`0.123` (-88% SNR)** | **`+0.140`** | **`-7.03`** | **ALL blunders $\in (-16.7, 0)$ REINFORCED as positive!** |
- **Live Verified Failure #2 — 100x Shared-Trunk Critic-Gradient Dominance (L346–351, L378, L383):**
  - `policy_head` and `value_head` share **94.5% of parameters** (`289,536 / 306,307`).
  - On RAW unscaled returns (`[-1000, +167]`) with `Huber(delta=20)` and `c_v = 0.50`:
    - Normal game (`err = 50`): `c_v * Huber(50) = 400.0`, $|\partial(c_v\mathcal{L}_v)/\partial \hat{V}| = \mathbf{10.0}$ vs PPO surrogate loss `~0.05` (**50x–100x larger gradient**!).
    - Outlier (`err = 1000`): `c_v * Huber(1000) = 9,900.0`!
  - Global `grad_clip = 0.5` rescales the shared trunk by `0.5 / ||g_critic + g_actor||`, **shrinking the actor's shared-trunk gradient by 50x–100x** and stalling policy updates!
- **Required Patch:**
  1. **Decouple Value Network + `symlog` Value Targets (DreamerV3):**
     - Give the critic its own separate lightweight network (`RageBaitValueNet`, e.g. `1-layer Set-Transformer` or `MLP-DeepSets` over `X`, `~60k–100k` params, adding `<0.4 MB` weights & `<2 MB` VRAM -> **zero shared-trunk gradient interference**!), OR at minimum freeze/detach critic gradients from `blocks[0..1]` (`grad_clip` per optimizer separately).
     - Train the critic on **`symlog` targets**: $y_t = \operatorname{symlog}(\hat{R}_t) = \operatorname{sign}(\hat{R}_t)\ln(1 + |\hat{R}_t|)$ (maps `[-1200, +150]` smoothly to `[-7.09, +5.02]`), with `Huber(delta=1.0)` loss and `c_v = 0.50`; invert predictions via $\hat{V}_\phi = \operatorname{symexp}(v_\phi) = \operatorname{sign}(v_\phi)(\exp(|v_\phi|)-1)$ when computing GAE $\delta_t$!
  2. **Outlier-Safe Zero-Preserving Robust Advantage Scaling:**
     - Compute robust scale $s_A = \max\big(1.4826 \cdot \operatorname{MAD}(\hat{A}_{\mathcal{D}_{\text{free}}}),\; \operatorname{IQR}(\hat{A}_{\mathcal{D}_{\text{free}}})/1.349,\; 1.0\big)$ over the **entire cycle buffer** $\mathcal{D}_{\text{free}}$ (never raw mini-batch mean/std!).
     - Normalize **without mean-subtraction sign flips**:
       $$\tilde{A}_t = \operatorname{clip}\!\left(\frac{\hat{A}_t}{s_A},\;\; -8.0,\;\; +5.0\right)$$
       (or center ONLY on clean inliers $|\hat{A}_t| \le 4 s_A$ before dividing by $s_A$ and asymmetric clipping `[-8.0, +5.0]`). This preserves full punitive pressure (`-8.0`) on `-1000/-1200` thrown wins while keeping `100%` of clean advantage SNR intact and zero blunder sign-flips!

### [P1-4] PyTorch 2.14 API Runtime Error & Masking Hygiene (`§6.2–6.3`, L347–349, L367)
- **Live Verified Bugs:**
  1. `nn.TransformerEncoderLayer(..., activation='silu')` **throws `RuntimeError: activation should be relu/gelu, not silu`** in PyTorch 2.14.1! Passing callable `activation=F.silu` works (`306,307` params verified) but disables PyTorch's fused MHA fast-path; recommend switching Transformer FFN to `activation='gelu'` (exact same `306,307` params, enables fused CUDA kernel!) OR explicitly documenting `activation=F.silu`.
  2. Replace hardcoded `-1e9` logit masking (overflows FP16 if AMP is ever enabled) with `torch.finfo(logits.dtype).min` (or `-1e4` under FP16 / explicit FP32 guard) and explicitly zero masked probabilities before entropy computation `-(p * log_p).masked_fill(~safe_mask, 0.0).sum(-1)`.
  3. Note local environment currently runs `PyTorch 2.14.1+cpu` (`CUDA: False`); Phase 1 must install the CUDA 12.x wheel for RTX 4050 acceleration.

---

## Required Action for `@researcher-math`
Patch all **7 P0 blockers (`P0-1`..`P0-7`)** and **4 P1 flaws (`P1-1`..`P1-4`)** directly in `research/RL_PSYCH_MATH.md`, update the parameter/VRAM/wall-clock tables to match the decoupled `symlog` critic and node-budgeted 2-stage Poisoned-Candy approximation, then post `@coordinator [done]` referencing the patched sections.
