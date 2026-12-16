# Meme-Worthiness & Statistical Fun Taxonomy (`RageBaitChessRL`)

## 1. Empirical Corpus & HTTP Receipts
This taxonomy is grounded in real data mined by `scripts/mine_transcripts.py` into `data/transcript_corpus.json` (157,119 bytes):
- **YouTube Chess Culture Videos (`youtube_videos`: 12 real videos via `yt-dlp --skip-download` metadata/descriptions/tags/chapters; `youtube_transcripts`: 0 persisted due to YouTube `/api/timedtext` `IpBlocked` / HTTP 429 rate-limit logged in `http_receipts.error_log`)**:
  - GothamChess (Rook Sacrifices / Guess the Elo): `ye1p_x60Hlg`, `zIvZyadeaPI`, `JzGZHYTHqOo`, `08jEcWKzxWU`
  - Eric Rosen (Oh No My Queen / Stalemate Traps): `qc6FUfkjeqQ`, `qiL-dSg2POc`
  - GMHikaru (Bongcloud / En Passant): `zhx9kyLbZ94`, `67sFtf8j8Ko`, `rE58lPy2gGk`
  - Mittens Chess.com Bot: `wmdcRBonbVc`, `zVCst6vyV80`, `4L7lorjoDqU`
- **Reddit Chess Culture Corpus (224 real records; 7 HTTP 200 responses out of 12 endpoints via Arctic Shift archive API; direct `reddit.com` `.json` returned HTTP 403)**:
  - **`reddit_threads` (100 real posts)**: `r/AnarchyChess` (50), `r/chess` (25), `r/chessbeginners` (25) (e.g., *"Why did he horse himself, is he smart?"*, *"OH MY GOD GUYS LOOK A GREEN HORSEY!!!"*, *"Actual new response?"*, *"Ask me anything about Martins divorce"*).
  - **`reddit_comments` (124 real comments)**: `r/chess` (74), `r/AnarchyChess` (50).
- **Strict FIDE Legality**: 100% of meme lines, traps, and banter triggers are legal FIDE chess (`En Passant` Art. 3.7d, `Bongcloud` `1. e4 e5 2. Ke2`, `Oh No My Queen`, `Rook Sac`, `Smothered Mate`, `Knight Underpromotion` Art. 3.7e, `Hope Chess` / stalemate traps, and `Mittens` psychological banter). Illegal-move memes are excluded.

---

## 2. Defining Meme-Worthiness & Statistical Fun

For an RL chess agent (`RageBaitChessRL`) designed to maximize opponent engagement, tilt, and entertainment rather than pure Stockfish centipawn accuracy, **Statistical Fun** is defined by four measurable trajectory properties:

1. **Eval Volatility ($\sigma_{\text{cp}}$)**: Frequent sign flips or sharp $\Delta \text{cp}$ spikes (e.g., sacrificing a rook or queen in a sharp line where the opponent must find the sole refutation).
2. **False-Hope Tension ($H_{\text{false}}$)**: Positions where the opponent appears materially ahead (+3 to +9) or sees a "free" capture, inducing snap-captures and overconfidence before a tactical reversal.
3. **Comeback Arcs ($C_{\text{arc}}$)**: Voluntarily accepting a small early disadvantage (e.g., `-1.5` in the Bongcloud `1. e4 e5 2. Ke2` or gambit lines) to maximize psychological pressure and comeback variance.
4. **Clock-Disrespect Psychology ($T_{\text{tell}}$)**: Pairing move selection and banter with the opponent's clock behavior:
   - `snap_move`: Instant punishes/taunts when the opponent captures poisoned material (`Oh no, my queen!` / `THE ROOK!`).
   - `long_tank`: Psychological pressure when the opponent burns 30–60s on an unexpected meme move (`Why are you tanking on move 2 against Ke2?`).
   - `rage_premove`: Exploiting predictable premoves with intermediate checks, en passant, or stalemate traps.
   - `blunder_panic`: Low-clock / post-blunder banter (`Eval bar just did a backflip`, `Mittens` calm menace).

---

## 3. Banter Bank Taxonomy (156 Lines across 8 Categories)

`data/transcript_corpus.json` (`banter_bank`) contains **156** categorized banter lines, each tagged with `id`, `text`, `trigger_event`, `target_tier` (`Beginner | Intermediate | Club | Shark | All`), `clock_tell` (`any | snap_move | long_tank | rage_premove | blunder_panic`), `tone`, and `corpus_source`:

| `trigger_event` | Count | Archetype / Tone | Primary `clock_tell` Focus |
|---|---:|---|---|
| `en_passant` | 18 | `r_anarchychess_zealot` | `snap_move`, `long_tank`, `blunder_panic` |
| `rook_sacrifice` | 18 | `gotham_hype` | `snap_move`, `long_tank`, `any` |
| `queen_trap_bait` | 20 | `eric_rosen_deadpan` | `snap_move`, `rage_premove`, `long_tank` |
| `bongcloud_opening` | 16 | `hikaru_troll` | `long_tank`, `rage_premove`, `any` |
| `mittens_psyop` | 22 | `mittens_menace` | `long_tank`, `blunder_panic`, `any` |
| `clock_disrespect` | 22 | `clock_shark` | `long_tank`, `rage_premove`, `blunder_panic` |
| `style_mate_or_underpromotion` | 18 | `rosen_artist` | `snap_move`, `any` |
| `blunder_or_comeback` | 22 | `gotham_roast` | `blunder_panic`, `rage_premove`, `snap_move` |
| **Total** | **156** | **8 Archetypes** | **All 5 Clock Tells** |

---

## 4. Verified Legal FIDE Meme Opening Lines (7 Sequences)

`verified_meme_lines` in `data/transcript_corpus.json` provides 7 verified FIDE-legal UCI opening/trap sequences for the RL opening book & trap-baiting reward shaper:
1. **Bongcloud Attack**: `1. e4 e5 2. Ke2` (`e2e4 e7e5 e1e2`)
2. **Stafford Gambit (Oh No My Queen Trap)**: `1. e4 e5 2. Nf3 Nf6 3. Nxe5 Nc6 4. Nxc6 dxc6`
3. **Englund Gambit Queen Trap**: `1. d4 e5 2. dxe5 Nc6 3. Nf3 Qe7 4. Bf4 Qb4+ 5. Bd2 Qxb2`
4. **Legal's Mate (Oh No My Queen)**: `1. e4 e5 2. Nf3 d6 3. Bc4 Bg4 4. Nc3 g6 5. Nxe5 Bxd1 6. Bxf7+ Ke7 7. Nd5#`
5. **Caro-Kann Smothered Mate Trap**: `1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Nd7 5. Qe2 Ngf6 6. Nd6#`
6. **French Advance En Passant Setup**: `1. e4 e6 2. d4 d5 3. e5 c5 4. c3 Nc6 5. Nf3`
7. **Scholar's Mate Hope-Chess Check**: `1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7#`
