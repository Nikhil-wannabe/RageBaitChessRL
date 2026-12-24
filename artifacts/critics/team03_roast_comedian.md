# Team 03 Roast Comedian Audit (`@c03-roast-comedian`)

Target: `c:\Users\nkris\Downloads\RageBaitChessRL` (`data/humiliation_corpus.json` [350 lines], `data/transcript_corpus.json` [156 `banter_bank` lines], `src/banter.py`, plus dispatch/slot integration in `src/ragebait_agent.py`, `src/config.py`, `server.py`).
Severity summary: **P0: 4 | P1: 5 | P2: 2** (11 tickets total).

---

## 1. Surgical Tickets

`C03R-01` | **P0** | `data/humiliation_corpus.json:1970,2372,1222` + `data/transcript_corpus.json:3630` + `src/ragebait_agent.py:99-108,1733-1736,1775-1793` | **Slot Owner Inversion, Ply-1 Self-Roast & Broken POV.** `_BOT_ACTION_TRIGGERS` binds `{piece}`/`{square}` to the *bot's* moving piece (`ragebait_agent.py:1782-1785`), yet `check_delivered_17` (`L1970`) and `checkmate_execution_08` (`L2372`) address `"your {piece} on {square}"`. Executed repro: bot `Qh5+` -> `"Check with Qh5+, and your Queen on h5 cannot even help."`; bot `Qd2#` -> `"Checkmate on Qd2#. Tell your Queen on d2 it can go back in the box."` On ply 1 (White bot moves first, `last_opp_move_san=None`), `ragebait_agent.py:1733-1736,1787` falls back to `bot_move_san` and roasts its *own* `1. e4` (`opening_shame_04` -> `"You really queued up just to play e4 like a certified Intermediate tourist."`). Two entries break 1st-person POV: `humiliation_corpus.json:1222` (`missed_mate_19`: `"Your opponent's king was begging..."`) and `transcript_corpus.json:3630` (`bn_139`: `"Never resign! Your opponent is also human."` — factually false for an AI bot and encourages opponent not to resign). | Rewrite `check_delivered_17`, `checkmate_execution_08`, `missed_mate_19`, and `bn_139` (see Section 3); disallow opponent-possessive `"your {piece}"` templates in `_BOT_ACTION_TRIGGERS`; guard `opening_shame` in `ragebait_agent.py:1733` with `if ply <= 8 and self.last_opp_move_san:`.

`C03R-02` | **P0** | `src/banter.py:29-36,309-350` + `src/config.py:544` | **40-Move Dedup Exhausts 25-Line Triggers & Cross-Leaks Wrong Triggers / Contradictory Clock Tells.** `BANTER_DEDUP_WINDOW = 40`, yet every `humiliation_corpus.json` trigger holds 25 lines and `transcript_corpus.json` triggers hold 16–22 lines. In `select_banter` Pass 1 (`banter.py:340-350`), exhausting a trigger's 25 fresh lines drops straight into `_GENERIC_FALLBACK_TRIGGERS` (`mittens_psyop` first!). Executed repro: 30x `checkmate_execution` leaked 5 wrong-trigger lines starting at call #26 (`mittens_psyop`/`bn_075`: `"Purr... your king looks cold over there."`, `bn_094`: `"Meow. Good game, human."`); 30x `blunder_200cp` leaked `mittens_psyop` at call #26. Furthermore, `tier_chain` relaxes `clock_tell` to `None` (`banter.py:314,319,327`), causing direct clock-tell lies. Executed repro: `clock_disrespect(Beginner, rage_premove)` emitted `bn_098` (`clock_tell="long_tank"`: `"You are burning your clock on a forced recapture."`) on call #6 after a premove. | (1) Expand frequent triggers (`inaccuracy_20cp`, `mistake_80cp`, `blunder_200cp`, `check_delivered`, `quiet_move_taunt`) to >= 40 lines; (2) for high-priority triggers (`checkmate_execution`, `bm_promotion_farm`, `underpromotion_bm`, `multi_queen_bm`, `missed_mate`, `hung_piece`, `blunder_200cp`, `serious_mode_activated`, `resignation`), NEVER fall into unrelated `_GENERIC_FALLBACK_TRIGGERS` — pick the least-recently-used line within the same trigger instead; (3) never cross-match opposite clock tells (`rage_premove` <-> `long_tank`): restrict fallback `clock_tell` to `(clock_tell, "any")` only.

`C03R-03` | **P0** | `data/humiliation_corpus.json:122,186` + `data/transcript_corpus.json:2460` + `src/banter.py:193-195` | **Guardrail Leaks: Slur/Profanity in Shipped Corpus JSON, Off-Brand Meme, Under-Scoped Validator.** `data/humiliation_corpus.json:186` (`mined_receipts.mined_snippets[21]`) ships an unredacted Reddit rant containing profanity + ableist slur (`"fuck this stupid game... its retarded"`), and `L122` ships `"Am I gay or am I stupid?"`. `data/transcript_corpus.json:2460` (`bn_009`, `en_passant`) says `"Brick check: you actually played it. Respect."` (references the crude r/AnarchyChess anatomical meme AND praises the opponent). `BanterEngine._validate_no_icbm` (`banter.py:193-195`) only blocks substring `"icbm"`, ignoring other illegal-move memes (`knook`, `il vaticano`, `siberian swipe`, `omnipotent`) and slurs/self-harm strings. | Strip raw unredacted `mined_snippets` (or scrub `L122,L186`) from shipped `data/humiliation_corpus.json`; replace `bn_009` with a FIDE-legal en passant roast; generalize `_validate_no_icbm` into `_validate_guardrails` blocking illegal-move memes (`icbm`, `knook`, `vaticano`, `siberian swipe`, `omnipotent`) plus slur/self-harm regexes.

`C03R-04` | **P0** | `data/humiliation_corpus.json:351-2475` (esp. `L2178-2325`, `L2330-2475`) | **AI-Slop / Polite Golf-Announcer Rot & 0.57% Contraction Rate.** Only **2/350 (0.57%)** lines in `humiliation_corpus.json` and **4/156 (2.6%)** in `transcript_corpus.json` use contractions; **54/506** lines use stiff uncontracted phrasing (`I am`, `I will`, `do not`, `cannot`, `let us`). **22 humiliation lines** are polite/apologetic/corporate (`Thank you`, `Thanks`, `Congratulations`, `I respect`, `I almost feel guilty`, `I hope you learned`, `Please review`, `Better luck in the next lobby`, `ending this professionally`), and **39 humiliation lines** use sterile announcer/stock-LLM filler: e.g. `checkmate_execution_09` (`L2378`: `"Executed with {move_san}: checkmate, zero doubt, full humiliation."`), `checkmate_execution_01` (`L2330`: `"Clean, legal, and completely unavoidable."`), `checkmate_execution_17` (`L2426`: `"A certified {inferred_tier}-level educational experience."`), `checkmate_execution_18` (`L2432`: `"board cleared, lesson delivered."`), `checkmate_execution_19` (`L2438`: `"I hope you learned at least one new defensive pattern."`), `serious_mode_activated_17` (`L2274`: `"I respect the stubbornness, so I am ending this professionally."`), `serious_mode_activated_22` (`L2304`: `"Thank you for making this interesting—now watch it get clinical."`), plus stock ChatGPT clichés (`museum of bad habits` L354, `plain toast at a steakhouse` L480, `crime scene` L864, `seen from orbit` L882, `witness protection` L918, `woodchipper` L936, `snowflake in July` L1004, `performance art` L1100, `comedy in two acts` L1550, `chef's kiss` L1696, `poked the bear` L2322, nonsensical `"first-week move in FIDE history"` L408, clunky `"mate-in-front-of-your-face"` L1192). | Overhaul all flagged lines in Section 2 using the contractions-first, sub-18-word, chess-concrete blueprints in Section 3; ban corporate/polite praise (`Thank you`, `Congratulations`, `I respect`, `I hope you learned`, `Better luck`, `professionally`, `clinical`, `zero doubt`, `full humiliation`, `Let us`, `Serious mode`).

`C03R-05` | **P1** | `data/humiliation_corpus.json` (93+ lines) + `src/banter.py:74-83,105-145` | **Awkward Slot Phrasing, Eval-Sign Collisions & Default-Slot Gibberish.** **52 lines** treat SAN move notation as a square/vehicle via `"on {move_san}"` (41x) or `"via {move_san}"` (11x). Executed repros: `bm_promotion_farm_01` (`L2026`) -> `"Promoting to a Knight on e8=N#—because a regular win felt too polite."`; `bm_promotion_farm_12` (`L2092`) `"down {eval_pawns}"` -> `"That Queen on e8=Q is what happens when you play on down +9.5."` (positive bot eval collides with `"down"`!); `blunder_200cp_16` (`L900`) & `poisoned_candy_accepted_09` (`L1770`) -> `"for minus 450 centipawns"`; `bm_promotion_farm_13` (`L2098`) `"{promo_piece}s"` brittle plural; `rage_premove_01` (`L1570`) with `think_sec=1.0` -> `"1.0 seconds?"` (plural bug). When slots are missing, `_SLOT_DEFAULTS` (`banter.py:74-83`) renders gibberish: `hung_piece_01` -> `"Your piece on the board is completely undefended."`, `passive_retreat_01` -> `"Retreating your piece to the board with that move"`, `opening_shame_01` -> `"that move? That opening..."` (lowercase start), `rage_premove_01` -> `"1.5 seconds? Instant rage premove that move"` (`1.5s` is not a premove!). | Replace `"on {move_san}"`/`"via {move_san}"` with natural SAN placement (`"{move_san}?"`, `"after {move_san}"`, `"playing {move_san}"`); fix `bm_promotion_farm_12` `"down {eval_pawns}"` -> `"at {eval_pawns}"`; render `{think_sec}s` (e.g. `0.4s`, `1.0s`) instead of `"{think_sec} seconds"`; in `select_banter`, filter out templates requiring `{piece}`, `{square}`, or `{move_san}` whenever those keys are absent/defaulted in `slots`.

`C03R-06` | **P1** | `data/humiliation_corpus.json` (44 `centipawn` + 37 `{inferred_tier}` + 33 em-dash lines) | **Cliché Crutches, Engine-Nerd Jargon & Repetitive Opener Templates.** `humiliation_corpus.json` repeats `"centipawn(s)"` **44 times** (sounds like a Stockfish debug log, not a comedian), `"{inferred_tier}-level"` **36 times** (`"certified {inferred_tier}-level"` **14 times** across 11 triggers), `"donation/donate/charity/gift"` **14 times**, `"em-dash (—)"` **33 times**, and `"Keep <verb>ing"` **9 times**. Dominant robotic openers: `"{move_san} is ..."` (14x), `"That {move_san} ..."` (13x), `"You had ..."` (11x), `"Your {piece} on ..."` (8x), `"Playing {move_san} ..."` (8x), `"You spent {think_sec} ..."` (6x), `"Thank you for ..."` (5x), `"Check on {move_san}."` (4x), `"Checkmate on {move_san}."` (4x). | Cap `"centipawn"` at <= 3 lines corpus-wide (use `{eval_pawns}` or material/board imagery); delete `"certified"` and `"-level"` suffixes (`"{inferred_tier}"` max 1–2 organic uses per trigger); add a corpus lint check enforcing <= 2 identical 2-word openers per trigger and <= 15% em-dash rate.

`C03R-07` | **P1** | `src/ragebait_agent.py:1451-1453,1687-1765,1801` + `server.py:762-776` + `src/config.py:523-538` | **Missing/Thin Triggers, Promotion Mislabel, Repeat Serious-Mode Spam & 90% Chatter Fatigue.** (1) **Zero `resignation` trigger**: `server.py:762-776` handles `/api/resign` with no banter. (2) **Zero `quiet_move_taunt` trigger**: `ragebait_agent.py:1453` dumps every quiet move into `"mittens_psyop"` (cat `"Meow/Purr"` spam). (3) **`underpromotion_bm` vs `multi_queen_bm` conflated** inside `bm_promotion_farm`, AND `ragebait_agent.py:1801` hardcodes `promo_piece = "Knight" if chosen_move.promotion == chess.KNIGHT else "Queen"` — mislabeling Bishop/Rook underpromotions as `"Queen"`! (4) **Zero `clock_panic` / `opening_blunder` triggers**, while transcript triggers `rook_sacrifice` (18), `clock_disrespect` (22), `blunder_or_comeback` (22) are never selected directly by `_select_banter_trigger`. (5) `ragebait_agent.py:1741-1742` re-fires `serious_mode_activated` on *every* quiet move after serious mode turns on (announcing `"Playtime just ended"` / `"Serious mode online"` 10+ times per game!). (6) `_should_emit_banter` (`L1753-1764`) forces an **88–93% emission rate** with zero cooldown, exhausting triggers and drowning big moments in chatter. | Add `resignation`, `quiet_move_taunt`, `underpromotion_bm`, `multi_queen_bm`, `clock_panic`, `opening_blunder` to `config.py` + `humiliation_corpus.json`; emit `resignation` banter in `server.py:769`; map all 4 FIDE promotions (`KNIGHT`/`BISHOP`/`ROOK`/`QUEEN`) in `ragebait_agent.py:1801`; stop re-firing `serious_mode_activated` at `L1741-1742` (route post-activation quiet moves to `quiet_move_taunt` with `mood="serious"`); wire `rook_sacrifice` & `clock_panic`; add a 2-ply low-priority banter cooldown (45–60% quiet rate, 100% high-priority rate).

`C03R-08` | **P1** | `data/transcript_corpus.json:2388-3783` (156 lines) | **Zero Dynamic Slots, 22 Hardcoded Board-State Lies, 156 Missing `mood` Fields, Stale Memes & Tone Whiplash.** All **156/156** `banter_bank` entries lack `{slot}` variables and lack `mood` keys. **22 lines hardcode false board/clock claims**: `bn_011` (`L2478`: `"20 seconds"`), `bn_024` (`L2595`: `"rook on a1"`), `bn_031` (`L2658`: `"on h7"`), `bn_046` (`L2793`: `"0.4 seconds"`), `bn_078` (`L3081`: `"whole minute"`), `bn_081` (`L3108`: `"mate in 14"`), `bn_095` (`L3234`: `"45 seconds"`), `bn_102` (`L3297`: `"12 seconds left"`), `bn_135` (`L3594`: `"Both of us are 400"` — bot self-roasts!), `bn_136` (`L3603`: `"mate in one and played a quiet pawn move"`), `bn_138` (`L3621`: `"From -8.0 to +4.0"`), `bn_141/142/146/149/153` (`L3648-3756`: bot claims *it* hung pieces / is held together by duct tape), and `bn_143/144/145` (`L3666-3684`: claims the player **stalemated** mid-game!). `mittens_psyop` (`L3036-3225`: `"Meow"`, `"Purr..."`, `"Hehe"`, `"Pat pat."`) causes severe tone whiplash against the shark persona; `bn_001-005` (`L2388-2424`: `"Holy hell"`, `"Actual zombie"`) is a tired 2023 Reddit reply chain; `bn_150` (`L3729`) misspells `"Comback"`. | Remove or gate the 22 hardcoded-state lines & mid-game stalemate claims; retrofit remaining keepers with `{think_sec}`, `{move_san}`, `{square}`, `{eval_pawns}` + explicit `mood`; pull `mittens_psyop` out of default fallback (opt-in persona only); fix `"Comback"` -> `"Comeback"`.

`C03R-09` | **P1** | `src/banter.py:381-382` | **Golf-Announcer Hardcoded Fallback Line.** If rendering ever yields empty text, `banter.py:382` emits `"Interesting choice. Let's see how you defend this."` — textbook polite commentator filler. | Replace with a deterministic/RNG choice from 4 sharp zero-slot fallbacks (e.g., `"Bold click. Awful move."`, `"All 64 squares and you picked that."`, `"I'd ask what the plan is, but we both know there isn't one."`, `"Your pieces look as confused as you are."`).

`C03R-10` | **P2** | `src/banter.py:63-72,309-329` | **Alias Semantic Bug (`mate_threat -> checkmate_execution`) & Deterministic Tier-Pinning.** `_TRIGGER_ALIASES` (`banter.py:66`) maps `mate_threat` to `checkmate_execution`, causing pre-mate threats to falsely claim `"Checkmate with {move_san}"` while the game is still live. Also, because `select_banter` checks `(trigger, target_tier, clock_tell)` before `(trigger, "All", ...)`, narrow transcript buckets pin one line deterministically every game. Executed repro: `clock_disrespect(Beginner, long_tank)` has exactly 1 exact match (`bn_111`), so every Beginner's first tank always outputs `"Time management: F minus."` | Remap `mate_threat` to `check_delivered` (or a dedicated `mate_threat` trigger), NEVER `checkmate_execution`; in `select_banter`, merge `(trig, target_tier, tell)` with `(trig, "All", tell)` whenever exact-tier candidates < 5.

`C03R-11` | **P2** | `src/banter.py:184,338-360` | **ID-Only Dedup Allows Back-to-Back Template/Opener Clones.** Sliding dedup only tracks `line_id`, so consecutive moves can fire `"certified Intermediate-level"` or `"Thank you for..."` 3–4 moves in a row via distinct IDs. | Track a 4-move ring buffer of `(opener_2gram, dominant_slot_pattern)` in `BanterEngine` and deprioritize fresh candidates that repeat the previous 3 emissions' opener 2-gram.

---

## 2. Hit-List of Bland / Robotic / AI-Slop Lines (Exact `file:line`, IDs & Counts)

| Corpus & Trigger | Weak / Cut / Rewrite Count | Exact `file:line` & Entry IDs | Primary Comedy Defect |
| :--- | :--- | :--- | :--- |
| `humiliation_corpus.json` — `checkmate_execution` | **16 / 25** | `L2330` (`_01`), `L2348` (`_04`), `L2354` (`_05`), `L2360` (`_06`), `L2372` (`_08` P0 slot bug), `L2378` (`_09`: *"Executed with {move_san}: checkmate, zero doubt, full humiliation"*), `L2390` (`_11`), `L2402` (`_13`), `L2420` (`_16`), `L2426` (`_17`), `L2432` (`_18`), `L2438` (`_19`), `L2444` (`_20`), `L2450` (`_21`), `L2462` (`_23`), `L2474` (`_25`) | Sterile golf-announcer ("Clean, legal", "board cleared, lesson delivered", "Better luck in the next lobby", "I hope you learned", "Thank you for playing", "on/via {move_san}" 10x). |
| `humiliation_corpus.json` — `serious_mode_activated` | **20 / 25** | `L2178` (`_01`), `L2184` (`_02`), `L2190` (`_03`), `L2196` (`_04`), `L2214` (`_07`), `L2220` (`_08`), `L2226` (`_09`), `L2232` (`_10`), `L2238` (`_11`), `L2244` (`_12`), `L2250` (`_13`), `L2268` (`_16`), `L2274` (`_17`), `L2280` (`_18`), `L2292` (`_20`), `L2298` (`_21`), `L2304` (`_22`), `L2310` (`_23`), `L2316` (`_24`), `L2322` (`_25`) | Cringe anime-villain + HR-speak ("Serious mode online", "Let us test", "ending this professionally", "watch it get clinical", "Mask off", "Gloves are off", "poked the bear"). |
| `humiliation_corpus.json` — `bm_promotion_farm` | **17 / 25** | `L2026` (`_01`), `L2032` (`_02`), `L2038` (`_03`), `L2050` (`_05`), `L2056` (`_06`), `L2068` (`_08`), `L2074` (`_09`), `L2086` (`_11`), `L2092` (`_12` `down +9.5` bug), `L2098` (`_13` `{promo_piece}s`), `L2104` (`_14`), `L2110` (`_15` *"still legal under FIDE rules"*), `L2116` (`_16`), `L2140` (`_20`), `L2146` (`_21` *"zero mercy, full board control"*), `L2152` (`_22`), `L2164` (`_24`) | 100% generic `{promo_piece}` mashup conflating underpromotion & multi-queen; 16x awkward `on/via {move_san}`; corny `"zoo of"`, `"extra homework"`, `"asked the pawn"`. |
| `humiliation_corpus.json` — `inaccuracy_20cp` | **15 / 25** | `L512` (`_02`), `L518` (`_03`), `L524` (`_04`), `L536` (`_06`), `L542` (`_07`), `L554` (`_09`), `L560` (`_10`), `L566` (`_11`), `L584` (`_14`), `L590` (`_15`), `L602` (`_17`), `L614` (`_19`), `L626` (`_21`), `L638` (`_23`), `L644` (`_24`) | 13x `"centipawns"` engine-log jargon; weak punchlines ("polite little bow", "restraint", "micro-gifts", "my favorite kind of charity"). |
| `humiliation_corpus.json` — `mistake_80cp` | **13 / 25** | `L658` (`_01`), `L670` (`_03`), `L676` (`_04`), `L682` (`_05`), `L700` (`_08`), `L712` (`_10`), `L736` (`_14`), `L742` (`_15`), `L748` (`_16`), `L766` (`_19`), `L784` (`_22`), `L796` (`_24`), `L802` (`_25`) | 11x `"centipawns"`; polite "Thank you for", "I love the optimism", "no receipt required", "Impressive." |
| `humiliation_corpus.json` — `blunder_200cp` | **13 / 25** | `L816` (`_02`), `L822` (`_03`), `L840` (`_06`), `L852` (`_08`), `L864` (`_10`), `L876` (`_12`), `L882` (`_13`), `L900` (`_16` `minus {cpl_loss}`), `L912` (`_18`), `L918` (`_19`), `L936` (`_22`), `L942` (`_23`), `L948` (`_24`) | Stock LLM metaphors (crime scene, orbit, witness protection, woodchipper), 8x `"centipawns"`, `"Spectacular."`, `"Congratulations"`, `"I almost feel guilty"`. |
| `humiliation_corpus.json` — `opening_shame` | **12 / 25** | `L354` (`_01`), `L366` (`_03`), `L372` (`_04`), `L384` (`_06`), `L396` (`_08`), `L408` (`_10` *"first-week move in FIDE history"*), `L420` (`_12`), `L426` (`_13`), `L462` (`_19`), `L468` (`_20`), `L480` (`_22`), `L492` (`_24`) | Stale stand-up clichés ("museum of bad habits", "plain toast at a steakhouse", "sighs into their coffee"), 4x `{inferred_tier}-level`, `"I respect"`, `"sends its regards"`. |
| `humiliation_corpus.json` — `hung_piece` | **10 / 25** | `L974` (`_03`), `L980` (`_04`), `L1004` (`_08`), `L1016` (`_10`), `L1028` (`_12`), `L1034` (`_13`), `L1058` (`_17`), `L1088` (`_22`), `L1100` (`_24`), `L1106` (`_25`) | 8x identical `"Your {piece} on {square}"` opener; `"snowflake in July"`, `"performance art"`, `"complimentary"`, `"peak/certified {inferred_tier}-level charity"`. |
| `humiliation_corpus.json` — `missed_mate` | **10 / 25** | `L1114` (`_01`), `L1120` (`_02`), `L1126` (`_03`), `L1144` (`_06`), `L1174` (`_11`), `L1192` (`_14`), `L1198` (`_15`), `L1210` (`_17`), `L1222` (`_19` P0 POV bug), `L1228` (`_20`) | Polite `"Thank you"`/`"Thanks"`, `"Unbelievable mercy"`, `"legends become cautionary tales"`, `"mate-in-front-of-your-face"`, `"Your opponent's king"`. |
| `humiliation_corpus.json` — `passive_retreat` | **9 / 25** | `L1284` (`_04`), `L1308` (`_08`), `L1326` (`_11`), `L1332` (`_12`), `L1368` (`_18`), `L1374` (`_19`), `L1380` (`_20`), `L1392` (`_22`), `L1410` (`_25`) | Soft filler ("officially unemployed", "hiding under the bed", "sound of ambition leaving the building"), 3x `{inferred_tier}-level`, 1x `centipawns`. |
| `humiliation_corpus.json` — `long_tank` | **9 / 25** | `L1418` (`_01`), `L1430` (`_03`), `L1454` (`_07`), `L1484` (`_12`), `L1490` (`_13`), `L1508` (`_16`), `L1526` (`_19`), `L1550` (`_23`), `L1556` (`_24`) | Polite `"I respect"`, `"Thanks for"`, `"Incredible."`, `"centipawn compromise"`, `"comedy in two acts"`, `"certified {inferred_tier}-level guest"`. |
| `humiliation_corpus.json` — `rage_premove` | **9 / 25** | `L1570` (`_01`), `L1582` (`_03`), `L1588` (`_04`), `L1618` (`_09`), `L1654` (`_15`), `L1690` (`_21`), `L1696` (`_22`), `L1702` (`_23`), `L1714` (`_25`) | 25x repetitive `"{think_sec} seconds"`, `"chef's kiss"`, `"pure tilt fuel"`, `"certified {inferred_tier}-level specialty"`, `"thank you for"`. |
| `humiliation_corpus.json` — `poisoned_candy_accepted` | **9 / 25** | `L1722` (`_01`), `L1734` (`_03`), `L1770` (`_09` `minus {cpl_loss}`), `L1794` (`_13`), `L1800` (`_14`), `L1806` (`_15`), `L1830` (`_19`), `L1836` (`_20`), `L1866` (`_25`) | Over-literal `"poisoned candy"` repetition (4x), `"Delicious."`, `"Congratulations"`, `"Thank you for accepting my generous invitation"`. |
| `humiliation_corpus.json` — `check_delivered` | **11 / 25** | `L1880` (`_02`), `L1886` (`_03`), `L1898` (`_05`), `L1904` (`_06`), `L1916` (`_08`), `L1940` (`_12`), `L1946` (`_13`), `L1970` (`_17` P0 slot bug), `L1988` (`_20`), `L2006` (`_23`), `L2012` (`_24`) | 10x awkward `"Check on/via {move_san}"`, `"Say hello"`, `"Say cheese"`, `"Hope you enjoy"`, `"certified {inferred_tier}-level defense"`. |
| `transcript_corpus.json` — `banter_bank` (8 triggers) | **46 / 156** | **Hardcoded lies (22):** `bn_011` (`L2478`), `bn_024` (`L2595`), `bn_031` (`L2658`), `bn_046` (`L2793`), `bn_061-062` (`L2928-2937`), `bn_065-066` (`L2964-2973`), `bn_078` (`L3081`), `bn_081` (`L3108`), `bn_092-093` (`L3207-3216`), `bn_095` (`L3234`), `bn_102` (`L3297`), `bn_104` (`L3315`), `bn_107` (`L3342`), `bn_126` (`L3513`), `bn_135-136` (`L3594-3603`), `bn_143-145` (`L3666-3684`). **POV/guardrail/typo/cringe/self-own (24):** `bn_001-005` (`L2388-2424`), `bn_009` (`L2460`), `bn_073-076` (`L3036-3063`), `bn_080` (`L3099`), `bn_085-086` (`L3144-3153`), `bn_091` (`L3198` illegal move claim!), `bn_094` (`L3225`), `bn_129` (`L3540`), `bn_138-142` (`L3621-3657`), `bn_146` (`L3693`), `bn_149-150` (`L3720-3729`), `bn_153` (`L3756`). | Zero dynamic slots across all 156 lines; 22 hardcoded clock/eval/square/stalemate lies; cat-roleplay tone whiplash; bot self-owns; `bn_009` crude meme; `bn_139` POV break; `bn_150` typo (`Comback`). |

**Totals flagged for overhaul:** **172 / 350 (49.1%)** in `humiliation_corpus.json` + **46 / 156 (29.5%)** in `transcript_corpus.json` = **218 / 506 (43.1%)** lines.

---

## 3. Razor-Sharp, FIDE-Legal Replacement Blueprints (Ready for Team HF-1)

All blueprints below strictly follow:
- Valid `src/banter.py` slots ONLY: `{move_san}`, `{cpl_loss}`, `{think_sec}`, `{piece}`, `{square}`, `{inferred_tier}`, `{promo_piece}`, `{eval_pawns}`.
- Zero `"on/via {move_san}"`, zero `"down {eval_pawns}"`, zero `"centipawns"`, zero `"certified {inferred_tier}-level"`, zero polite filler, zero illegal-move memes, zero slurs/harassment/self-harm.
- Note: Use `{think_sec}s` (requires no engine change; avoids `"1.0 seconds"` plural bugs). In `_BOT_ACTION_TRIGGERS`, NEVER reference `"your {piece}"`.

### `opening_shame` / `opening_blunder` (mood: `smug` / `mocking`)
1. `"{move_san}? Did you learn this opening from a 30-second clip and skip the refutation?"`
2. `"Playing {move_san} this early is a bold confession that you hate having a center."`
3. `"{move_san} already? Your prep didn't even survive move three."`
4. `"Someone sold you {move_san} as 'solid' and laughed all the way to the bank."`
5. `"{move_san}—the official opening of people praying nobody knows theory."`
6. `"Out of every legal move in chess, you queued up to play {move_san}."`
7. `"You played {move_san} in the opening and already look cramped. This is gonna be quick."`
8. `"{move_san} drops you straight to {eval_pawns} before your rooks even wake up."`

### `inaccuracy_20cp` (mood: `smug` / `scheming`)
1. `"{move_san} isn't fatal yet—just the first crack in the dam."`
2. `"Soft move, {move_san}. Keep handing me free edges and watch what happens."`
3. `"{think_sec}s just to pick the second-best move, {move_san}. I'll take the tempo."`
4. `"{move_san} looks safe until you realize your {piece} on {square} does nothing now."`
5. `"Passive little click with {move_san}. You're already playing scared."`
6. `"I see what you wanted {move_san} to do. Cute—too bad it's a move too slow."`

### `mistake_80cp` (mood: `mocking` / `predator`)
1. `"{move_san} just swung it to {eval_pawns}. You stopped calculating one move too early."`
2. `"Burned {think_sec}s to play {move_san} and hand me the whole initiative."`
3. `"{move_san} looks active for half a second—right until the eval hits {eval_pawns}."`
4. `"You had three fine moves and somehow dug up {move_san}."`
5. `"{move_san} leaves your {piece} stranded on {square} while I take over the board."`
6. `"I didn't even set a trap—you just walked straight into {move_san} on your own."`

### `blunder_200cp` (mood: `mocking` / `sadistic_bm`)
1. `"{move_san}?! Did your brain disconnect mid-drag?"`
2. `"{move_san} just dropped the eval to {eval_pawns}. Even your pieces look embarrassed."`
3. `"You had {think_sec}s and still clicked {move_san}. Bold to play chess with the monitor off."`
4. `"{move_san} is why the eval bar needs a seatbelt. We're at {eval_pawns} now."`
5. `"Did you play {move_san} on purpose, or is your cat walking across the mouse?"`
6. `"Calling {move_san} a blunder is generous—that was a controlled demolition."`
7. `"{move_san}? Hope chess doesn't work when I actually look at the board."`
8. `"One click—{move_san}—and your whole position evaporated to {eval_pawns}."`

### `hung_piece` (mood: `mocking` / `predator`)
1. `"Your {piece} on {square} is completely naked. Thanks for the free material."`
2. `"You really played {move_san} and left a whole {piece} sitting undefended on {square}."`
3. `"Defenders on {square}: zero. Excuses forming in your head: rising."`
4. `"Oh, we're just giving away the {piece} on {square} now? Don't mind if I do."`
5. `"{think_sec}s on the clock and you still didn't notice your {piece} on {square} was hanging."`
6. `"That {piece} on {square} isn't a gambit—it's board blindness."`
7. `"Left your {piece} on {square} to die alone. Cold."`
8. `"Your {piece} on {square} just got evicted for free. Peak {inferred_tier} chess."`

### `missed_mate` (mood: `sadistic_bm` / `predator`)
1. `"You had forced mate and played {move_san}. My king owes you a gift basket."`
2. `"Mate was staring you in the face and you blinked with {move_san}. Now you're in trouble."`
3. `"{think_sec}s of thinking just to walk right past checkmate into {move_san}."`
4. `"I was already dead, and {move_san} brought me back. You're gonna hate the replay."`
5. `"Skipped a forced mate to play {move_san}. That's keeping you up at 3 a.m."`
6. `"Checkmate was free and you chose {move_san} instead. Never let me survive."`
7. `"Missed mate with {move_san}—watch how fast this flips to {eval_pawns}."`
8. `"Had the knockout punch, threw {move_san} at thin air. My turn."`

### `passive_retreat` (mood: `mocking` / `smug`)
1. `"Dragging your {piece} back to {square}? Full reverse already?"`
2. `"Your {piece} looked brave for one move, then bolted straight back to {square}."`
3. `"You spent {think_sec}s to park your {piece} on {square} like a traffic cone."`
4. `"Retreating to {square} with {move_san}—nice job undeveloping yourself."`
5. `"Keep backing your {piece} up to {square}; I'll gladly rent out the rest of the board."`
6. `"{move_san} puts your {piece} on {square} where it can't hurt a fly."`

### `long_tank` / `clock_panic` (mood: `mocking` / `predator`)
1. `"{think_sec}s of staring at the screen just to play {move_san}? Brutal."`
2. `"You burned {think_sec}s for {move_san} and the board's still {eval_pawns}."`
3. `"All {think_sec}s of deep calculation, and {move_san} was the best survivor?"`
4. `"Your clock's bleeding out and {move_san} didn't even stop the threat."`
5. `"Burned {think_sec}s seeing ghosts, then clicked {move_san} anyway."`
6. `"Keep spending {think_sec}s a move—your flag's doing half my work."`
7. `"A {think_sec}s tank for {move_san}. Your clock management is worse than your pawn structure."`
8. `"You froze for {think_sec}s and still didn't spot what's coming next."`

### `rage_premove` / premove fail (mood: `mocking` / `sadistic_bm`)
1. `"{move_san} in {think_sec}s—I heard the mouse slam from here."`
2. `"Tilt-premoved {move_san} in {think_sec}s without even checking {square}."`
3. `"Slamming {move_san} in {think_sec}s won't undo the last blunder."`
4. `"{think_sec}s for {move_san}? Fast fingers, zero board vision."`
5. `"Premoving {move_san} at {eval_pawns}—speedrunning straight to the loss screen."`
6. `"Your mouse fired {move_san} in {think_sec}s; your brain's still stuck three moves ago."`
7. `"Insta-clicking {move_san} in {think_sec}s straight into trouble. Pure tilt."`
8. `"Breathe—that {think_sec}s rage-click, {move_san}, just made my job effortless."`

### `poisoned_candy_accepted` (mood: `scheming` / `sadistic_bm`)
1. `"Took the bait on {square} with {move_san}. Greed beats calculation every time."`
2. `"You saw free material on {square}, clicked {move_san}, and turned your brain off."`
3. `"Enjoy that snack on {square}—{move_san} just opened the highway to your king."`
4. `"You really thought I blundered {square}? {move_san} just walked into the vise."`
5. `"{move_san} grabbed the candy on {square}, and now it's {eval_pawns}. Worth it?"`
6. `"Never eat free material off {square}. {move_san} is about to ruin your whole defense."`

### `check_delivered` (mood: `predator` / `smug`)
1. `"{move_san}—check. Start running."`
2. `"Check, {move_san}. Funny how fast your king shelter vanished."`
3. `"{move_san} with check—every escape square looks worse than the last at {eval_pawns}."`
4. `"Move the king. {move_san} is check, and I'm just getting warmed up."`
5. `"{move_san}—check. Your king's doing cardio while your pieces watch."`
6. `"Didn't see {move_san} coming? Check. Pick your favorite bad square."`

### `underpromotion_bm` (split from `bm_promotion_farm`, mood: `sadistic_bm`)
1. `"{move_san}. Promoted to a {promo_piece} because a Queen would've given you too much credit."`
2. `"A {promo_piece}—{move_san}. You're not even worth 9 points of material anymore."`
3. `"{move_san}, fresh {promo_piece}. Winning wasn't enough; I needed you to remember this."`
4. `"Turned a pawn into a {promo_piece} with {move_san}. That's how dead your position is."`
5. `"{move_san}. Yeah, a {promo_piece}. No, it wasn't a misclick."`
6. `"Skipping the Queen for a {promo_piece} ({move_san})—100% legal, maximally rude."`
7. `"{move_san}: {promo_piece} on the board. Good luck explaining this replay to anyone."`
8. `"Had a Queen waiting and picked a {promo_piece} ({move_san}) anyway. Resign button's right there."`

### `multi_queen_bm` (split from `bm_promotion_farm`, mood: `sadistic_bm`)
1. `"{move_san}. Another {promo_piece} on the board—I'm collecting them since you won't resign."`
2. `"{move_san} brings in another {promo_piece}. Still hoping I'll stalemate you?"`
3. `"Board's at {eval_pawns} and I just added another {promo_piece} ({move_san}). Stubbornness isn't a defense."`
4. `"{move_san}—extra {promo_piece}. You're not fighting back, you're just an audience."`
5. `"Keep clicking legal moves and I'll promote a whole starting lineup. Starting with {move_san}."`
6. `"{move_san}. Another {promo_piece}, zero counterplay. Even your king wants to resign."`

### `serious_mode_activated` (emit ONCE on transition, mood: `serious`)
1. `"Alright, you actually found a move. No more fooling around—watch {move_san}."`
2. `"Okay, you got my attention. Fun's over; let's see how you handle real pressure."`
3. `"Still hanging on at {eval_pawns}? Fine. I'll stop toying with you and finish it."`
4. `"Cute push. Now let's see if your {inferred_tier} prep survives zero mistakes."`
5. `"Alright, I'm done giving you chances. Everything from {move_san} onward is forced."`
6. `"You survived the jokes. Good luck surviving what comes next."`

### `checkmate_execution` (mood: `sadistic_bm` / `predator`)
1. `"{move_san}. Mate. Close the tab and tell everyone it was a mouse slip."`
2. `"{move_san}. King's boxed, game's over, ego's in the lobby."`
3. `"{move_san}—checkmate. You spent the whole game building your own coffin."`
4. `"{move_san}. That's mate. Go run Game Review and pretend you 'almost had me.'"`
5. `"{move_san}. Lights out. The eval bar just filed for retirement."`
6. `"{move_san}. Checkmate—and half your pieces never even left the back rank."`
7. `"{move_san}. Game over. At least your king got to tour the board before dying."`
8. `"{move_san}—mate. Click 'New Game' fast before the shame catches up."`

### `resignation` (NEW trigger — wire in `server.py:769`, mood: `smug` / `sadistic_bm`)
1. `"Resigned? Smartest move you played all game."`
2. `"There's the white flag. Only ten moves too late."`
3. `"Resigning at {eval_pawns}—finally found a move Stockfish agrees with."`
4. `"Quit before mate? Cowardly, yet somehow your most accurate decision."`
5. `"Ah, the resign button—the only square on the board you actually saw."`
6. `"Saved yourself from the checkmate screenshot. Solid damage control."`
7. `"Game over by resignation. Don't worry, the replay's still saved."`
8. `"Leaving at {eval_pawns}? Tell the next lobby you lost on time."`

### `quiet_move_taunt` (NEW trigger — replaces `mittens_psyop` quiet fallback, mood: `scheming` / `predator`)
1. `"Quiet move—{move_san}. Now sit there and figure out which piece dies first."`
2. `"No check, no capture, just {move_san}. That's the kind of move that ruins your night."`
3. `"{move_san}. I'm not even attacking yet and your pieces are tripping over each other."`
4. `"Go ahead, find a useful move after {move_san}. I'll wait."`
5. `"{move_san}. You're not getting mated yet—you're just running out of oxygen."`
6. `"Nothing flashy about {move_san}, except the part where you have zero counterplay."`
7. `"{move_san} at {eval_pawns}. You're already in emotional zugzwang."`
8. `"Try improving a single piece after {move_san}. Yeah, didn't think so."`

### `en_passant` (mood: `sadistic_bm`)
1. `"{move_san}. En passant—yes it's legal, no I'm not hacking, read FIDE 3.7d."`
2. `"Pushed two squares past me and hoped I'd forget? {move_san}. Pawn deleted."`
3. `"{move_san}—en passant. You really thought you dodged the capture, didn't you?"`
4. `"{move_san}. Ghost pawn evaporated. Next time check the fifth rank."`
5. `"Did you actually think sprinting past my pawn was safe? {move_san}."`
6. `"{move_san}. En passant—100% legal FIDE chess, 100% emotional damage."`
