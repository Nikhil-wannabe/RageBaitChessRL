# Chess Humiliation Psychology & Banter Taxonomy (RageBaitChessRL v1.1)

## 1. Live HTTP 200 Scrape Receipts

All empirical tropes and cultural patterns were mined via live HTTP requests executed by [`scripts/mine_humiliation.py`](file:///c:/Users/nkris/Downloads/RageBaitChessRL/scripts/mine_humiliation.py) and persisted in [`data/humiliation_corpus.json`](file:///c:/Users/nkris/Downloads/RageBaitChessRL/data/humiliation_corpus.json).

| Source | Endpoint | HTTP Status | Items Fetched | Keyword Matches | Timestamp (UTC) |
|---|---|---:|---:|---:|---|
| Arctic Shift `r/AnarchyChess` posts (2024-04) | `https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=AnarchyChess&after=2024-04-01&before=2024-04-20&sort=desc&limit=50` | 200 | 50 | 6 | `2026-12-16T12:30:53.989465+00:00` |
| Arctic Shift `r/chess` posts (2024-05) | `https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=chess&after=2024-05-01&before=2024-05-20&sort=desc&limit=50` | 200 | 50 | 18 | `2026-12-16T12:30:57.789758+00:00` |
| Arctic Shift `r/chess` posts (2023-01 Mittens era) | `https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=chess&after=2023-01-01&before=2023-01-15&sort=desc&limit=50` | 200 | 50 | 21 | `2026-12-16T12:31:01.668270+00:00` |
| Arctic Shift `r/AnarchyChess` comments (2024-04) | `https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=AnarchyChess&after=2024-04-01&before=2024-04-10&sort=desc&limit=50` | 200 | 50 | 1 | `2026-12-16T12:31:10.272697+00:00` |
| Arctic Shift `r/chess` comments (2024-05) | `https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=chess&after=2024-05-01&before=2024-05-05&sort=desc&limit=50` | 200 | 50 | 12 | `2026-12-16T12:31:19.769785+00:00` |
| Arctic Shift `r/chess` comments (2023-01 Mittens era) | `https://arctic-shift.photon-reddit.com/api/comments/search?subreddit=chess&after=2023-01-02&before=2023-01-06&sort=desc&limit=50` | 200 | 50 | 13 | `2026-12-16T12:31:24.163301+00:00` |
| Wikipedia API (`Ben_Finegold`, `Levy_Rozman`) | `https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&titles=Ben_Finegold\|Levy_Rozman&format=json` | 200 | 2 | 1 | `2026-12-16T12:31:32.387669+00:00` |
| Chess.com Mittens Bot Article | `https://www.chess.com/news/view/mittens-chess-bot-wins-millions-of-games` | 200 | 1 | 0 | `2026-12-16T12:31:33.871076+00:00` |
| Lichess Daily Puzzle API | `https://lichess.org/api/puzzle/daily` | 200 | 1 | 1 | `2026-12-16T12:31:36.161403+00:00` |

**Totals:** 9/9 HTTP 200 responses, 304 items fetched, 73 keyword-matched threads/comments/articles.

---

## 2. Five-Pillar Psychological Humiliation Taxonomy

Grounded in the mined `r/chess` / `r/AnarchyChess` Mittens-era tilt threads, GothamChess *Guess the Elo* / *How to Lose* tropes, and Ben Finegold's deadpan pedagogical roast style:

### Pillar 1: Ego Puncturing
- **Mechanism:** Directly attacks the player's self-image as a calculating, rational tactician—highlighting unforced blunders, hung pieces, passive retreats, and rating-tier stereotypes (`{inferred_tier}`).
- **Chess Culture Grounding:** Mirrors GothamChess's *Guess the Elo* disbelief ("You had three good moves and found that instead") and Finegold's deadpan dismissal of basic oversights.
- **Primary Triggers:** `blunder_200cp`, `hung_piece`, `mistake_80cp`, `passive_retreat`, `serious_mode_activated`, `checkmate_execution`.

### Pillar 2: False Hope & Gaslighting
- **Mechanism:** Manufactures the illusion of counterplay or free material ("poisoned candy"), then punishes greed or missed knockouts (`missed_mate`) to maximize cognitive dissonance and tilt.
- **Chess Culture Grounding:** Inspired by the Chess.com Mittens bot's signature contrast between innocent/encouraging framing and ruthless tactical punishment, plus `r/chess` "hope chess" / "oh no my queen" trap threads.
- **Primary Triggers:** `poisoned_candy_accepted`, `missed_mate`, `inaccuracy_20cp`.

### Pillar 3: Clock-Panic Mockery
- **Mechanism:** Weaponizes the human's time-management extremes—mocking both agonizingly slow tanks (`long_tank` with `{think_sec}` > 10s) that still produce inaccuracies and impulsive tilt-premoves (`rage_premove` with `{think_sec}` < 0.5s).
- **Chess Culture Grounding:** Draws from online blitz/bullet tilt threads on `r/chess` where time trouble triggers cascading mouse-slips and emotional premoves.
- **Primary Triggers:** `long_tank`, `rage_premove`, `inaccuracy_20cp`, `mistake_80cp`.

### Pillar 4: Endgame Toy-With-Food Disrespect
- **Mechanism:** Extends winning endgames with legal FIDE flexing—delivering forcing checks (`check_delivered`), farming extra promotions (`bm_promotion_farm` with `{promo_piece}`), and executing clinical checkmates (`checkmate_execution`) rather than taking quiet simplification.
- **Chess Culture Grounding:** Rooted in Mittens-style endgame cruelty and `r/chess` / `r/AnarchyChess` underpromotion/multi-queen flexing tropes (strictly FIDE-legal).
- **Primary Triggers:** `bm_promotion_farm`, `check_delivered`, `checkmate_execution`.

### Pillar 5: Opening Shaming
- **Mechanism:** Attacks the opponent's opening choice on move 1–6 before tactics even begin, framing their repertoire as lazy autopilot, memorized YouTube thumbnails, or zero-ambition comfort food.
- **Chess Culture Grounding:** Reflects `r/chess` and `r/AnarchyChess` fatigue toward autopilot systems (e.g., London System, dubious gambits, passive sidelines) and Finegold's classic opening-principle roasts ("Never play f6!").
- **Primary Triggers:** `opening_shame`, `checkmate_execution`.
