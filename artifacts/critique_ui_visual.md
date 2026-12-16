# Critic #5 — Visual Design, CSS Geometry & Live Playwright Screenshot Audit (`critic-ui-visual`)

**Verdict:** **APPROVED** (`0` P0, `0` P1, `4` P2 minor polish notes)  
**Target Repo:** `c:\Users\nkris\Downloads\RageBaitChessRL`  
**Audit Harness:** Dedicated `uvicorn server:app --host 127.0.0.1 --port 8011` + Headless Playwright Chromium (CUDA active, `weights_sha256: daa081fa1f994ee6150c5f98319b9cd5188a48217d6e5982de3045ddb670a962`, `engine_pool_size: 4`, `stockfish_ok: true`).

---

## 1. Error & Runtime Integrity Summary

| Check | Desktop `1280x800` | Mobile `390x844` | Status |
|---|---:|---:|---|
| Console errors | `0` | `0` | PASS |
| Console warnings | `0` | `0` | PASS |
| Uncaught page errors | `0` | `0` | PASS |
| Failed HTTP requests (`status >= 400`) | `0` | `0` | PASS |
| Network request failures | `0` | `0` | PASS |
| Broken `<img>` elements | `0` | `0` | PASS |
| Horizontal overflow (`scrollWidth <= innerWidth`) | `1280 <= 1280` | `390 <= 390` | PASS |

---

## 2. Exact Geometry & Layout Measurements

### Desktop (`1280x800`)
- **`[data-testid="board"]`**: `536.0 x 536.0 px` (`|w - h| = 0.0 <= 2`, `536 >= 480`) — **ZERO CSS squish**
- **`cg-container` / `cg-board`**: `536.0 x 536.0 px` (exact multiple of 8: `67.0 x 67.0 px` per square/piece; `32` pieces rendered)
- **`#board-frame`**: `540.0 x 540.0 px` at `(x=153, y=130, right=693, bottom=670)` (`2px` border, `overflow: hidden`)
- **Topbar / Controls**: `1280 x 56 px`, single clean horizontal row (`brand` width `322.19px` with `King's Pawn Game` pill; `controls` width `696.5px`)
- **Villain Card (`#villain-card`)**: `410 x 202.06 px` at `(x=717, y=74)`; SVG Avatar `[data-testid="villain-avatar"]` `84 x 84 px`; `[data-testid="banter-text"]` `378 x 74.06 px`
- **Live Gameplay Verified**: Played `1. e4 e5 2. Nf3 Nc6`; bot replied with clean roast (`"Someone told you Nf3 was solid, and they lied to your face."`), mood morphed to `mocking` (`Laughing at Your Board`), opening badge rendered `King's Pawn Game`, and themes `green` / `walnut` / `obsidian` switched cleanly with 0 errors.
- **Strict Live Fog-of-War (initial & post-moves)**:
  - `[data-testid="eval-bar"]`: `is_visible() == False`
  - `[data-testid="belief-bar"]`: `is_visible() == False`
  - `[data-testid="autopsy-drawer"]`: `is_visible() == False`
  - `[data-testid="eval-chart"]`: `is_visible() == False`
  - `[data-testid="toggle-eval-btn"]`: `is_visible() == False`
- **`Ctrl+Shift+D` Psychological Autopsy Drawer**:
  - `[data-testid="autopsy-drawer"]`: `is_visible() == True` (`1280 x 800`, panel `460 x 800` at `x=820..1280`, scrollable body `scrollH=1053 / clientH=729`)
  - `[data-testid="eval-bar"]`: `is_visible() == True` (`423 x 67 px` at `x=839..1262, y=209..276`) — unclipped; `[data-testid="toggle-eval-btn"]` hides & restores cleanly
  - `[data-testid="eval-chart"]`: `is_visible() == True` (`391 x 122 px` at `x=855..1246, y=329..451`, `13` SVG child nodes rendered) — unclipped
  - `[data-testid="belief-bar"]`: `is_visible() == True` (`423 x 150 px` at `x=839..1262, y=479..629`) — unclipped

### Mobile (`390x844`)
- **`[data-testid="board"]`**: `356.0 x 356.0 px` (`|w - h| = 0.0 <= 2`, `356 >= 320`)
- **`cg-container` / `cg-board`**: `352.0 x 352.0 px` (`|w - h| = 0.0 <= 2`, `352 >= 320`, `44.0 x 44.0 px` per square/piece; `32` pieces rendered)
- **Horizontal Overflow**: `scrollWidth = 390 <= innerWidth = 390` (`scrollHeight = 988`, clean vertical stack)
- **Live Gameplay & Fog-of-War**: Played `1. e4 e5`; `eval-bar`, `belief-bar`, `autopsy-drawer`, `eval-chart`, `toggle-eval-btn` all remained `is_visible() == False`. Roast rendered cleanly (`"It is totally a mouse slip. Please capture it."`), mood morphed to `scheming` (`Setting a Trap...`), opening badge displayed `King's Pawn Game`, and `Ctrl+Shift+D` opened full-width `390x844` Autopsy drawer with 0 horizontal overflow.

---

## 3. Mandatory Pixel-Level Visual Inspection

Inspected actual rendered screenshots via `read_file`:
- `artifacts/critic_ui_desktop.png` (Desktop `1280x800` with Autopsy drawer open) + live-play desktop snapshot (`scratch/desktop_live.png`)
- `artifacts/critic_ui_mobile.png` (Mobile `390x844` responsive board + Villain Theater)

Visual Craft Assessment:
1. **Board Squares & Pieces Alignment:** All 32 CC0 SVG pieces align crisply on their `8x8` squares (`67x67` desktop, `44x44` mobile) with zero aspect-ratio distortion, clean amber last-move highlights, and sharp piece silhouettes on the Obsidian palette.
2. **SVG Villain Portrait Craft:** Custom horned king/jester phantom portrait morphs eyes, brows, mouth, and glowing ring cleanly across moods (`mocking` warm orange aura on desktop; `scheming` violet aura on mobile) and remains crisp at both `84px` and `68px`.
3. **Typography & Contrast:** High-contrast dark theater surfaces (`#070a10` / `#101622` / `#e6edf7`), tabular monospace clocks (`05:00` / `04:56` active amber highlight), clean move-history grid, and zero raw trigger strings leaked into `[data-testid="banter-text"]`.
4. **Autopsy Drawer & SVG Eval Sparkline:** Horizontal white-perspective eval bar (`+0.3`), dashed amber zero-baseline sparkline with `+10/+5/0/-5/-10` labels, Bayesian Opponent Belief bars (`Beginner 12%`, `Interm. 4%`, `Club 35%`, `Shark 49%`, `MAP: Shark`), and Villain Scorecard render cleanly without horizontal clipping or text overlap.

---

## 4. Clean Teardown Verification

- `uvicorn` PID on port `8011` terminated cleanly in `try/finally`.
- Pre-launch `stockfish.exe` PIDs: `[10088]` (pre-existing external process).
- Post-teardown `stockfish.exe` PIDs: `[10088]`.
- **New/leaked `stockfish.exe` processes:** `0` (`[]`).

---

## 5. Findings (P0 / P1 / P2)

- **P0 (Critical):** None (`0`).
- **P1 (Major):** None (`0`).
- **P2 (Minor Polish — non-blocking for v1.1):**
  1. **Mobile 4px asymmetric inner board gutter (`web/styles.css:1124`):** `--board-size: min(356px, calc(100vw - 32px))` is not divisible by 8 (`356 % 8 = 4`), so Chessground floors `cg-container` to `352x352`, leaving a 4px `#0f172a` gap along the right and bottom inside `#board-frame`. *Suggested post-v1.1 fix:* change `356px` to `352px` (`44 * 8`).
  2. **Chessground coordinate labels on dark Obsidian theme (`web/styles.css`):** Inherited `chessground.brown.css` coordinate colors/insets render `coords.files` (`a..h`) near rank-1 white piece bases (partially obscured on `b/d/f` and near right border on `h` at `352px`) and muted rank digits (`8, 6, 4, 2`) on `#9ba7b8` light squares. *Suggested post-v1.1 fix:* add explicit Obsidian `coords` contrast + slight corner inset rules in `web/styles.css`.
  3. **SVG `#eval-chart` aspect ratio (`web/index.html:227`):** `preserveAspectRatio="none"` stretches the `360x124` viewBox slightly horizontally inside the `391x122` desktop container (~10% wider tick labels/dots). *Suggested post-v1.1 fix:* use `preserveAspectRatio="xMidYMid meet"` or match `viewBox` width to container (`392 124`).
  4. **Mobile topbar vertical compactness (`web/styles.css:1136-1146`):** Wrapping 6 topbar controls into 3 rows (`159px` tall) pushes the bottom `21px` of `#villain-card` below the `844px` initial fold (all roast text remains visible above the fold). *Suggested post-v1.1 fix:* use a compact 3x2 grid for `.controls` under `@media (max-width: 640px)` to save ~38px vertically.
