# Team 08 Mobile Ergonomics Audit (`390x844` & `360x740`)

- **Target**: `http://127.0.0.1:18009` (`c:\Users\nkris\Downloads\RageBaitChessRL\web\`)
- **Screenshot**: `artifacts/critics/c08_mobile_live.png` (`390x844`, after 2 full moves: `1. e4 e5 2. Nf3 Nc6`)
- **Summary**: `P0:0 | P1:4 | P2:1`

## Verified Passing Checks
- **Horizontal Overflow**: `scrollWidth === innerWidth` (`390 === 390` at `390x844`; `360 === 360` at `360x740`). Drawer body `scrollWidth === clientWidth` (`389 === 389` and `359 === 359`).
- **Board Geometry**: Exact `1:1` aspect ratio (`356x356px` at `390x844`, `328x328px` at `360x740`), fits cleanly inside viewport (`left: 17px, right: 373px` and `left: 16px, right: 344px`).
- **Runtime Errors**: `0` console errors, `0` page errors, `0` HTTP `>= 400` responses across both viewports.

## Tickets

- `C08M-01` | `P1` | `web/styles.css:48-58,1127-1146` & `web/index.html:13-43` | `.topbar` wraps 7 uncollapsed controls into 4 rows (`topbarH: 159px`), pushing `#board` down (`board.top: 224px`) and pushing `#banter-text` below the fold: `390x844` (`banter.top=784px, bottom=852px > vh=844px`, clipped in `c08_mobile_live.png`) and `360x740` (`banter.top=756px, bottom=824px > vh=740px`, offscreen). | In `@media (max-width: 640px)`, collapse secondary topbar selects/buttons (`#mode-select`, `#side-select`, `#theme-select`, `#export-pgn-btn`) into a toggleable settings drawer/menu so `.topbar` stays `<= 56px` (single row), or reorder `.villain-card` above `.board-shell` on mobile so the roast bubble is visible without scrolling.
- `C08M-02` | `P1` | `web/styles.css:124-136,456-468,1136-1146` | Primary topbar & board-toolbar controls fall below the `44x44px` touch target minimum on both `390x844` and `360x740`: `#mode-select`/`#side-select`/`#theme-select` (`h: 32px`), `#new-game-btn`/`#sound-btn`/`#export-pgn-btn` (`h: 30px`), `#flip-board-btn` (`84.8x33px`), `#resign-btn` (`63.9x33px`). | In `@media (max-width: 640px)`, add `min-height: 44px;` to `.controls select, .controls button, .board-toolbar button, .game-over-actions button`.
- `C08M-03` | `P1` | `web/styles.css:674-684,718-728` | Move history scrub & ply buttons are undersized for touch on both viewports: `#scrub-first`/`#scrub-live` (`29x22px`), `#scrub-prev`/`#scrub-next` (`22.5x22px`), `.move-ply` (`144x25px` at `390x844`, `129x25px` at `360x740`). | In `@media (max-width: 640px)`, set `.scrub-btn { min-width: 44px; min-height: 44px; }` and `.move-ply { min-height: 44px; display: flex; align-items: center; }`.
- `C08M-04` | `P1` | `web/styles.css:193-202,805-809` & `web/index.html:195` | Inside `#autopsy-drawer`, `#close-autopsy-btn` (`.btn-icon`) is `32x32px` and shrinks horizontally next to `#toggle-eval-btn` (`95x50px` / `87x50px`), measuring `29x32px` at `390x844` and `26x32px` at `360x740`. | Set `.btn-icon { min-width: 44px; min-height: 44px; flex: 0 0 auto; }` in `@media (max-width: 640px)` and add `white-space: nowrap;` to `#toggle-eval-btn`.
- `C08M-05` | `P2` | `web/styles.css:764-775` | `.autopsy-panel` uses `height: 100vh;` (`844px` / `740px`), which can clip `.autopsy-footer` behind mobile browser dynamic toolbars. | Update `.autopsy-panel` (`web/styles.css:768`) to `height: 100vh; height: 100dvh;`.
