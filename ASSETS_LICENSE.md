# Third-Party & Local Asset Licenses

All frontend dependencies and media assets are vendored locally under `web/` so runtime requires zero external network requests.

| Asset / Component | Location | License | Attribution / Notes |
|---|---|---|---|
| **chessground** (`v9.1.1`) | `web/vendor/chessground.min.js`, `web/vendor/chessground.base.css`, `web/vendor/chessground.brown.css` | **GPL-3.0** | Interactive chess board library by Lichess (`lichess-org/chessground`). |
| **chess.js** (`v1.0.0-beta.8`) | `web/vendor/chess.js` | **BSD-2-Clause** | Client-side chess move validation and PGN/FEN utilities (`jhlywa/chess.js`). |
| **SVG Chess Pieces** | `web/assets/pieces/{w,b}{K,Q,R,B,N,P}.svg` | **CC0 1.0** | Clean Staunton-inspired vector silhouettes generated locally for this project; dedicated to the public domain. |
| **WAV Sound Effects** | `web/assets/sounds/{move,capture,check,banter}.wav` | **CC0 1.0** | Synthesized locally using Python `wave`/`math`; dedicated to the public domain. |
| **Stockfish 19** | `bin/stockfish.exe` | **GPL-3.0** | Open-source chess engine used for MultiPV analysis and hybrid search (`official-stockfish/Stockfish`). |
