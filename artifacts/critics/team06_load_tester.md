# Team 06 Load Tester Report (`@c06-load-tester`)

Target: `c:\Users\nkris\Downloads\RageBaitChessRL\server.py` (port `18006`, 8 concurrent async sessions, 4-5 moves/session).

## Benchmark Summary Table

| Metric | Run A (`CUDA_VISIBLE_DEVICES=""`, `STOCKFISH_POOL_WORKERS=2`) | Run B (`DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=-1`, `STOCKFISH_POOL_SIZE=2`) |
|---|---|---|
| `/api/health` `device` / `cuda` | `cuda` / `true` | `cpu` / `false` |
| `/api/health` `engine_pool_size` (actual `stockfish.exe` children) | `4` (4 PIDs) | `2` (2 PIDs) |
| Concurrent Sessions / Total Moves | 8 / 39 (0 errors, 0 HTTP 5xx, 0 timeouts) | 8 / 39 (0 errors, 0 HTTP 5xx, 0 timeouts) |
| Total Elapsed / Throughput | `9.647s` / `4.043 moves/s` | `14.683s` / `2.656 moves/s` |
| Move Latency (`min` / `p50` / `p95` / `p99` / `max`) | `0.415s` / `1.358s` / `2.002s` / `2.491s` / `2.516s` | `n/a` / `2.399s` / `2.857s` / `3.315s` / `3.491s` |
| RSS Memory Startup (Server + Stockfish = Total) | `655.82 + 760.30 = 1416.12 MB` | `976.69 MB` total |
| RSS Memory Peak (Server + Stockfish = Total) | `1150.97 + 931.75 = 2082.11 MB` | `1080.15 MB` total |
| RSS Memory After Sessions (Server + Stockfish = Total) | `1150.36 + 931.75 = 2082.11 MB` | `1080.15 MB` total |
| Cross-Session Isolation (8/8 sessions, unique FENs) | PASS (`8/8` `isolation_ok=True`, `8` unique FENs) | PASS |
| Graceful Shutdown & Child `stockfish.exe` Exit | `proc.terminate()` -> `0.141s`, `surviving_sf_pids=[]` | `proc.terminate()` -> clean, 0 survivors |

## Findings

`[C06L-01] | [P1] | server.py:819-825 | PORT env var is ignored because argparse sets --port default=8000 without reading os.environ.get("PORT"). Repro: launching server.py with PORT=18006 required explicit --port 18006 CLI flag to bind 18006. | Change parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000"))) (and similarly HOST for --host).`

`[C06L-02] | [P1] | server.py:50,459 | STOCKFISH_POOL_WORKERS env var is ignored; server.py only reads STOCKFISH_POOL_SIZE (default "4"). Repro: launching server.py with STOCKFISH_POOL_WORKERS=2 produced /api/health engine_pool_size=4 and 4 child stockfish.exe processes (PIDs 732, 15620, 17840, 20292, 760.30 MB startup RSS), whereas STOCKFISH_POOL_SIZE=2 correctly capped at 2 workers. | Read os.environ.get("STOCKFISH_POOL_WORKERS") or os.environ.get("STOCKFISH_POOL_SIZE", "4") at server.py:50 and server.py:459.`

`[C06L-03] | [P2] | server.py:82-89 | Setting CUDA_VISIBLE_DEVICES="" on Windows does not disable CUDA in PyTorch; resolve_device() fell back to torch.cuda.is_available() == True and loaded weights on cuda (Run A: 1416.12 MB startup -> 2082.11 MB peak RSS vs Run B DEVICE=cpu: 976.69 MB -> 1080.15 MB). | In resolve_device(), return torch.device("cpu") when os.environ.get("CUDA_VISIBLE_DEVICES", None) is "" or "-1" before checking torch.cuda.is_available().`

`[C06L-04] | [P2] | server.py:730-738 | Unbounded pool.acquire() inside asyncio.to_thread(_run_human_and_bot_turn) queues requests without timeout or backpressure; under 2 workers x 8 sessions, p50/p95/p99 latency rose from 1.358s/2.002s/2.491s (4 workers) to 2.399s/2.857s/3.315s (2 workers) and throughput dropped from 4.043 to 2.656 moves/s. Under higher concurrency (up to MAX_SESSIONS=64), unbounded waiting can exhaust the AnyIO worker threadpool. | Add a bounded timeout to StockfishPool.acquire(timeout=...) and map queue.Empty to HTTP 503 ("Engine pool busy").`
