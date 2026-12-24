# Team 04 Critic: CPU-Only RL Inference Benchmark (`c04-rl-cpu-bench`)

## Artifact & Environment
- **Weights**: `models/ragebait_policy_cycle_3.pt`
- **Size**: `1,563,945` bytes (`1.49 MiB`)
- **SHA-256**: `DAA081FA1F994EE6150C5F98319B9CD5188A48217D6E5982DE3045DDB670A962`
- **Model Config**: `d_in=56`, `dropout=0.0`
- **Strict CPU Boot (`CUDA_VISIBLE_DEVICES="-1"`)**: `torch.cuda.is_available() == False`, `server.resolve_device() == "cpu"`, `RageBaitAgent(...).device == "cpu"`

## Benchmark Results (`models/ragebait_policy_cycle_3.pt`)

| Metric / Config | Threads | K | Result | Target | Status |
|---|---|---|---|---|---|
| Cold Load Time (`load_checkpoint`, `cpu`) | default (8) | — | `40.89 ms` (strict CPU) / `73.51 ms` (first run) | — | PASS |
| Cold Load Time (`load_checkpoint`, `cpu`) | 2 | — | `18.35 ms` (warm OS cache) | — | PASS |
| RSS RAM Before Load (`WorkingSetSize`) | — | — | `511.78 MB` | — | — |
| RSS RAM After Load (`WorkingSetSize`) | — | — | `520.61 MB` (`+8.83 MB` delta) | — | PASS |
| Forward Latency (50 warmup + 500 iters) | default (8) | 16 | p50 `2.069 ms` / p95 `5.187 ms` / p99 `7.192 ms` / mean `2.436 ms` | `< 10 ms` | PASS |
| Forward Latency (50 warmup + 500 iters) | default (8) | 32 | p50 `1.442 ms` / p95 `3.630 ms` / p99 `5.038 ms` / mean `1.720 ms` | `< 10 ms` | PASS |
| Forward Latency (50 warmup + 500 iters) | 2 | 16 | p50 `0.874 ms` / p95 `1.784 ms` / p99 `2.523 ms` / mean `0.979 ms` | `< 10 ms` | PASS |
| Forward Latency (50 warmup + 500 iters) | 2 | 32 | p50 `1.201 ms` / p95 `3.496 ms` / p99 `5.365 ms` / mean `1.530 ms` | `< 10 ms` | PASS |
| CUDA vs CPU Logit Parity (`[20, 32, 56]`) | — | 32 | max abs diff `1.61e-4`, mean abs diff `4.28e-5`, argmax `20/20` (`100%`) | `100%` argmax | PASS |

## Tickets

- `C04B-01 | P1 | server.py:437 | Root Cause: No torch.set_num_threads or torch.set_num_interop_threads call in server.py or ragebait_uci.py. PyTorch defaults to torch_num_threads=8 and torch_num_interop_threads=8, causing OpenMP oversubscription on 2-vCPU containers (HF Spaces). Executed Repro: K=16 CPU forward latency degraded 2.37x at p50 (0.874 ms @ 2 threads -> 2.069 ms @ 8 threads) and 2.85x at p99 (2.523 ms -> 7.192 ms). | Exact Surgical Fix: In server.py lifespan() (after state.device = resolve_device() at line 441) and ragebait_uci.py ensure_initialized(), when device.type == "cpu", call torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2"))) and torch.set_num_interop_threads(1) (guarded by try/except RuntimeError).`
- `C04B-02 | P1 | src/ragebait_agent.py:485 | Root Cause: RageBaitAgent.__init__ loads policy_net and value_net without calling .eval() or requires_grad_(False) (unlike server.py:444-450). Executed Repro: Booting RageBaitAgent(engine=None, weights_path=..., mode="ragebait", live_mode=True) under CUDA_VISIBLE_DEVICES="-1" produced agent.policy_net.training=True and agent.value_net.training=True. Currently masked by dropout=0.0 in cycle_3, but breaks determinism if a future checkpoint sets dropout > 0. | Exact Surgical Fix: In src/ragebait_agent.py:485-512, after assigning self.policy_net and self.value_net, call .eval() and set p.requires_grad_(False) on all parameters when live_mode=True (or unconditionally for inference-only agents).`
- `C04B-03 | P2 | src/train_rl.py:289 | Root Cause: Training entrypoint hard-requires CUDA (raise RuntimeError if not torch.cuda.is_available()), whereas all inference paths (server.py:82, src/policy_net.py:331 map_location=dev, src/ragebait_agent.py:260) cleanly fall back to CPU. | Exact Surgical Fix: No change needed for production CPU inference; optionally add a --device cpu flag in src/train_rl.py only if CPU CI smoke-testing of PPO updates is desired.`
