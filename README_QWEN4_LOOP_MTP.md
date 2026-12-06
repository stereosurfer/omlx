# StereoSurfer oMLX — Qwen4-35B-A3B Looped Recurrent Depth + Bit-Exact Lightning MTP

This branch (**`stereosurfer-qwen4-loop-mtp`**) packages StereoSurfer's Qwen4 performance/reliability PR stack together with upstream recurrent-depth adapter support and a full **Looped + Bit-Exact Lightning MTP** integration on top of [`jundot/omlx`](https://github.com/jundot/omlx) (Apache License 2.0).

> **Attribution & License:** Derived from `jundot/omlx` (`origin/main` @ `8b15365`, Apache-2.0; retain the root `LICENSE`), integrating draft [PR #6017](https://github.com/jundot/omlx/pull/6017) with [Jason Titus's `Looped-Qwen4-35B-A3B`](https://github.com/jasontitus/loopedqwen) (`sliderforthewin/Looped-Qwen4-35B-A3B`, MIT) and evaluated on [`dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`](https://huggingface.co/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp).

---

## Included Patch Stack (`origin/main@8b15365` + 4 Commits)

1. **`4eecb2d`** ([`jundot/omlx#6015`](https://github.com/jundot/omlx/pull/6015)): `affine4` / `affine8` KV cache quantization support on Qwen4 QSA layers.
2. **`76a2bd5`** ([`jundot/omlx#6021`](https://github.com/jundot/omlx/pull/6021)): Batched cross-shard PLE `pread` runs + `mincore` residency probe for SSD-offloaded Qwen4 PLE.
3. **`211c33c`** ([`jundot/omlx#6023`](https://github.com/jundot/omlx/pull/6023)): Prefix-cache boundary tail promotion for repeated displaced prompt suffixes.
4. **`a0933d3`**: Draft `#6017` `loop_adapter_mlx` loader + **Looped + Bit-Exact Lightning MTP**:
   - Row-exact `_loop_matmul` slicing during multi-row verify windows (`row_exact=True`), restoring full Lightning MTP speculative decoding across all looped passes (`T=2` 56L / `T=3` 72L).
   - Fixed `loop_cd_ref="prev"` stale `m_prev` bug, `_hc_write` flush boundaries, `loop-<sig>` SSD cache numerics revision isolation, and accurate 18-QSA-layer prefill memory profiling.
   - Regression tests: **370 passed, 6 skipped** across `test_mlx_vlm_qwen4_exp_compat.py`, `test_affine4_integration.py`, `test_qwen4_qsa_decode_gather.py`, `test_qwen4_runtime_ple_fork_cpu.py`, `test_scheduler_boundary_completion.py`, and `test_scheduler_prefill_memory_guard.py`.

---

## Quick Reproduction (Apple Silicon Mac)

```bash
# 1. Clone this branch & build native Metal kernels
git clone -b stereosurfer-qwen4-loop-mtp https://github.com/stereosurfer/omlx.git omlx-stereosurfer-loop
cd omlx-stereosurfer-loop
# (Install dependencies into your Python 3.11+ MLX env, then build kernels)
make kernels

# 2. Download the base MLX Qwen4-35B-A3B-MTP model + 22.8 MB Looped T=3 sidecar
#    Sidecar files from https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B (folder mlx/default_t3/):
#      - loop_adapter_mlx.safetensors
#      - loop_adapter_mlx.json
#    Place (or symlink) those two files directly inside your Qwen4-35B model directory.
#    Tip: Symlink the model directory into a second folder with the sidecar to keep separate
#    "Fast (T=1, 40L)" and "Deep (T=3, 72L)" entries with zero extra disk usage.

# 3. Serve locally on loopback
python -m omlx.cli serve --host 127.0.0.1 --port 8011 --model-dir ~/.omlx/models
```

---

## Verified Benchmarks (`Apple M5 Max 128 GB`, `mlx 0.32.5`)

**Checkpoint:** `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (4-bit `oQ4e`, lossless BF16 KV cache, `temperature=0.0`, strict `stop`-only grading, `concurrency=4`, Looped `T=3` with `ω=0.0`).

### Throughput & Bit-Exact Parity
| Mode | Concurrency | Speed | Notes | Peak RAM |
|---|---:|---:|---|---:|
| Looped `T=3` (MTP Off, `#6017` base) | 1 | `67.8–68.6 tok/s` | Baseline | `21.0 GiB` |
| **StereoSurfer `T=3 + MTP`** | 1 | **`84.5–118.3 tok/s`** | **100% bit-exact greedy match vs no-MTP**, `75–76%` accept | `21.8–22.5 GiB` |
| **StereoSurfer `T=3 + MTP`** | 4 (probe) | **`168.8 tok/s`** | **2.5× vs no-MTP**, `78.3%` accept | `23.2 GiB` |
| Long-context soak (`T=1` / `T=3`) | 4 | `168–199` / `100–119 tok/s` | 1.91M tokens generated, 0 crashes | `22.6–30.7 GiB` |

### Accuracy (`n = 183` Across 3 Public Benchmarks)
| Benchmark | Stock `T=1 + MTP` | **Looped `T=3 + MTP`** | Delta | Notes |
|---|---:|---:|---:|---|
| **`AIME 2025`** (`n=30`, `28,672` cap) | `24/30` (`80.0%`) | **`26/30` (`86.7%`)** | **`+6.7 pp`** | Part II `15/15 (100%)`, `-8.8%` tokens, cap hits `6 → 3` |
| **`BFCL v3`** (`n=120`, AST exact) | `111/120` (`92.5%`) | `111/120` (`92.5%`) | `0.0 pp` (`+1/-1`) | `multiple 96.7%`, `parallel_multiple 88.3%` |
| **`LiveCodeBench v6 Hard 33`** (`1,321` tests) | `10/33` (`30.3%`) | `10/33` (`30.3%`) | `0.0 pp` (`+2/-2`) | Matches upstream H100 `T=3 ω=0`; Sushi-10 `4/10 → 5/10` |

> **Disclosures:** Benchmarks above ran on a 4-bit uncensored checkpoint (`dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`) rather than upstream FP8 weights, with `ω=0.0` (no `LoopCD-Hidden` yet).
