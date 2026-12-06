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

> **Important:** Both `Stock T=1 + MTP` (40L) and `Looped T=3 + MTP` (72L) arms below ran on this **StereoSurfer oMLX** stack (`origin/main@8b15365` + `#6015` + `#6021` + `#6023` + `#6017` Looped-MTP fix). Below is both the engine-level comparison vs. unoptimized upstream `oMLX 0.8.5` / `origin/main` and the 40L vs. 72L model comparison.

**Checkpoint:** `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (4-bit `oQ4e`, lossless BF16 KV cache unless noted, `temperature=0.0`, strict `stop`-only grading, Looped `T=3` with `ω=0.0`).

### Engine Upgrades vs. Upstream (`oMLX 0.8.5` / `origin/main` / Draft `#6017`)
| Upgrade | Baseline | StereoSurfer oMLX | Measured Gain |
|---|---|---|---|
| **72L Looped + Lightning MTP** (this branch) | Draft `#6017`, `c=1` no-MTP: `67.8–68.6 tok/s` | `c=1` **bit-exact** `84.5–118.3 tok/s` | **Up to +74% (`1.74×`) at same `c=1`** (`1653/1653` greedy parity) |
| **16K Cross-Boundary Repeat TTFT** (`PR #6023`) | `oMLX 0.8.5`: `8,192/16,201` hit, `1.49s` TTFT (`72.22` wall) | `16,196/16,201` hit, **`0.167s` TTFT** (`123.44` wall) | **`8.93×` faster TTFT**, **`+70.9%` wall tok/s**, `0 B` extra SSD on one-off prompts |
| **PLE SSD Eviction & Cold Prefill** (`PR #6021`) | `origin/main` (`mtp=False`): 4K evicted `8.587s`; cold `1.603s`/`3.378s` | 4K evicted **`1.661s`**; cold **`1.048s`** / **`2.260s`** | **`5.17×` faster eviction recovery**, **`1.53× / 1.49×` cold prefill** (`0` extra RAM) |
| **QSA KV Cache Quantization** (`PR #6015`) | `oMLX 0.8.5`: silently ignored (remained BF16 `643.5 MiB` @ 32K) | `affine4`: **`227.25 MiB` @ 32K** (`-439 MiB` @ 21K peak, Needle `5/5`) | **`-64.7%` KV RAM** (tradeoff: `-25%` unspeculative decode; intended for long-ctx / 32–64 GB Macs) |
| **16K 40L Decode & Parity** (incl. upstream `#5953`) | `oMLX 0.8.5` 16K `repeat_3`: `122.75 tok/s` | **`133.54 tok/s`** (`+8.8%` via upstream `#5953`); `11/11` HTTP tests match `0.8.5` | Exact SHA-256 greedy parity across all 11 HTTP tests |

### Throughput & Bit-Exact Parity (Same StereoSurfer oMLX Stack)
| Mode | Concurrency | Speed | Notes | Peak RAM |
|---|---:|---:|---|---:|
| Looped `T=3` (MTP Off, `#6017` base) | 1 | `67.8–68.6 tok/s` | Baseline | `21.0 GiB` |
| **StereoSurfer `T=3 + MTP`** | 1 | **`84.5–118.3 tok/s`** | **Up to +74% at `c=1`**, **100% bit-exact** (`75–76%` accept) | `21.8–22.5 GiB` |
| **StereoSurfer `T=3 + MTP`** (short probe) | 4 | **`168.8 tok/s`** | **`+42.7%` vs `c=1` probe**, `78.3%` accept (`1024`-tok cap) | `23.2 GiB` |
| Full 183-task suites (`40L T=1` / `72L T=3`) | 4 | `168–199` / **`100–119 tok/s`** | `1.91M` tokens total across both arms, `0` crashes | `22.6–26.7` / `23.5–30.7 GiB` |

### Accuracy (`n = 183` Across 3 Public Benchmarks)
| Benchmark | Stock `T=1 + MTP` | **Looped `T=3 + MTP`** | Delta | Notes |
|---|---:|---:|---:|---|
| **`AIME 2025`** (`n=30`, `28,672` cap) | `24/30` (`80.0%`) | **`26/30` (`86.7%`)** | **`+6.7 pp`** | Part II `15/15 (100%)`, `-8.8%` tokens, cap hits `6 → 3` |
| **`BFCL v3`** (`n=120`, AST exact) | `111/120` (`92.5%`) | `111/120` (`92.5%`) | `0.0 pp` (`+1/-1`) | `multiple 96.7%`, `parallel_multiple 88.3%` |
| **`LiveCodeBench v6 Hard 33`** (`1,321` tests) | `10/33` (`30.3%`) | `10/33` (`30.3%`) | `0.0 pp` (`+2/-2`) | Matches upstream H100 `T=3 ω=0`; Sushi-10 `4/10 → 5/10` |

> **Disclosures:** Benchmarks above ran on a 4-bit uncensored checkpoint (`dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`) rather than upstream FP8 weights, with `ω=0.0` (no `LoopCD-Hidden` yet).
