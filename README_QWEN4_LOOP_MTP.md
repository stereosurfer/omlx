# StereoSurfer oMLX — Qwen4-35B-A3B Looped Recurrent Depth + Bit-Exact MTP & DFlash2

> **Experimental Source-Only M5 Max (128 GB) Integration Reference Branch:** Consolidates multiple in-flight upstream PRs and StereoSurfer optimizations into one reproducible stack for developers and advanced users building from source (`make dev` / `make kernels`). **No `.dmg` / binary releases and no general-machine end-user support**; clean standalone features are upstreamed individually to [`jundot/omlx`](https://github.com/jundot/omlx).
>
> - **Single Unified Branch:** `stereosurfer-qwen4-loop-mtp` now supersedes and includes `exp/qwen4-qsa-nvfp4-fp8-72l` (`3904f5c`, kept as a read-only milestone ref for prior NVFP4/SSD benchmark links).
> - **Master Lab Notes & Benchmark Index:** [Apple Silicon M5 Max Lab Notes & Benchmark Index](https://gist.github.com/stereosurfer/9b8b43f65e213652b105dd05e9daf48d)

This branch (**`stereosurfer-qwen4-loop-mtp`**) packages StereoSurfer's complete Qwen4 optimization stack on top of [`jundot/omlx`](https://github.com/jundot/omlx) (Apache License 2.0): upstream-merged SSD PLE batching, `affine4` QSA KV quantization, prefix-cache tail promotion, draft `#6017` recurrent-depth Looped execution (including LoRA projection sites), optional `LoopCD-Hidden`, **Bit-Exact Lightning MTP**, **40L + 72L Looped Bit-Exact `DFlash2`**, **Native QAT NVFP4 QSA KV + Compact FP8 Indexer + 5-Tensor Paged SSD (`<2K` BF16 lazy promotion)**, **16 KiB-aligned `F_NOCACHE` parallel SSD cache I/O**, and **GPU-resident DFlash2 confidence truncation**.

> **Attribution & License:** Derived from `jundot/omlx` (`origin/main` @ `546aa68`, Apache-2.0; retain root `LICENSE`), integrating draft [PR #6017](https://github.com/jundot/omlx/pull/6017) (`@joshuaswarren`, including `@cropduster`'s `9194a2e9` LoRA pairs), `@joshuaswarren` (`#6027`), `@DT-HJ` (`#6079` and `exp/qwen4-qsa-nvfp4-fp8-indexer`), `@bleugreen` (`#5994`), `@energypantry`, MFlashKV-inspired SSD cache work (`#6240`/`#6241` `@masterfasa`), [Jason Titus's `Looped-Qwen4-35B-A3B`](https://github.com/jasontitus/loopedqwen) (`sliderforthewin/Looped-Qwen4-35B-A3B`, MIT), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), consolidated Metal 4 NAX kernels and M5 tiles from upstream PRs/forks (`jundot/omlx#5994`, `#6026`, `#5935`, `#5943`, `#5956`, `#6032`, `#6049` and `arniwesth/omlx#1`, `#3`, `#4`, `#5`), and evaluated on [`dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`](https://huggingface.co/dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp).

---

## Included Patch Stack (`origin/main@546aa68` [includes merged `#6021` `ae58f5f7`] + 14 Feature/Fix Groups)

1. **`df9b7e2`** ([`jundot/omlx#6015`](https://github.com/jundot/omlx/pull/6015), PR head `5efc370`): `affine4` / `affine8` KV cache quantization support on Qwen4 QSA layers, plus `batched_rows_attention` guard for `BatchQSAQuantizedKVCache`.
2. **`1ba3a16`** ([`jundot/omlx#6023`](https://github.com/jundot/omlx/pull/6023)): Prefix-cache boundary tail promotion (`8.93×` faster repeat TTFT, `0 B` extra SSD on one-off prompts).
3. **`991e47a`**: Draft `#6017` `loop_adapter_mlx` loader + **Looped + Bit-Exact Lightning MTP**:
   - Row-exact `_loop_matmul` slicing during multi-row verify windows (`row_exact=True`), restoring full Lightning MTP speculative decoding across all looped passes (`T=2` 56L / `T=3` 72L).
   - Fixed `loop_cd_ref="prev"` stale `m_prev`, `_hc_write` flush boundaries, `loop-<sig>` SSD cache revision isolation, and 18-QSA-layer prefill memory profiling (`370 passed, 6 skipped`).
4. **`1eee2b7`**: Optional **`LoopCD-Hidden`** runtime control (`loop_cd_omega`, `loop_cd_ref` in `ModelSettings` / `EnginePool` / `model_profiles`), per-request non-thinking gating, and **72L `affine4` QSA compatibility** (`BatchQSAQuantizedKVCache` prefill pricing + `Qwen4ExpAdapter.serves() -> False`; `628 passed, 6 skipped`).
5. **`4c652e7`**: Absorbed `#6017` LoRA pairs (`9194a2e9`, e.g., `Qwen3.8-Flash-Next` 700 LoRA sites) with `row_exact=True` MTP verify parity, `sushi_compat` guard, and `#6065` looped PLE scheduling (`899 passed, 6 skipped`).
6. **`8bc243a`**: **72L Looped + Bit-Exact `DFlash2`** (`capture_layer_ids` / `draft_capture` across prelude, pass-0 boundary, final core pass `p == T - 1`, and coda; `183 passed` across `test_mlx_vlm_qwen4_exp_compat.py` + `test_dflash_batched.py`).
7. **`987dcf9..443f552`**: **Skinny NAX 8-bit & Batched Verify Prerequisites** — 8-bit `group_size=128` skinny QMM (`7..8`-row verify), batched MoE verify/decode acceleration, `DFlash` prefill seed capture bounding (`#5901`), and opt-in `OMLX_QWEN4_SINGLE_ROW_NAX_VERIFY=1` (`verify_rows >= 6`).
8. **`1fcb906`**: **Consolidated M5 Max Metal 4 NAX Stack (`OMLX_QWEN4_M5_NAX_UNIFIED=1`, default ON)** — Expert-deduplicated MoE NAX verify (`arniwesth/omlx#1`), 3-launch NAX HC verify (`arniwesth/omlx#3`), leak-free batched-only GDN sigmoid mega-kernel (`batch * Hv >= 60`, `arniwesth/omlx#4/#5`), `>= 16384` sparse-only QSA NAX (`sparse_gqa_attention` + `sparse_gqa_attention_batched`, `arniwesth/omlx#4/#5`, `jundot/omlx#6049`), short MoE sorted QMV (`jundot/omlx#6032`), and pruned positive-only M5 row-exact tiles (`jundot/omlx#5943/#5956/#5935`).
9. **`fa3ef6f..43cc84e`**: **Single-Resident Request-Level Dynamic Loop Depth (`T=1..T`) & Option B Depth-Namespaced Prefix Cache** — Per-request `loop_passes` / `loop_non_thinking_passes` / `reasoning_effort` routing with zero-overhead 40L fast path (`eff == 1`), mixed-batch `[1,2,3]` inactive-pass sanitization + surgical `ArraysCache` empty-slot safety, depth-namespaced Prefix Cache (`loop_passes:<T_eff>`) across Hot / Flat SSD V3 / Split-GDN SSD (`_inactive_loop_slot_range` with `VLMModelAdapter`), and `loop_passes`-isolated DFlash2 `_KeptContext`.
10. **`6c92ac8..6dc239f`**: **Optional Thinking-Control Processors (`ThinkingBudgetProcessor` soft wrap-up / loop guard + `ThinkingPresencePenaltyProcessor`)** — Strictly opt-in / default-off (`thinking_soft_close=False`, `thinking_loop_ngram_size=0`, `thinking_presence_penalty=0.0`), full `DFlash2`/VLM-MTP snapshot/restore compatibility (`supports_vlm_mtp_processing`), wired in `SamplingParams`, `VLMBatchedEngine`, `BatchedEngine`, and `Scheduler`.
11. **`2458542..1c6bdc1`** ([`stereosurfer/omlx#1`](https://github.com/stereosurfer/omlx/pull/1)): **Qwen4 Native Per-Segment Chat Encoder & Strict 6-Token-ID Output Parser (Item #3)** — Direct `TokenizedPrompt` emission (`im_start`, `im_end`, `think_open/close`, `tool_call_open/close`), `tiktoken` `Qwen4Tokenizer` anti-spoofing fix (`tokenize_segment(..., allow_special=...)`), all 5 Opus High §2.4 defensive hardening fixes, B1 `30/30` token-ID parity, B4 `988 passed` (`20/20` post-merge), B2/B3 live VLM/spoof/budget/prefix-cache GPU smoke verified (`1282/1287` = `99.6%` exact repeat, `1282/1319` = `97.2%` Turn 2), clean uncached M5 Max 35B speed & bit-exact parity (`143.96` vs `141.22 tok/s`, `+1.94%`, identical JSON `text_sha256` `4aca0974...`), live `:8001` `0.8.5 (4187)` HTTP chat/anti-spoofing/tool-call pass (`live_8001_4187_verify.json`), and §2.5 channel/parser limitations documented in PR #1.
12. **`b8bd2e6..1f098ca`**: **Native QAT NVFP4 QSA KV (`4.00×`) + Compact FP8 Indexer + 5-Tensor Paged SSD + `<2,048` BF16 Short-Context Lazy Promotion + 16K Mixed-QSA Ragged Rollback Fix** — ports `@DT-HJ`'s NVFP4/FP8/5-tensor stack onto 40L/72L + DFlash2 + NAX Split-K (`mean_kl=0.000124`, `32/32` top-1, `32K/64K/128K` NIAH pass at `24.482 GB` peak), keeps `<2,048` contexts in BF16 with lazy NVFP4 promotion (`40L 63t` `201.06 tok/s`, `72L` `+12.3%`), and fixes the `skip_last=True` mixed-QSA `broadcast_shapes` crash across 16K ragged rollback ([NVFP4 72L Gist](https://gist.github.com/stereosurfer/f7bf24145cc0e99bea28a070d606e7e6), [Short-Context BF16 Residency Gist](https://gist.github.com/stereosurfer/0d6edb53ac70e7d94751d4704d67da25), [16K Fix & GPU Conf Gist](https://gist.github.com/stereosurfer/d9bdd017664ceb0788b1612306e05cf9)).
13. **`eada1d8..3904f5c`**: **16 KiB-Aligned `F_NOCACHE` Safetensors SSD Cache I/O & 4-Worker Parallel `pread` (default ON on macOS)** — adds `safetensors_nocache.py` wired into `paged_ssd_cache.py`, `prefix_cache.py`, `vision_feature_cache.py`, and `scheduler.py` (`warm_files()` bypass); eliminates `99.0%–99.9%` persistent UBC bloat (`100.0% → 0.97%` on 72L 32K, `0 MiB` UBC post-exit), speeds cold `hot=4G` restore (`1.765s → 1.461s`, `-17.2%`), remains 100% backward-compatible with legacy 8B-padded safetensors cache files (`9/9` NIAH SHA-256 exact), and exposes `=0` kill-switches.
14. **`9906721..6ebea5e`**: **GPU-Resident DFlash2 Confidence Truncation (`min_conf=0.35`, `cumulative` by default)** — Eliminated the dual-bandwidth full-vocab `float32` logits copy and concurrent short-row batch collapse seen in archived PR [`#3`](https://github.com/stereosurfer/omlx/pull/3): added single-launch Metal kernel `omlx_dflash2_select_conf` / `select_fused_with_conf` (leaving `select_kernel` untouched when `min_conf == 0.0`) paired with pure-GPU `int32 (1,)` prefix reduction (`gpu_confidence_prefix_length`, `batch_agg=mean`, `per_step`/`cumulative`, `sync`/`zero_sync`, optional `conf_batch_ladder`). Enabled by default (`OMLX_DFLASH_MIN_CONF=0.35`, `CONF_MODE=cumulative`, `CONF_SOURCE=top16`, `CONF_BATCH_AGG=mean`, `CONF_SYNC_MODE=sync`, `CONF_BATCH_LADDER=""`) for fused-eligible DFlash2 checkpoints (`selector_top_k == 16`, `selector_rank % 32 == 0`, `block_size - 1 <= 32`) under both `dflash_verify_mode="dflash"` and `"adaptive"` (`None`), and disabled cleanly via `dflash_verify_mode="off"` or `OMLX_DFLASH_MIN_CONF=0`/`off`. Verified on M5 Max 35B (`Qwen4-35B-A3B-Uncensored-oQ4e-loop72` + `DFlash2 b=8`, `OMLX_QWEN4_M5_NAX_UNIFIED=1`): `c=1` `T=3` **`132.55 tok/s`** (**`+17.66%`** vs `b8_base` `112.66`, **`+10.15%`** vs `b4_base` `120.34`, `36/36` bit-exact `full_channel_sha256`) and `T=1` **`187.09 tok/s`** (**`+11.42%`** vs `b8_base` `167.91`, **`+4.49%`** vs `b4_base` `179.05`); warm 3-repeat `c=4` median `T=1` **`289.35 tok/s`** (**`+13.51%`** vs `b8_base` `254.92`, **`+0.78%`** vs `b4_base` `287.11`) and `T=3` **`165.04 tok/s`** (`-4.83%` vs `b8_base` `173.41`, eliminating `#3`'s `-10.1%..-48.0%` cliff); zero-env dual-mode 35B smoke (`dflash` `133.47 tok/s`, `adaptive` `120.79 tok/s`, `100%` SHA-256 exact); `102 + 5` unit tests passed (`evidence/20261209-dflash-gpu-conf/REPORT.md`).

---

## Quick Reproduction & Recommended Dual-Profile Settings

```bash
# 1. Clone this branch & build native Metal kernels
git clone -b stereosurfer-qwen4-loop-mtp https://github.com/stereosurfer/omlx.git omlx-stereosurfer-loop
cd omlx-stereosurfer-loop
make kernels

# 2. Download models (zero duplicate weight copies via symlinks):
#    a) Base 4-bit MLX checkpoint: dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp
#    b) 22.8 MB Looped T=3 sidecar: sliderforthewin/Looped-Qwen4-35B-A3B (folder mlx/default_t3/)
#       -> Symlink base checkpoint into a second folder and link loop_adapter_mlx.{json,safetensors} there
#          to run both Fast (40L) and Deep (72L) side-by-side with no extra weight storage.
#    c) 754 MB DFlash2 block drafter: RadixArk/Qwen4-35B-A3B-Dflash2

# 3. Serve locally on loopback
python -m omlx.cli serve --host 127.0.0.1 --port 8011 --model-dir ~/.omlx/models
```

### Recommended Settings (`4-bit oQ4e`, 22.1–22.8 GiB Peak — Coexists with Image/Video Workloads)

Both `Fast 40L` and `Deep 72L` share `qwen4_ple_ssd_offload=True`, `a8_prefill_enabled=True`, `mtp_enabled=False`, `dflash_enabled=True`, `dflash_draft_model=<path to Qwen4-35B-A3B-Dflash2>`, `dflash_verify_mode="dflash"`:

| Knob | Multi-Agent / Balanced (`c=1..4`) | Single-User Peak Latency (`c=1`) | Ultra-Long Context (`64K–164K`) |
|---|---|---|---|
| `dflash_block_size` | **`4`** (oMLX causal default) | **`8`** (full trained draft block) | `4` |
| `dflash_verify_mode` | **`"dflash"`** (full block verify) | **`"dflash"`** | `"dflash"` / `"adaptive"` |
| `turboquant_kv_enabled` | `False` (`BF16`, **22.1–22.8 GiB**) | `False` (`BF16`, **22.1–22.6 GiB**) | **`True` (`affine4`, `skip_last=True`, 27.9–29.1 GiB)** |
| `loop_cd_omega` | `0.0` (default) | `0.0` (default) | `0.0` (default) |

> **Default DFlash2 Confidence Truncation (`9906721..6ebea5e`):** Fused-eligible DFlash2 checkpoints (`selector_top_k == 16`, `selector_rank % 32 == 0`) automatically apply GPU-resident cumulative truncation (`OMLX_DFLASH_MIN_CONF=0.35`, `OMLX_DFLASH_CONF_MODE=cumulative`, `CONF_SOURCE=top16`, `CONF_BATCH_AGG=mean`) under both `"dflash"` and `"adaptive"`; set `OMLX_DFLASH_MIN_CONF=0` or `dflash_verify_mode="off"` to disable.

---

## Verified Benchmarks (`Apple M5 Max 128 GB`, `mlx 0.32.5`)

**Checkpoint:** `dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp` (4-bit `oQ4e`, PLE SSD offload, `temperature=0.0`, Looped `T=3` with `ω=0.0`).

### 1. Native `DFlash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`, `754 MB`) on 40L & 72L Looped (`max_tokens=1024`)

Same prompts, isolated subprocess per arm (`BF16 KV` unless marked `affine4`). Even without retraining the 40L DFlash2 drafter for 72L, acceptance on 72L stays **76–89.5%** with **100% SHA-256 greedy parity (`4/4`)**.

#### 40L Stock StereoSurfer oMLX (`c=1` & `c=4`)
| Arm (`40L`, 4-bit) | Peak RAM | Non-Think `c=1` (Code / Tech) | Think `c=1` (Math / Code) | `c=4` Non-Think | `c=4` Think | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| `No-Draft` | `21.07 GiB` | `74.9 / 105.0 tok/s` | `109.6 / 107.6 tok/s` | `238.55 tok/s` | `225.93 tok/s` | baseline |
| `Lightning MTP` | `22.01 GiB` | `148.0 / 143.2` (`69.5%`, `2.24 t/c`) | `162.8 / 160.4` (`80.7%`, `2.39 t/c`) | `243.20 tok/s` | `187.11 tok/s` | **100% (`4/4`)** |
| `DFlash2 b=4 adaptive` | `22.16 GiB` | `193.1 / 130.8` (`76.4%`, `2.78 t/c`) | `209.0 / 173.9` (`88.7%`, `3.36 t/c`) | `233.61 tok/s` | **`236.21 tok/s`** | **100% (`4/4`)** |
| **`DFlash2 b=4 full`** | `22.12 GiB` | `197.1 / 132.0` (`75.9%`, `2.81 t/c`) | `211.1 / 175.9` (`88.3%`, `3.38 t/c`) | **`253.56 tok/s`** | `229.13 tok/s` | **100% (`4/4`)** |
| **`DFlash2 b=8 full`** | **`22.08 GiB`** | **`202.8`** / `129.6` (`3.53 t/c`) | **`298.9 / 200.7`** (`86.8%`, `5.16 t/c`) | `208.58 tok/s` | `201.47 tok/s` | **100% (`4/4`)** |
| `DFlash2 + affine4` | `23.22 GiB` | `145.3 / 130.2` (`77.4%`) | `206.8 / 168.8` (`87.6%`) | `200.76 tok/s` | `203.22 tok/s` | 24.3K NIAH `2/2` (`66.6`) |

#### 72L Looped `T=3` (`8bc243a`, `ω=0.0`, `c=1` & `c=4`)
| Arm (`72L T=3`, 4-bit) | Peak RAM | Non-Think `c=1` (Code / Tech) | Think `c=1` (Math / Code) | `c=4` Non-Think | `c=4` Think | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| `No-Draft` | `21.61 GiB` | `59.5 / 60.0 tok/s` | `59.6 / 58.8 tok/s` | `136.79 tok/s` | `125.79 tok/s` | baseline |
| `Lightning MTP` | `22.70 GiB` | `95.5 / 87.1` (`72.9%`, `2.14 t/c`) | `104.2 / 96.2` (`79.2%`, `2.47 t/c`) | `136.31 tok/s` | `133.07 tok/s` | **100% (`4/4`)** |
| `DFlash2 b=4 adaptive` | `22.78 GiB` | `111.9 / 89.8` (`77.0%`, `2.56 t/c`) | `133.2 / 113.9` (`89.3%`, `3.38 t/c`) | `150.88 tok/s` | **`147.93 tok/s`** | **100% (`4/4`)** |
| **`DFlash2 b=4 full`** | `22.80 GiB` | **`116.2 / 92.8`** (`76.1%`, `2.82 t/c`) | `136.5 / 113.8` (**`89.5%`**, `3.44 t/c`) | **`155.05 tok/s`** | `146.14 tok/s` | **100% (`4/4`)** |
| **`DFlash2 b=8 full`** | **`22.61 GiB`** | `103.6 / 72.0` (`3.54 t/c`) | **`164.3 / 106.5`** (`87.7%`, `5.23 t/c`) | `118.85 tok/s` | `111.15 tok/s` | **100% (`4/4`)** |
| `DFlash2 + affine4` | `29.12 GiB` | `118.4 / 93.0` (`77.7%`) | `139.5 / 117.3` (`89.2%`) | `138.12 tok/s` | `130.18 tok/s` | 24.3K NIAH `2/2` (`54.9`) |

### 2. Engine Upgrades vs. Upstream (`oMLX 0.8.5` / `origin/main` / Draft `#6017`)
| Upgrade | Baseline | StereoSurfer oMLX | Measured Gain |
|---|---|---|---|
| **72L Looped + DFlash2 / MTP** | Draft `#6017`, `c=1` no-spec: `59.5–68.6 tok/s` | **DFlash2 `c=1` `116–164 tok/s`** (MTP `84.5–118.3`) | **Up to `2.76×` at `c=1`**, **100% bit-exact** |
| **40L Native DFlash2** | Unspeculative `40L` `74.9–109.6 tok/s` | **`b=8`: `202.8–298.9 tok/s`** / **`b=4 c=4`: `253.6`** | **Up to `2.73×` at `c=1`** (`22.1 GiB` peak vs `48.8 GB` 8-bit) |
| **16K Cross-Boundary Repeat TTFT** (`PR #6023`) | `oMLX 0.8.5`: `8,192/16,201` hit, `1.49s` TTFT | `16,196/16,201` hit, **`0.167s` TTFT** (`123.44` wall) | **`8.93×` faster TTFT**, **`+70.9%` wall tok/s** |
| **PLE SSD Eviction & Cold Prefill** (`PR #6021`, **merged**) | `origin/main` (`mtp=False`): 4K evicted `8.587s` | 4K evicted **`1.661s`**; cold `1.048s / 2.260s` | **`5.17×` faster eviction recovery**, `1.53× / 1.49×` cold prefill |
| **QSA KV Quantization** (`PR #6015`) | `oMLX 0.8.5`: silently ignored (BF16) | `affine4`: `227.25 MiB` @ 32K / `1,665 MiB` @ 135K | **`-64.7%` to `-67.9%` QSA KV RAM** |

### 3. Accuracy (`n = 183` Across 3 Public Benchmarks, Strict `stop`-Only, `ω=0.0`)
| Benchmark | Stock `T=1 + MTP` | **Looped `T=3 + MTP`** | Delta | Notes |
|---|---:|---:|---:|---|
| **`AIME 2025`** (`n=30`, `28,672` cap) | `24/30` (`80.0%`) | **`26/30` (`86.7%`)** | **`+6.7 pp`** | Part II `15/15 (100%)`, `-8.8%` tokens, cap hits `6 → 3` |
| **`BFCL v3`** (`n=120`, AST exact) | `111/120` (`92.5%`) | `111/120` (`92.5%`) | `0.0 pp` (`+1/-1`) | `multiple 96.7%`, `parallel_multiple 88.3%` |
| **`LiveCodeBench v6 Hard 33`** (`1,321` tests) | `10/33` (`30.3%`) | `10/33` (`30.3%`) | `0.0 pp` (`+2/-2`) | Matches upstream H100 `T=3 ω=0`; Sushi-10 `4/10 → 5/10` |

### 4. Ultra-Long Context (`72L / 18-QSA` + `affine4` KV + `MTP`, `135K–164K`)
Verified across the `131,072`-token `qsa_fast.py` block-select boundary using 5-depth NIAH recall probes:

| Configuration | QSA KV RAM | Peak MLX RAM | Decode Speed | NIAH Recall |
|---|---:|---:|---:|---:|
| `135K` (`134,882 tok`) BF16 | `5,184.0 MiB` | `31.366 GiB` | `72.21 tok/s` | `5/5` |
| **`135K` (`134,882 tok`) `affine4` (`skip_last=True`)** | **`1,665.0 MiB (-67.9%)`** | **`27.930 GiB (-3.44 GiB)`** | **`72.13 tok/s`** | **`5/5`** |
| `135K` (`134,882 tok`) `affine4` (all 18 QSA) | `1,458.0 MiB (-71.9%)` | `27.728 GiB` | `72.02 tok/s` | `5/5` |
| `135K` `affine4` (`skip_last=True`) + `LoopCD ω=0.15` (thinking) | `1,665.0 MiB` | `27.930 GiB` | `74.12 tok/s` (`91.32%` accept) | `5/5` |
| **`164K` (`163,904 tok`) `affine4` (`skip_last=True`)** | **`2,035.0 MiB`** | **`28.844 GiB`** (`< 135K` BF16) | **`74.53 tok/s`** | **`5/5`** |
| `c=2` `16K` mixed batch (`BatchQSAQuantized × 17 + BatchQSA × 1`) | `392.8 MiB` | `25.097 GiB` | `82.56%` accept | **`10/10`** |

### 5. Optional `LoopCD-Hidden` (`ω=0.15`) Evaluation (`1eee2b7`)
- **Smoke parity & gating:** 100% bit-exact `No-MTP` vs `MTP` (`629`/`1024` tok; `64.9/65.2 → 110.7/102.3 tok/s`, `74.71%` accept), 100% SHA-256 non-thinking gate parity (`ω=0.15` vs `ω=0.0`), and `c=2` mixed batch verified (`83.16%` accept).
- **`LiveCodeBench v6 Hard 33` (`c=4`, `temp=0.0`, 32K cap):** `9/33` (`27.3%`), `21/33` cap hits, `110.24 tok/s`, `30.833 GiB` peak (`77.46%` accept) vs `ω=0.0` `10/33`, `19/33` cap hits (McNemar `p=1.0`, `+1/-2`).
- **Default recommendation:** Keep `loop_cd_omega=0.0` as default; leave `loop_cd_omega` / `loop_cd_ref` as opt-in runtime controls.

### 6. Consolidated M5 Max Metal 4 NAX Stack (`mlx 0.33.0+gdn5074`)
- **Default (`OMLX_QWEN4_M5_NAX_UNIFIED=1`, default ON, 0 env vars):** Keeps single-request (`c=1`) output **100% SHA-256 bit-exact** across 72L/40L and 16K/32K while automatically engaging the full Metal 4 NAX stack for concurrent batches and `>= 16K` sparse QSA. Opt out with `OMLX_QWEN4_M5_NAX_UNIFIED=0`.
- **Single-Row Fast (`OMLX_QWEN4_SINGLE_ROW_NAX_VERIFY=1`):** Opt-in switch additionally routes `c=1` verify (`M=8`) to NAX (`b=8` gains `+19.64%`–`+25.17%` at `c=1` over baseline, `+20.26%`–`+29.87%` over default; short `c=1` tokens differ in FP rounding while math `<boxed>2418</boxed>` and Python AST checks pass; `16K/32K` `c=1` remains SHA-256 exact).

#### Short/Medium (`72L` & `40L`, `DFlash2 b=4 / b=8`)
| Scenario | Mode | `c=1` Non-Think | `c=1` Think | `c=4` Non-Think | `c=4` Think | `c=1` SHA-256 | Peak RAM |
|---|---|---:|---:|---:|---:|---|---:|
| **`72L b=8`** | Baseline (`UNIFIED=0`) | `82.27` | `135.44` | `138.15` | `125.82` | baseline | `22.591 GiB` |
| **`72L b=8`** | **Default (0 env)** | `79.17` | `134.75` | **`163.71 (+18.50%)`** | **`162.42 (+29.09%)`** | **4/4 exact** | `22.969 GiB` |
| **`72L b=8`** | **Single-Row Fast** | **`102.82 (+24.99%)`** | **`162.05 (+19.64%)`** | **`170.18 (+23.18%)`** | **`167.98 (+33.51%)`** | FP-diff (valid) | `22.969 GiB` |
| **`72L b=4`** | Baseline (`UNIFIED=0`) | `107.75` | `132.78` | `153.20` | `142.59` | baseline | `22.755 GiB` |
| **`72L b=4`** | **Default (0 env)** | `93.22` | `118.87` | **`182.39 (+19.05%)`** | **`174.46 (+22.35%)`** | **4/4 exact** | `22.908 GiB` |
| **`72L b=4`** | **Single-Row Fast** | `100.04` | `133.91` | **`193.22 (+26.12%)`** | **`175.36 (+22.98%)`** | FP-diff (valid) | `22.928 GiB` |
| **`40L b=8`** | Baseline (`UNIFIED=0`) | `153.55` | `214.23` | `216.11` | `208.27` | baseline | `22.077 GiB` |
| **`40L b=8`** | **Default (0 env)** | `150.68` | `215.22` | **`279.73 (+29.44%)`** | **`249.31 (+19.71%)`** | **4/4 exact** | `22.180 GiB` |
| **`40L b=8`** | **Single-Row Fast** | **`192.21 (+25.17%)`** | **`266.75 (+24.51%)`** | **`276.02 (+27.72%)`** | **`261.31 (+25.47%)`** | FP-diff | `22.180 GiB` |
| **`40L b=4`** | Baseline (`UNIFIED=0`) | `191.50` | `225.38` | `282.71` | `298.03` | baseline | `22.155 GiB` |
| **`40L b=4`** | **Default (0 env)** | `177.19` | `193.69` | **`308.29 (+9.05%)`** | `291.19 (-2.30%)` | **4/4 exact** | `22.135 GiB` |
| **`40L b=4`** | **Single-Row Fast** | `185.97` | `206.72` | `306.07 (+8.26%)` | `272.22 (-8.66%)` | FP-diff | `22.135 GiB` |

#### Long Context (`16K / 32K`, `DFlash2 b=8`)
| Context | Mode | `c=1` Prefill (TTFT) | `c=1` Decode | `c=1` SHA-256 | `c=2` Agg (`per-req tok/s`) | Peak (`c1 / c2`) |
|---|---|---:|---:|---|---:|---:|
| **`16K`** | Baseline (`UNIFIED=0`) | `4619.4` (`3.907s`) | `57.79` | baseline | `23.38` (`[22.47, 53.38]`) | `23.790 / 23.768 GiB` |
| **`16K`** | **Default (0 env)** | **`6076.8 (+31.55%)`** (`2.970s`) | `58.78` (`+1.71%`) | **exact** | **`27.34 (+16.94%)`** (`[25.35, 65.98]`) | `23.790 / 23.768 GiB` |
| **`16K`** | **Single-Row Fast** | `5905.8` (`+27.85%`) | **`64.26 (+11.20%)`** | **exact** | `24.91` (`+6.54%`) | `23.790 / 23.768 GiB` |
| **`32K`** | Baseline (`UNIFIED=0`) | `4862.0` (`7.418s`) | `55.01` | baseline | `15.16` (`[15.61, 63.78]`) | `24.101 / 24.270 GiB` |
| **`32K`** | **Default (0 env)** | `4756.8` (`-2.16%`) | `52.10` (`-5.29%`) | **exact** | `14.84` (`-2.11%`) | `24.101 / 24.270 GiB` |
| **`32K`** | **Single-Row Fast** | `4881.7` (`+0.41%`) | **`63.16 (+14.82%)`** | **exact** | `10.19`* (`[26.68, 75.05]`, wall `-2.55%`) | `24.101 / 24.247 GiB` |

> *In `32K c=2` Single-Row Fast, request 0 naturally early-stopped at 44 completion tokens (`finish_reason: stop` vs 123 in baseline), reducing aggregate tokens/wall despite higher per-request decode speeds (`[26.68, 75.05]` vs `[15.61, 63.78] tok/s`) and `-2.55%` shorter wall time.*

### 7. Single-Resident Request-Level Dynamic Loop Depth (`T=1/2/3` + Option B Prefix Cache)
Verified on Apple M5 Max (`mlx 0.33.0+gdn5074`, `Qwen4-35B-A3B-Uncensored-oQ4e-loop72` + `DFlash2`, `256` tokens at `c=1` and `192` tokens/row at `c=4`):
- **Single-Resident Peak Memory:** `loop72` + `DFlash2` `22.823 GiB` (`3.65s` load) vs standalone `40L` `22.043 GiB` (`2.23s` load) — only `+0.78 GiB` overhead.
- **`c=1` No-DFlash2:** `T=1` `117.03 tok/s` vs `T=3` `65.76 tok/s` (`+78.0%`).
- **`c=1` DFlash2:** `T=1` `247.48 tok/s` (`98.1%` of standalone `40L` `252.36 tok/s`, `+79.3%` vs `T=3` `137.99 tok/s`), `T=2` `181.77 tok/s`; non-thinking auto `T=1` `183.51 tok/s`, explicit `T=1` (`cached=36`) `190.52 tok/s` vs standalone `40L` `184.71 tok/s`.
- **`c=4` DFlash2:** `T=1` `328.50 agg tok/s` (standalone `40L` `369.08`), mixed `[1,1,3,3]` `235.37 agg tok/s`, `T=3` `209.25 agg tok/s`.
- **Bit-Exact Parity:** A1 (`loop72 T=1` vs standalone `40L`) 100% SHA-256 exact across `c=1` thinking/direct/auto-non-thinking and `c=4` (`4/4` rows); A4 concurrent rebound (`[1,3] -> T=1 solo -> join T=3`) 100% SHA-256 exact (`token_match_rate = 1.0`).
- **Option B Depth-Namespaced Prefix Cache (`506` tokens, Hot + SSD):** `t1_cold=0`, `t3_after_t1=0` (cross-depth miss isolation), `t1_warm=505` (`0.0162s` TTFT, `13.0x` speedup), `t3_warm=505` (`0.0260s`), `t1_ssd=505` (`0.0255s`), `t3_ssd=505` (`0.0459s`), all warm & SSD runs `sha_match=true`.
- **Routing & Hygiene:** API/Scheduler routing (`think=3`, `direct=1`, `classifier=1`, `hot_clear=2`) passed with zero MTP/rollback/batch warnings (`0, 0, 0`).

### 8. Optional Thinking-Control Processors & 72L Reasoning Eval
Evaluated on fixed 72L (`56cb069` & `fc7503b` + `DFlash2` `b=4`) across the deterministic 76-problem manifest (`40` MMLU-Pro STEM, `24` LCB Medium, `12` LCB Hard; full report in `20261207-qwen4-route-bc-think-control/REPORT_ABC.md`):
- **Tuned Single-Shot Optimum (`fc7503b` — `soft_only`: `thinking_budget=24000`, `thinking_soft_close=True`, `thinking_soft_grace_tokens=384`, `thinking_loop_ngram_size=0`):** LCB Hard **`10/12 (83.33%)`** (`caps=0`, `unclosed=0`, `soft=8`, `mean_think=18482.8`, `wall=1343.73s`, **`170.64 agg tok/s`**, `29.588 GiB`), simultaneously preserving `3313` and rescuing `arc194_d`, `arc191_d`, and `arc192_b`.
- **Gentle Presence Penalty (`fc7503b` — `presence_015`: `thinking_budget=24000`, `thinking_presence_penalty=0.15`):** LCB Hard **`9/12 (75.00%)`** (`caps=0`, `unclosed=0`, `mean_think=16427.2`, `wall=1719.33s`, `119.33 agg tok/s`, `29.076 GiB`), rescuing `arc191_d` and `arc192_b` without the `0.6` regression on `abc366_f`/`abc388_f`.
- **Hard-Cut Baseline (`thinking_budget=24000` on `56cb069`):** LCB Hard `8/12 (66.67%)` (`caps=0`, `unclosed=0`, `mean_think=16900.3`, `159.80 agg tok/s`, `29.268 GiB`) vs uncapped `72L high` `5/12 (41.67%)` (`caps=7`).
- **MMLU-Pro STEM (`low` effort & `c=4 maj@4`):** `reasoning_effort="low"` reached **`32/40 (80.00%)`** (`-28.8%` think tokens vs `high` `30/40`), while `c=4` parallel voting (`temp=0.6`, `budget=2500`) achieved **`maj@4 = 34/40 (85.00%)`**, **`pass@4 = 38/40 (95.00%)`** (`23.422 GiB`).
- **Opt-In Route B (`thinking_soft_close=True`, `loop_ngram_size=24`):** MMLU-Pro `31/40 (77.50%)` (`-36.2%` think tokens); LCB Hard `7/12 (58.33%)` (first-ever rescue of `arc191_d`, though `loop_ngram_size=24` prematurely cut `3313` at `10,604` tokens).
- **Opt-In Route C (`<think>`-only `thinking_presence_penalty=0.6`, `budget=24000`):** Full `DFlash2` compatibility (`0` `BatchGenerator` fallbacks), LCB Hard `6/12 (50.00%)` (first-ever rescue of `arc194_d` in `9,456` tokens, while `0.6` under greedy decoding degraded long derivations; union across 72L control arms reached `11/12 = 91.67%`).
- **Defaults Preserved:** All new knobs (`thinking_soft_close=False`, `thinking_loop_ngram_size=0`, `thinking_presence_penalty=0.0`) remain strictly opt-in / off by default in code (`loop_ngram_size=24` is **not** enabled by default; recommended opt-in deep-coding preset is `soft_only`).

### 9. Public Experiment & Benchmark Archive (Not Merged)
Archived as closed PRs on `stereosurfer/omlx` so negative/mixed M5 Max 35B evidence and Opus High root-cause analyses remain publicly logged without complicating `stereosurfer-qwen4-loop-mtp`:
- **[`stereosurfer/omlx#2`](https://github.com/stereosurfer/omlx/pull/2) (`exp/dflash-draft-vocab` @ `a40ff67`):** DFlash2 Basalt-style draft vocabulary subsetting (`40,282` static + `1,024` dynamic). Warm M5 Max 35B end-to-end `-0.78%` to `-18.93%` (`+0.063 GiB` peak memory) due to dual `quantized_matmul` + concat dispatch vs M5 Max GPU-overlapped full `lm_head`, per-cycle Python `union_dynamic_vocab` sorting and `_get_dynamic` single-entry cache invalidation/re-gather/upload (amplified at `c=4`), OOV acceptance loss outside `40,282+1,024`, and hot-path branching/env-var coupling (per Opus High §4.2-1: `adopt_predraft_batch` `.tolist()` is NOT a GPU barrier since verify already materialized host drafts).
- **[`stereosurfer/omlx#3`](https://github.com/stereosurfer/omlx/pull/3) (`exp/dflash-conf-lookup` @ `00deef5`):** DFlash2 per-step confidence truncation (`min_conf`) + prompt suffix lookup. Mixed at `c=1` (`prose_reason +7.1%..+22.7%`, warm mean `-1.8%..-4.5%`) and severe `c=4` regression (`-10.1%..-48.0%`, recalibrated vs warm `b8_base`) due to `_clip_to_shared_window` clamping batches to the shortest row, unfused Python per-position `select_greedy_with_conf` + full-vocab logsumexp replacing `select_fused` (plus duplicate greedy compute in mixed batches), single-row pre-verify `confs.tolist()` wait, and `suffix_lookup` (`-8.4%..-14.8%` at `c=1`, `-11.24%` vs warm `b8_base` at `T=3 c=4`) silently replacing Qwen4's native `context_copy` without a `draft_jobs is None` batch guard plus Python suffix scan / predraft discard overhead (per Opus High §3.1/§3.2/§4.2-2/3: `committed.tolist()` is host-side, not a GPU barrier). *(The `min_conf` bottlenecks were subsequently resolved via fused single-launch Metal scoring + GPU prefix reduction and merged in Item `#14` `9906721..6ebea5e`.)*

> **Disclosures:** Benchmarks above ran on a 4-bit uncensored checkpoint (`dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp`) rather than upstream FP8 weights. The 183-task accuracy table ran at default `loop_cd_omega=0.0`, while optional `LoopCD-Hidden` (`ω=0.15`) runtime control is implemented in `1eee2b7` and evaluated above.
