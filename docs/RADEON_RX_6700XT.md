# RX 6700 XT (RDNA2, `gfx1031`) — validation notes

**Qwen4-35B-A3B on a 12 GB *discrete* RDNA2 card, on Windows.** This note records the validation
of this fork's RDNA2 path on an **AMD RX 6700 XT** (`gfx1031`, 12 GB) — the first discrete RDNA2
card run through it. The earlier ports were an APU (680M) and a laptop GPU (5500M); a 12 GB
discrete card is untested territory, and it behaves differently.

- **Machine:** RX 6700 XT 12 GB (`gfx1031`), Ryzen 7 5800X3D, 64 GB DDR4-3200, Windows 11,
  AMD's proprietary Vulkan driver. Vulkan device exposes fp16 + int8-dot + cooperative matrix.
- **Headline result:** **95–122 tok/s decode, ~2,000–2,100 tok/s prefill**, validated **512K
  context** — about **1.4–1.7× the decode and ~2× the prefill** of the HIP/ROCm (Strata) baseline
  on the same machine, with no ROCm/HIP stack at all.

---

## The headline finding: WMMA is broken on `gfx1031`

The Windows driver exposes cooperative-matrix (WMMA) on RDNA2, so the engine takes the
coop-matrix path by default. On `gfx1031` that path is **broken**:

- garbled output ("token soup" — Chinese fragments, repeated digit runs, `_cal` loops),
- `qsa rawK slab failed: VkResult -2` (out-of-device-memory) during prefill *and* decode,
- ~50× slower prefill (3–5 vs 1,221–2,088 tok/s).

**`ENGINE_NO_WMMA=1` is required.** It drops to the int8-dot wave32 path, which also unlocks:

- Q8/KV4V KV compression (KV 3.2 → ~0.8 GiB at 131K positions),
- layer-major prefill,
- expert guests (the discrete-no-coop-matrix path only).

This matches the 680M report's RDNA2 path — the APU runs fine on WMMA, the **discrete** card needs
the switch. If you have an RX 6700 XT (or other `gfx10xx` discrete RDNA2) and see soup / slab OOMs
/ crawl-slow prefill, this is why.

## The exact config

Engine environment (the validated set — also in [`run-qwen4-6700xt.bat`](../run-qwen4-6700xt.bat)):

```bat
set ENGINE_GPU_DEVICE=Radeon
set ENGINE_CPU_EXPERTS=4          rem 4 least-used experts/layer on CPU (bit-exact)
set ENGINE_CPU_MAX=3
set ENGINE_DENSE6=1
set ENGINE_KV8=1
set ENGINE_KV4V=1
set ENGINE_QSA_BATCH_SOFTMAX=2
set ENGINE_NO_WMMA=1              rem REQUIRED on gfx1031 — see above
set ENGINE_VRAM_RESERVE_MIB=1024  rem expert cache fills VRAM down to this; fallback 2048
set SHIFTER_ASIDE=1
set SHIFTER_PIN_MIN_TOKENS=4096
set SHIFTER_MAX_DISK_PINS=8
set SHIFTER_IMAGE_MAX_TOKENS=2040
```

Server line:

```bat
serve.py --capacity 524288 --chunk 2048 --spec-k 4 --mtp-vocab 65536 ^
         --mmproj none --host 127.0.0.1 --port 8083 --name qwen4-35b-a3b
```

Two more requirements that are easy to miss:

- **`tokenizers<1`** in the Python venv. `tokenizers` 1.0 removed `Tokenizer.encode`, and this
  fork has no `pyproject.toml` pin — an unpinned `pip install tokenizers` pulls 1.0.x and every
  chat request 500s with `'tokenizers.Tokenizer' object has no attribute 'encode'`.
  Fix: `pip install "tokenizers<1"` (validated on 0.23.3).
- **Nothing else may hold the GPU.** With another engine (e.g. Strata/HIP) loaded, prefill
  collapsed to 0.12 tok/s — the two engines fight for VRAM and thrash. Unload other GPU tenants
  for full speed.

### The VRAM reserve trajectory

`ENGINE_VRAM_RESERVE_MIB` is the floor the expert cache fills VRAM down to (default 128 MiB — far
too small; the prefill expert arenas eat even that and the QSA slab OOMs). On this card:

| Reserve | Result |
|---|---|
| 128 (default) | rawK-slab OOM at any capacity |
| 4096 | works, but leaves ~2 GiB of experts on the table |
| 2048 | validated: no OOM on a 24K agentic session, ~110–115 tok/s, 3,051/10,496 experts in VRAM (3.35 GiB) |
| **1024** | **validated (runs #8–#9):** +~1 GiB of experts, no OOM even at 512K capacity |

Back off to 2048 if a rawK-slab OOM ever recurs.

## Benchmarks

Measured with Strata unloaded, real workloads (11K–66K prompts), EXL3 `3.17bpw_h4_ng8`:

| | Strata hybrid baseline (HIP/ROCm) | Shifter on 6700 XT (Vulkan) |
|---|---|---|
| Decode | 70.8–71.4 tok/s | 89.5–111.3 (runs #6–7) → 93–119 @ 265K ctx → **95–122** long sessions |
| Prefill | 987–1,030 tok/s | 1,221–2,088 (peak 2,181) → 2,133–2,191 @ 54.5K → **~2,020–2,106** |
| Context | 512K | **524,288 validated** — a 264,371-token conversation set aside in 0.05 s / restored in 0.02 s |

For reference, the same engine on smaller cards: 5500M (8 GB RDNA1 laptop) 45–59 decode /
498–667 prefill; 780M APU (Windows) 23–37 decode / 515–620 prefill. The 6700 XT has roughly 4×
the VRAM bandwidth of the 780M, and it shows.

The 512K result is the surprising one: the expert cache **grew** at high context (3,842/10,496 in
VRAM, 4.22 GiB) instead of shrinking — the sparse-paged KV cache doesn't reserve physically
against it, and the engine dynamically evicted experts (113→1,017 to host RAM) as the 264K context
committed KV pages. Decode stayed flat at 265K context (93–119 tok/s).

## The nine runs (how it was debugged)

1. **Run #1** — server up, but every chat request 500s: `tokenizers` 1.0 removed `Tokenizer.encode`. Pinned `tokenizers<1`.
2. **Run #2** — `qsa rawK slab VkResult -2` OOM at capacity 393216 (WMMA path forces FP16 KV). Dropped capacity to 131072.
3. **Run #3** — same OOM; capacity wasn't the lever. Root cause: expert cache fills VRAM to the 128 MiB default reserve. Set reserve 4096.
4. **Run #4** — generates, but token soup + 0.12 tok/s prefill. Diagnosis: another engine (Strata) was loaded — shared-GPU thrash.
5. **Run #5** — canonical engram, GPU clear: prefill improved to 3–5 tok/s, but soup persisted (engram ruled out) and the slab OOM returned mid-generation.
6. **Run #6** — **`ENGINE_NO_WMMA=1` fixed everything.** No soup, no OOM. 89.5–111.3 decode / 1,221–2,088 prefill.
7. **Run #7** — reserve 4096 → 2048. ~110–115 tok/s, no OOM.
8. **Runs #8–#9** — reserve 1024 + capacity 524288 (the "512K monster test"). No OOM anywhere; decode flat at 265K context; 264K-token conversation set-aside/restore in 0.05/0.02 s.

## Which models work (EXL3 constraints)

- Expert kernels decode **only integer 3/4/5-bit widths**, one width per projection
  (`exl3_loader.cpp`, by design — "3.5 bpw is 56 trellis bits a tile of 16"). Models with
  3.5/6/8-bit experts are rejected at load.
- The loader requires the **standard EXL3 layout** (trellis `embed_tokens` + `lm_head`);
  TensorFold-layout checkpoints (raw BF16 backbone, built for Apple Metal) fail at
  `embed_tokens.trellis`.
- Working model: EXL3 `3.17bpw_h4_ng8` (bits 3.17, head_bits 4, codebook mul1).
- Engram: the unsloth UD-Q3_K_XL shard-2 ngram/PLE table — shared (byte-identical) across the
  abliterated and non-abliterated revisions of the same base.

## Build

Same toolchain as the rest of the repo, with one caveat: **use a recent clang.** VS 2026's STL
needs clang ≥ 22 (STL1000 minimum-compiler constraint); ROCm 7.2's bundled clang 21 is too old.
Validated with the official LLVM MSVC-ABI tarball (clang 23.1.7) + VS BuildTools 18 + Vulkan SDK
1.4.363.0. 136/136 shaders compiled. See the main README's [Build and run](../README.md#build-and-run).

## A note on the serve.py output cap

This fork's `serve.py` originally capped any request without a client `max_tokens` at **4096
output tokens**. That silently truncated long generations (and agent-framework context-compression
summaries, which deliberately omit `max_tokens`). The fix — now in this repo — leaves such requests
uncapped (generation runs to EOS or `capacity − prompt − 1`); an explicit client `max_tokens` is
still honored.

## The aside cap for long alternating chats

`serve.py`'s set-aside mechanism saves a conversation's KV when a different one arrives, so
switching back is a restore instead of a re-prefill. But it only saved up to
`ASIDE_MAX_POSITIONS = 65536` positions — so any conversation longer than ~66K tokens was
**not** saved, and alternating long chats re-prefilled the full context on every switch
(~1–2 min at 100K+).

**The fix (this repo):** raise the cap to **250,000** positions, env-tunable via
`SHIFTER_ASIDE_MAX_POSITIONS` (default 250000). One-constant change; no other behavior touched.

Measured with two alternating **159K-token** conversations (`bench/test_aside_switch.py`):

| Turn | Wall | Cache reuse | Prefill |
|---|---|---|---|
| A1 (first) | 77.3 s | 0% | 76.5 s |
| B1 (switch from A) | 77.1 s | 0% | 76.2 s |
| **A2 (switch back to A)** | **1.1 s** | **100% (159157/159195)** | **0.25 s** |
| B2 (switch back to B) | 77.3 s | 0% | 76.5 s |

Engine log: `set aside a conversation of 159193 tokens (159193 positions saved, 0.29 s)` →
`restored ... (0.07 s)`. The old 65536 cap would have blocked the save (159193 > 65536).

- **No context bleed:** strict-prefix cache; leak checks all clean.
- **No decode regression:** 78–92 tok/s across turns.
- **VRAM:** the ~1.85 GiB aside buffer (159K pos × 12.1 KB) was absorbed by expert-cache
  eviction — no OOM.
- **Caveat:** the aside holds **one** conversation. In strict alternation (A,B,A,B) only the
  set-aside one is restored; the other re-prefills (it's discarded when the first is restored).
  Grouped turns (A,A,B,B) benefit both. Preserving two simultaneously would need a dual-context
  design, not this cap.