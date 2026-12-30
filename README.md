# shifter-windows-radeon-6700XT

**Qwen4-35B-A3B on a 12 GB discrete RDNA2 card, on Windows — pure Vulkan, no ROCm/HIP.**
This repository runs Shifter's pure-Vulkan inference engine on the **AMD RX 6700 XT**
(RDNA2, `gfx1031`, 12 GB) with an OpenAI-compatible server, a chat page, and a validated
**512K-token context**.

It is a fork of [`Keoian/shifter-windows-radeon-5500m`](https://github.com/Keoian/shifter-windows-radeon-5500m)
(the Windows port), itself a fork of [`milkboyinchina/shifter-680m`](https://github.com/milkboyinchina/shifter-680m)
(RDNA2, Linux), itself a fork of [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)
(RDNA3, Linux). The upstream READMEs are kept as [`README.upstream-680m.md`](README.upstream-680m.md)
and [`README.upstream-780m.md`](README.upstream-780m.md); the 5500M port's full story, lab notebook
and benchmarks live in that fork and in [`docs/RADEON_PRO_5500M_HISTORY.md`](docs/RADEON_PRO_5500M_HISTORY.md).

- **The 6700 XT story** (machine, every measurement, the nine runs, the model-format constraints):
  [`docs/RADEON_RX_6700XT.md`](docs/RADEON_RX_6700XT.md)
- **Launcher:** [`run-qwen4-6700xt.bat`](run-qwen4-6700xt.bat)

> [!IMPORTANT]
> Tested on **one** machine: an AMD RX 6700 XT (`gfx1031`, 12 GB) on Windows 11, Ryzen 7 5800X3D,
> **64 GB DDR4-3200**, AMD's proprietary Vulkan driver. Most of the speedups switch on only under
> **AMD's own driver**; other RDNA2 cards (RX 6600/6700/6800, 6600 XT/6700 XT/6800 XT) should work
> but are untested. The cooperative-matrix (WMMA) path is **broken on `gfx1031`** — see below.

> [!NOTE]
> **Powered by Qwen4-35B-A3B — and built by it, too.** The Hermes agent that ported, tuned, and
> validated this RX 6700 XT setup runs on **Qwen4-35B-A3B**: first on the Strata/HIP stack, and
> once Shifter was working, on Shifter itself, on this same GPU. The model this engine serves is
> the same model that helped make it serve better on RDNA2. =)

## The headline finding: WMMA is broken on gfx1031

The Windows driver exposes cooperative-matrix (WMMA) on RDNA2, so the engine takes the
coop-matrix path by default. On `gfx1031` that path is **broken**: garbled output ("token soup"),
`qsa rawK slab failed: VkResult -2` (out-of-device-memory) during prefill *and* decode, and
~50× slower prefill.

**`ENGINE_NO_WMMA=1` is required.** It drops to the int8-dot wave32 path, which also unlocks
Q8/KV4V KV compression, layer-major prefill, and expert guests. This matches the 680M report's
RDNA2 path — the APU runs fine on WMMA; the **discrete** card needs the switch. If you have an
RX 6700 XT (or other `gfx10xx` discrete RDNA2) and see soup / slab OOMs / crawl-slow prefill,
this is why.

## Speed by context length

Measured with Strata unloaded, real workloads, EXL3 `3.17bpw_h4_ng8`, `ENGINE_NO_WMMA=1`.
"Reading" = prefill (prompt processing), "Writing" = decode (generation):

| Context | Workload | Reading (prefill) | Writing (decode) |
|---|---|---:|---:|
| 11K–66K | real prompts (run #6) | 1,221–2,088 tok/s (peak 2,181) | 89.5–111.3 tok/s |
| 24K | agentic session (run #7) | — | ~110–115 tok/s |
| 54.5K | fresh prompt (run #9) | 2,133–2,191 tok/s | — |
| 265K | long conversation (run #9) | — | 93–119 tok/s |
| ~254K | 30-turn session (Dec 29) | ~2,020–2,106 tok/s | 95–122 tok/s |

- **Decode stays flat with context:** 89.5–111.3 tok/s on short prompts, 93–119 at 265K,
  95–122 across a 30-turn session that grew to ~254K. The hybrid expert cache's dynamic
  eviction handles the long context — the expert cache *grew* to 4.22 GiB (3,842/10,496 experts
  in VRAM) as the 264K context committed KV pages.
- **A 264,371-token conversation was set aside in 0.05 s and restored in 0.02 s**, continuing at
  118.8 tok/s.
- **MTP speculative decoding** accepted 2.4–4.6 tokens a round depending on context.

### Against the HIP/ROCm baseline (same machine)

| | Strata hybrid (HIP/ROCm) | Shifter on 6700 XT (Vulkan) |
|---|---|---|
| Decode | 70.8–71.4 tok/s | 95–122 tok/s |
| Prefill | 987–1,030 tok/s | ~2,020–2,106 tok/s |
| Context | 512K | 512K validated |

About **1.4–1.7× the decode and ~2× the prefill**, with no ROCm/HIP stack at all.

### The context ceiling

The model is native to 1,048,576 tokens; **512K (524,288) is validated on this 12 GB card**
(`--capacity 524288`). The KV cache reserves 6,204 MiB (12.1 KiB a token, 4-bit values under
NO_WMMA) but is sparse-paged, so physical commits scale with the context actually used — no OOM
even with a 264K conversation. The 5500M port's 8 GB card topped out at 393,216; the 6700 XT's
12 GB + hybrid cache goes further.

## How it was tested

- **Real workloads, not synthetic benchmarks.** 11K–66K-token prompts and multi-turn agentic
  sessions (a 66K-context Hermes session, a 30-turn session that grew to ~254K).
- **The other engine unloaded.** Strata and Shifter share the GPU; with Strata loaded, prefill
  collapsed to 0.12 tok/s. Every number here was measured with Strata off (the server's budget
  line reads ~11.21 GiB Strata-off vs ~10.08 loaded — the way to confirm GPU state).
- **Cold vs warm separated.** A two-message protocol (cold then warm) separates first-request
  page-in from steady speed.
- **Client- and server-side logs.** Decode speeds for agentic sessions come from Hermes'
  `agent.log` latencies; the server's `shifter-test.log` (UTF-16, PowerShell `Tee-Object`) and
  the placement log (`ENGINE_PLACEMENT_LOG=1`) record expert-cache residency.
- **Nine runs, each change measured against the previous** (see
  [`docs/RADEON_RX_6700XT.md`](docs/RADEON_RX_6700XT.md)).

## What worked

- **`ENGINE_NO_WMMA=1`** — the breakthrough. Dropped the broken coop-matrix path for the int8-dot
  wave32 path: no soup, no OOM, prefill 3–5 → 1,221–2,088 tok/s. Also unlocked Q8/KV4V KV,
  layer-major prefill, and expert guests.
- **VRAM reserve tuning** (`ENGINE_VRAM_RESERVE_MIB` 4096 → 2048 → 1024): the expert cache fills
  VRAM down to the reserve; lowering it put more experts on the card (3,051 → 3,842 of 10,496).
- **512K context** (`--capacity 524288`): no OOM anywhere; the expert cache *grew* via dynamic
  eviction as long contexts committed KV; decode stayed flat at 265K.
- **`tokenizers<1` pin** — fixed the `'Tokenizer' object has no attribute 'encode'` 500 (tokenizers
  1.0 removed `encode`; the fork has no pyproject pin).
- **The canonical non-abliterated engram** (unsloth UD-Q3_K_XL shard-2) — the abliterated table
  was ruled out as the soup cause, but the canonical one is what the EXL3 model pairs with.
- **Pinned KV cache save/restore** — 224.9 MiB snapshots persist across server restarts; agentic
  sessions hit 76–99% cache reuse.
- **The serve.py output-cap fix** — removed the silent 4096-token cap that truncated long
  generations and agent compression summaries.

## What didn't

- **The WMMA/coop-matrix path on `gfx1031`** — token soup, `qsa rawK slab` OOM (VkResult -2),
  ~50× slower prefill. Required `ENGINE_NO_WMMA=1`.
- **The default 128 MiB VRAM reserve** — the prefill expert arenas eat even that; the QSA slab
  OOMs at any capacity.
- **Capacity 393,216 on the WMMA path** — FP16 KV (9.7 GiB) exceeded the budget.
- **Abliterated models** — the expert kernels read only integer 3/4/5-bit widths: turboderp
  3.65bpw (3.5-bit) rejected at load, mazinb 6bpw and d3vilbug 8bpw too wide, BobClawblaw v1's
  TensorFold layout fails at `embed_tokens.trellis`. (3.5-bit support would need new shader work.)
- **Running Strata at the same time** — prefill collapsed to 0.12 tok/s (GPU contention).

## Requirements

- Windows 10 or 11, an RDNA2 Radeon (tested: RX 6700 XT) with **AMD's own driver**, a CPU with
  AVX2, and about 27 GB of disk for the model + engram.
- **RAM:** our testing and numbers were made with **64 GB DDR4-3200** (the upstream 5500M port
  used 32 GB). The 12 GB VRAM + hybrid expert cache streams experts from system RAM, so more
  system RAM helps.
- To build: Visual Studio Build Tools (its C++ libraries, found through `vcvars64.bat`), the
  [Vulkan SDK](https://vulkan.lunarg.com/) with `VULKAN_SDK` set, a `clang++` that targets the
  MSVC ABI, Git Bash for the shader build, and Python 3 with `numpy "tokenizers<1" jinja2 pillow`.
  **Use clang ≥ 22** — VS 2026's STL needs it (ROCm 7.2's bundled clang 21 is too old); we used
  the official LLVM MSVC-ABI tarball (clang 23.1.7).

Files (the `SHIFTER_*` variables of the start script point at them):

| Variable | What | From |
|---|---|---|
| `SHIFTER_MODEL` | Qwen4-35B-A3B EXL3, revision `3.17bpw_h4_ng8` (15 GB) | [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) |
| `SHIFTER_ENGRAM` | the n-gram ("engram") rows | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the second part of the UD-Q3_K_XL GGUF (11.5 GB) |
| `SHIFTER_MMPROJ` | the picture encoder (optional; `none` turns pictures off) | `mmproj-F16.gguf` (0.9 GB) in Unsloth's repository |

## Build and run

```bat
rem shaders (Git Bash, with the Vulkan SDK's bin on PATH):
rem   sh src/shaders/build.sh build/spv
set CLANGXX=<path to clang++.exe>   (clang >= 22, MSVC ABI)
build-win.bat all

python -m venv .venv
.venv\Scripts\pip install numpy "tokenizers<1" jinja2 pillow

set SHIFTER_MODEL=<folder of the EXL3 model>
set SHIFTER_ENGRAM=<engram GGUF>
run-qwen4-6700xt.bat
```

The server listens on `http://127.0.0.1:8083/v1` (OpenAI-compatible, streaming, tool calls;
model name `qwen4-35b-a3b`), and also speaks Anthropic's Messages API (`/v1/messages`) for
Claude Code. A browser opening `http://127.0.0.1:8083/` gets a chat page.

The launcher (`run-qwen4-6700xt.bat`) sets the validated config for this card: `ENGINE_NO_WMMA=1`,
`ENGINE_VRAM_RESERVE_MIB=1024`, 512K context, prefill chunks of 2,048, four CPU threads for
experts (at most 3 a layer), the KV cache with 8-bit keys and 4-bit values.

## Claude Code on the local model

Claude Code can use this server directly. Run it with the server's key in `ANTHROPIC_AUTH_TOKEN`
and a settings file such as this one (`claude --settings <file>`); your own Claude Code settings
and login are left alone. **Note the port: this setup serves on 8083** (the upstream 5500M port
used 8081):

```json
{
  "model": "qwen4-35b-a3b",
  "permissions": {"defaultMode": "auto"},
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8083",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen4-35B-A3B",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen4-35B-A3B",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen4-35B-A3B",
    "CLAUDE_CODE_SUBAGENT_MODEL": "qwen4-35B-A3B",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "524288",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_ENABLE_PROMPT_CACHING": "0",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    "CLAUDE_CODE_DISABLE_1M_CONTEXT": "1",
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "DISABLE_AGENTIC_LOOP": "1"
  }
}
```

The server's key is whatever you set as `SHIFTER_API_KEY` when you started it; if you didn't set
one, any non-empty string works. The upstream fork's README carries the full Claude Code tuning
notes (auto mode, prompt-caching behavior, side-request handling) and its 5500M measurements.

## Limits

- **One GPU.** `ENGINE_GPU_DEVICE` picks the first matching device; there is no multi-GPU split.
- **Context.** 512K (524,288) validated on this 12 GB card. The KV cache is sparse-paged, so
  physical commits scale with the context actually used.
- **Never more than 2 GiB in one buffer** on this driver — the engine chunks prefill to stay
  under it.
- **AMD's own driver.** Most of the speedups switch on only under it.
- **Clocks.** Prefill and decode speeds were measured at default clock settings — no overclocking.
- **Concurrent conversations: not tested.** The cache holds one conversation; side requests are
  set aside and restored (a 264K conversation set aside in 0.05 s, restored in 0.02 s).

## Acknowledgments & License

This work stands on a chain of forks, and the license has to travel with it:

- [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) — the engine and its
  Windows build, Apache 2.0, Copyright 2026 Chris Austin.
- [`milkboyinchina/shifter-680m`](https://github.com/milkboyinchina/shifter-680m) — the RDNA2 port
  and its write-up, Apache 2.0.
- [`Keoian/shifter-windows-radeon-5500m`](https://github.com/Keoian/shifter-windows-radeon-5500m) —
  the Windows port and the 5500M tuning, Apache 2.0.

The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0). The EXL3
quantization is [turboderp's](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3); the engram rows
are [unsloth's](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

This repository is Apache 2.0, like everything above it. See [LICENSE](LICENSE).
