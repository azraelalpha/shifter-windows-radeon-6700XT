@echo off
rem ── shifter RDNA2 fork — ABLITERATED model launcher (2026-12-28) ──────────
rem Same engine config as run-shifter-test.bat (validated runs #6-#9), but the
rem model is BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-4bpw ("Abliterated-v1":
rem norm-preserving 2D biprojected abliteration; BF16 backbone + 4-bit experts).
rem
rem STATUS 2026-12-28: ON HOLD — this model's TensorFold layout needs a loader
rem patch (fails at embed_tokens.trellis). Survey narrowed the field to
rem catonooka Heretic-Abliterated 4.0bpw (standard layout, 4-bit experts) —
rem pending Jorge's go-ahead; see Home.md open loop + [[2026-12-28]] later 13.
rem The BobClawblaw download (41.95 GiB) stays on disk for that patch option.
rem   Chat page:  http://127.0.0.1:8083/chat   (or just open http://127.0.0.1:8083/)
rem   API:        http://127.0.0.1:8083/v1/chat/completions  (model name qwen4-35b-a3b)
rem   Log file:   C:\Users\Azrael\shifter\shifter-test.log  (same log; overwritten per run)
rem Stop: close this window. For the benchmark, unload/stop Strata first (free VRAM).
rem
rem WHY THIS MODEL: turboderp's abliterated EXL3 (3.65bpw, orcarouter lineage)
rem was downloaded first but the engine REJECTS it — its experts are 3.5 bits
rem and the expert kernels read only integer 3/4/5 (exl3_loader.cpp:779, by
rem design: "3.5 bpw is 56 trellis bits a tile of 16"). mazinb 6bpw and
rem d3vilbug 8bpw also fail (>5). BobClawblaw's trellis headers confirm 4-bit
rem experts ([128,32,64]) — the only ready-made abliterated EXL3 that fits.
rem The 17.9 GB turboderp download is kept on disk in case a 3.5-bit kernel
rem patch is ever worth writing.
rem
rem Engram: existing UD-Q3_K_XL engram kept — abliteration does not touch the
rem ngram/PLE embeddings (turboderp's abliterated and non-abliterated repos
rem ship a byte-identical ngram table, sha256 6250caaf...). BobClawblaw stores
rem the same table as ple-fp8-01..05.safetensors; if the loader prefers those
rem or rejects --engram here, adjust after seeing its error.
rem
rem If MTP fails to load on this model, fall back to --spec-k 0 (drop it from
rem the serve line below) — everything else stays the same.
setlocal
cd /d "%~dp0"

set "SHIFTER_MODEL=D:\AI Models\models\qwen4-shifter\qwen4-abliterated-exl3-4bpw"
set "SHIFTER_ENGRAM=D:\AI Models\models\qwen4-shifter\engram\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"

rem Engine knobs — same tuned defaults the repo's own run bat uses on small-VRAM cards
set "ENGINE_GPU_DEVICE=Radeon"
set "ENGINE_CPU_EXPERTS=4"
set "ENGINE_CPU_MAX=3"
set "ENGINE_DENSE6=1"
set "ENGINE_KV8=1"
set "ENGINE_KV4V=1"
set "ENGINE_QSA_BATCH_SOFTMAX=2"
rem ── NO_WMMA: the fork's proven RDNA2 path (680M report, issue #2) ─────────
rem Without it the WMMA/coop-matrix path on gfx1031 produces token soup,
rem rawK-slab OOMs, and ~50x slower prefill. NO_WMMA also unlocks Q8/KV4V KV,
rem layer-major prefill + expert guests (discrete-no-coop only).
set "ENGINE_NO_WMMA=1"
rem ── VRAM reserve: 1024 (validated runs #8-#9; fallback 2048) ──────────────
set "ENGINE_VRAM_RESERVE_MIB=1024"
set "ENGINE_PLACEMENT_LOG=1"
set "SHIFTER_ASIDE=1"
set "SHIFTER_PIN_MIN_TOKENS=4096"
set "SHIFTER_MAX_DISK_PINS=8"
set "SHIFTER_IMAGE_MAX_TOKENS=2040"

netstat -ano | findstr /R /C:":8083 .*LISTENING" >nul && (
  echo port 8083 already has a listener: not starting a second server
  exit /b 1
)

rem -u = unbuffered output; Tee-Object keeps the window live AND writes the log file
rem ── capacity: 524288 (512K, validated run #9) ─────────────────────────────
rem Repo is 41.95 GiB on disk (verified 2026-12-28): BF16 backbone 8.3 GiB +
rem 4-bit experts (~30 GiB) + FP8 PLE. The backbone competes with the expert
rem cache for VRAM — the engine's placement decides; decode may land slower or
rem faster than the 3.17bpw model. That's exactly what this test measures.
powershell -NoProfile -Command "& '.venv\Scripts\python.exe' -u serve.py --model 'D:\AI Models\models\qwen4-shifter\qwen4-abliterated-exl3-4bpw' --engram 'D:\AI Models\models\qwen4-shifter\engram\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf' --capacity 524288 --chunk 2048 --spec-k 4 --mtp-vocab 65536 --mmproj none --host 127.0.0.1 --port 8083 --name qwen4-35b-a3b 2>&1 | Tee-Object -FilePath 'C:\Users\Azrael\shifter\shifter-test.log'"
endlocal