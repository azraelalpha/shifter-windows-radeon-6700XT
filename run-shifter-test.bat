@echo off
rem ── shifter RDNA2 fork — local test launcher (2026-12-28) ─────────────────
rem Starts the OpenAI-compatible server + browser chat page for the Qwen4-35B-A3B
rem EXL3 3.17bpw model on the RX 6700 XT.
rem   Chat page:  http://127.0.0.1:8083/chat   (or just open http://127.0.0.1:8083/)
rem   API:        http://127.0.0.1:8083/v1/chat/completions  (model name qwen4-35b-a3b)
rem   Log file:   C:\Users\Azrael\shifter\shifter-test.log  (written live; Hermes reads it after the test)
rem Stop: close this window. For the benchmark, unload/stop Strata first (free VRAM).
setlocal
cd /d "%~dp0"

set "SHIFTER_MODEL=D:\AI Models\models\qwen4-shifter\qwen4-exl3-3.17bpw"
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
rem Suspected cause of the token soup + 3-5 tok/s prefill on gfx1031: the
rem cooperative-matrix (WMMA) path. Without it the engine uses the int8-dot
rem path, which ALSO unlocks: Q8/KV4V KV compression (KV 3.2 -> ~0.8 GiB at
rem 131072) and layer-major prefill + expert guests (discrete-no-coop only).
rem If the soup clears: WMMA kernels compute wrong on RDNA2 discrete (report
rem upstream). If not: next isolate MTP with --spec-k 0.
set "ENGINE_NO_WMMA=1"
rem ── VRAM reserve: 1024 (Jorge's squeeze: +~1 GiB of experts in VRAM) ────────
rem The expert cache fills VRAM down to ENGINE_VRAM_RESERVE_MIB. At 2048
rem (validated 2026-12-28: no OOM on a 24K agentic session, decode ~110-115
rem tok/s) the placement log showed 3,051/10,496 experts in VRAM (3.35 GiB)
rem with 2,023 MiB free. 1024 spends ~1 GiB of that on experts (+30% cache
rem coverage). The QSA slab wants ~400 MiB at full commitment — if a rawK-slab
rem OOM recurs, back off to 2048 (the validated value).
set "ENGINE_VRAM_RESERVE_MIB=1024"
set "ENGINE_PLACEMENT_LOG=1"
set "SHIFTER_ASIDE=1"
set "SHIFTER_PIN_MIN_TOKENS=4096"
set "SHIFTER_MAX_DISK_PINS=8"
set "SHIFTER_IMAGE_MAX_TOKENS=2040"
rem ── loop recovery: detect repeated reasoning and resume with a low-effort ──
rem instruction fed after the generated reasoning (tail injection; no re-prefill).
rem Ported from NoTensorStrata's reasoning_loop_recovery — see serve.py constants.
rem Off unless set here; CPU tests: bench\test_loop_recovery.py + _run.py.
set "SHIFTER_REASONING_LOOP_RECOVERY=1"

netstat -ano | findstr /R /C:":8083 .*LISTENING" >nul && (
  echo port 8083 already has a listener: not starting a second server
  exit /b 1
)

rem -u = unbuffered output; Tee-Object keeps the window live AND writes the log file
rem ── capacity: 524288 (512K) — Jorge's context goal; trade documented ───────
rem 512K fits (verified loading 2026-12-28 even with Strata sharing the GPU):
rem KV reservation 6,204 MiB = 12.1 KiB/token (KV4V active under NO_WMMA, same
rem as the 5500M's 8/4 config). Sparse-paged: physical commits scale with the
rem context actually used. BUT the reservation squeezes the expert cache
rem (0/10,496 experts in VRAM with Strata loaded; expect ~1.5-2 GiB Strata-off
rem vs ~4.35 GiB at 128K) → decode will drop. 5500M precedent: 393216 @ 8/4
rem worked on 8 GB at 24-318 tok/s decode. Middle ground if decode hurts too
rem much: --capacity 262144 (256K, ~3.1 GiB KV). Revert to 131072 = validated.
powershell -NoProfile -Command "& '.venv\Scripts\python.exe' -u serve.py --model 'D:\AI Models\models\qwen4-shifter\qwen4-exl3-3.17bpw' --engram 'D:\AI Models\models\qwen4-shifter\engram\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf' --capacity 524288 --chunk 2048 --spec-k 4 --mtp-vocab 65536 --mmproj none --host 127.0.0.1 --port 8083 --name qwen4-35b-a3b 2>&1 | Tee-Object -FilePath 'C:\Users\Azrael\shifter\shifter-test.log'"
endlocal
