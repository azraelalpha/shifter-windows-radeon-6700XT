@echo off
rem Qwen4-35B-A3B on the RX 6700 XT (RDNA2, gfx1031, 12 GB), OpenAI-compatible, port 8083.
rem The RDNA2 *discrete* path. ENGINE_NO_WMMA=1 is REQUIRED on gfx1031: the cooperative-matrix
rem (WMMA) kernels the Windows driver exposes are broken on this card (garbled output, KV-slab
rem OOMs, ~50x slower prefill). Full story + every measurement: docs\RADEON_RX_6700XT.md
rem
rem Set SHIFTER_MODEL / SHIFTER_ENGRAM to your own files (or export them before running):
rem   SHIFTER_MODEL  = folder of the EXL3 model (e.g. turboderp/Qwen4-35B-A3B-exl3, 3.17bpw_h4_ng8)
rem   SHIFTER_ENGRAM = the unsloth UD-Q3_K_XL shard-2 GGUF (ngram/PLE table)
rem The venv needs tokenizers<1 (tokenizers 1.0 removed Tokenizer.encode):
rem   .venv\Scripts\pip install "tokenizers<1"
setlocal
cd /d "%~dp0"
if "%SHIFTER_MODEL%"=="" set "SHIFTER_MODEL=C:\models\qwen4-exl3-3.17bpw"
if "%SHIFTER_ENGRAM%"=="" set "SHIFTER_ENGRAM=C:\models\Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"
rem 512K validated on this card (run #9); costs nothing until used. 262144 / 131072 are safe fallbacks.
if "%SHIFTER_CAPACITY%"=="" set "SHIFTER_CAPACITY=524288"
if "%SHIFTER_CHUNK%"=="" set "SHIFTER_CHUNK=2048"
if "%SHIFTER_PORT%"=="" set "SHIFTER_PORT=8083"
set "ENGINE_GPU_DEVICE=Radeon"
if "%ENGINE_CPU_EXPERTS%"=="" set "ENGINE_CPU_EXPERTS=4"
if "%ENGINE_CPU_MAX%"=="" set "ENGINE_CPU_MAX=3"
if "%ENGINE_DENSE6%"=="" set "ENGINE_DENSE6=1"
if "%ENGINE_KV8%"=="" set "ENGINE_KV8=1"
if "%ENGINE_KV4V%"=="" set "ENGINE_KV4V=1"
if "%ENGINE_QSA_BATCH_SOFTMAX%"=="" set "ENGINE_QSA_BATCH_SOFTMAX=2"
rem REQUIRED on gfx1031 — drop the broken coop-matrix path for the int8-dot wave32 path.
set "ENGINE_NO_WMMA=1"
rem VRAM reserve the expert cache fills down to. 1024 validated (runs #8-#9); back off to 2048
rem if a rawK-slab OOM ever recurs.
if "%ENGINE_VRAM_RESERVE_MIB%"=="" set "ENGINE_VRAM_RESERVE_MIB=1024"
if "%SHIFTER_ASIDE%"=="" set "SHIFTER_ASIDE=1"
if "%SHIFTER_PIN_MIN_TOKENS%"=="" set "SHIFTER_PIN_MIN_TOKENS=4096"
if "%SHIFTER_MAX_DISK_PINS%"=="" set "SHIFTER_MAX_DISK_PINS=8"
if "%SHIFTER_IMAGE_MAX_TOKENS%"=="" set "SHIFTER_IMAGE_MAX_TOKENS=2040"
if "%SHIFTER_MMPROJ%"=="" set "SHIFTER_MMPROJ=none"
netstat -ano | findstr /R /C:\":%SHIFTER_PORT% .*LISTENING\" >nul && (
  echo port %SHIFTER_PORT% already has a listener: not starting a second server
  exit /b 1
)
.venv\Scripts\python.exe serve.py --model "%SHIFTER_MODEL%" --engram "%SHIFTER_ENGRAM%" ^
  --capacity %SHIFTER_CAPACITY% --chunk %SHIFTER_CHUNK% --spec-k 4 --mtp-vocab 65536 ^
  --mmproj "%SHIFTER_MMPROJ%" --image-max-tokens %SHIFTER_IMAGE_MAX_TOKENS% ^
  --host 127.0.0.1 --port %SHIFTER_PORT% --name qwen4-35b-a3b %*