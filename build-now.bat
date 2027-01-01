@echo off
rem Local build wrapper — points build-win.bat at THIS machine's toolchain:
rem   VS BuildTools 18 (no Community edition here), ROCm 7.2's clang++ (MSVC ABI),
rem   Vulkan SDK 1.4.363.0. Usage: build-now.bat [module names...]  (default: all)
setlocal
if "%~1"=="" (set "TARGET=all") else (set "TARGET=%*")
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "CLANGXX=C:\Users\Azrael\tools\clang+llvm-23.1.7-x86_64-pc-windows-msvc\bin\clang++.exe"
set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
set "PATH=C:\VulkanSDK\1.4.363.0\Bin;%PATH%"
call "%~dp0build-win.bat" %TARGET%
endlocal
