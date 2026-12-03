# Verify Bucle on Windows

Run `verify.ps1` in Windows PowerShell 5.1 or PowerShell 7 on a Windows PC
with at least one NVIDIA Pascal GPU and a working NVIDIA driver.

## Prepare the Windows PC

- Copy and extract the Windows x86_64 release zip (`bucle.exe`, `README.md`,
  and `LICENSE`) from the release workflow artifact.
- Copy the exact Inkling 2 Mini GGUF used to generate the Linux FP32 CPU
  oracle, and the full oracle dump directory. Each of `short`, `second`,
  `trace`, `decode`, `wrap`, and `chat` needs its `*.cpu.f32`, `*.cpu.i32` and
  `*.cpu.manifest.json` files. Allow several GB of free disk space for the CUDA
  comparison dumps.
- `verify.ps1` passes `--accept-cpu-oracle` to `compare_cuda.py`. The script
  accepts the copied dumps only when each manifest's model and expert hashes,
  non-path command arguments and dump lengths match. The binary hash and paths
  may differ. A mismatch fails the gate, and the Linux oracle is never
  regenerated or overwritten.
- Copy `tools/windows/verify.ps1` and `tools/compare/`, including its
  `prompts/` folder. Keep `windows` and `compare` under the same `tools` folder.
- Optional: copy the 8,451-token opencode prompt IDs and a separate long-prompt
  IDs file. Each file contains whitespace- or comma-separated integer IDs.
- Have Python 3.10 or later with NumPy available on the PC. The script defaults
  to `python` on PATH; use `-Python 'C:\path\to\python.exe'` to select another
  interpreter. `nvidia-smi.exe` must also be on PATH.

## Run

From the directory containing `tools`, run this one command in PowerShell.
Replace the example paths. Use a fresh output directory for each verification.

```powershell
.\tools\windows\verify.ps1 -Bucle 'C:\bucle\bucle.exe' -Model 'C:\models\Inkling-2-Mini-UD-Q4_K_XL.gguf' -Oracle 'C:\bucle\ud-oracle' -Out 'C:\bucle\windows-results' -BenchTokens 'C:\bucle\opencode-8451.txt' -LongTokens 'C:\bucle\long.txt'
```

Omit `-BenchTokens` or `-LongTokens` to skip the corresponding optional check.

## Results

- `environment.txt` records Windows, CPU and RAM, the NVIDIA driver and GPU
  inventory (including driver model and display activity), and the Bucle version.
- `gates-off.log`, `gates-on.log`, and `gates-on1.log` record the CUDA comparison
  against the saved Linux oracle: cache off, 3,072 MiB expert cache with all GPUs,
  and 3,072 MiB expert cache on GPU 0. The all-GPU cache gate is skipped on a
  one-GPU system. Cache-on decode repeatability is checked by the comparison
  script itself. CUDA dumps and per-case stderr are in the corresponding
  `gates-*` subdirectories.
- `bench.txt` records prefill and decode timings for two 128-step runs on GPU 0,
  followed by two runs with all GPUs visible.
- `watchdog.txt` records the prefill timing (if produced) and exit code of the
  one-step long-prompt run on GPU 0. A TDR, `CUDA_ERROR_LAUNCH_TIMEOUT`, or
  display flickering during this run indicates that a kernel exceeded the
  Windows GPU watchdog timeout. Note any display flicker observed on the PC.

The script prints a summary table and exits with code 1 if a check or command
fails, or 0 if all selected checks pass.
