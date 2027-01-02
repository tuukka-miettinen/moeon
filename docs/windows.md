# Windows 11

The experimental x64 port runs directly from PowerShell. The Windows executable has served Qwen4 on CPU under Wine. **Radeon inference on a physical Windows machine is still unverified.** The performance figures in the [README](../README.md#speed-on-am4) are from Linux.

If you already have a prebuilt executable from a [release](https://github.com/tuukka-miettinen/moeon/releases/latest), skip the Cargo steps and substitute `.\moeon.exe` or `.\moeon-cpu.exe` for the build path. Replace the example model paths with your own.

To build from source, install Rust 1.90+ for `x86_64-pc-windows-msvc` and Visual Studio Build Tools with **Desktop development with C++** and the Windows SDK. Run the commands below from the repository root.

## CPU only

This build skips HIP and the GPU compiler. Download both [Qwen4 UD-Q4_K_XL shards](qwen4.md#build-and-weights) into one directory (33.75 GiB total). Keep the projector outside it. Use `Get-FileHash 'D:\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL\*.gguf' -Algorithm SHA256` to compare the files with the [Qwen4 hashes](qwen4.sha256).

```powershell
$env:MOEON_CPU_ONLY = '1'
cargo build --release --locked --target-dir target\cpu
Remove-Item Env:MOEON_CPU_ONLY
.\target\cpu\release\moeon.exe serve qwen4 --reference --model-dir 'D:\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL' --context 8192
```

`--reference` selects the text-only CPU backend for Qwen4. [Qwen3.8 Flash Next and Agnes 3.1 Pro](flash.md) use the CPU by default. These CPU modes also work in the Radeon build without loading HIP. NemoChonk requires a GPU.

## Radeon RX 7900 XTX

Use an x64 CPU with AVX2, FMA and F16C, a 24 GiB RX 7900 XTX as HIP device 0, the AMD graphics driver and the [Windows HIP SDK 7.x](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/install/install.html). Set `HIP_PATH` to the SDK root if the installer left it unset.

```powershell
if (-not $env:HIP_PATH) { $env:HIP_PATH = 'C:\Program Files\AMD\ROCm\7.2' }
Remove-Item Env:MOEON_CPU_ONLY -ErrorAction SilentlyContinue
cargo build --release --locked
.\target\release\moeon.exe devices --check
```

The build finds Clang and LLD under `HIP_PATH` or on `PATH` and embeds the `gfx1100` kernels in the executable. Set `MOEON_CLANG` and `MOEON_LLD` to the full executable paths if needed. At runtime Moeon looks for `amdhip64_7.dll` beside the executable, in the Windows system directory or in `$env:HIP_PATH\bin`. Set `MOEON_HIP` to the full DLL path to override discovery.

Wait for both checks to pass. They run a GPU kernel and test GPU access to small buffers in pinned system RAM. A full model needs much larger allocations. For NemoChonk, put both [MXFP4_MOE shards](setup.md#get-the-model) in one directory, verify the [NemoChonk hashes](nemochonk.sha256) and start with at least **50 GiB of available system RAM**.

```powershell
$env:MOEON_MODEL = 'D:\models\nemochonk-mxfp4'
.\target\release\moeon.exe inspect nemochonk
.\target\release\moeon.exe serve nemochonk --slots 1 --context 8192 --hot 128
```

For Qwen4 on the Radeon, run `.\target\release\moeon.exe serve qwen4 --model-dir 'D:\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL' --context 8192`. Allow roughly 23 GiB of pinned RAM plus overhead. Close other GPU workloads. Moeon subtracts 2 GiB from the [HIP free VRAM estimate](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.2/doxygen/html/group___memory.html) for the Windows desktop and driver. Lowering NemoChonk’s `--hot` reduces VRAM use. It still needs the expert weights in system RAM.

## Check the server

Keep the unauthenticated API on loopback. In a second PowerShell window, check for `status = ok`, `thermal_monitoring = False` and a reply of `4`. Stop the server with Ctrl+C.

```powershell
$api = 'http://127.0.0.1:8080'
$health = Invoke-RestMethod "$api/health"
$health
$body = @{
    model = $health.model
    messages = @(@{ role = 'user'; content = 'What is 2+2? Reply with only the number.' })
    reasoning_effort = 'none'
    temperature = 0
    max_tokens = 16
} | ConvertTo-Json -Depth 5
$reply = Invoke-RestMethod -Uri "$api/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

## Windows differences

- `--model-dir` takes precedence over `MOEON_MODEL` (`MOEON_ORIGINAL_MODEL` for the original NemoChonk). Otherwise Moeon looks for the model’s standard folder under `$env:USERPROFILE\opt\models`, then `$env:USERPROFILE\models`.
- **Moeon cannot read temperatures or fan speed on Windows.** GPU work stays bounded during large prefills. There are no sensor-based pauses or thermal stops. Use the driver and hardware controls for cooling. Leave `MOEON_QUIET`, `MOEON_ADAPTIVE_PACING`, `MOEON_CPU_PACING`, `MOEON_CPU_TARGET_C`, `MOEON_JUNCTION_C` and `MOEON_VRAM_C` unset.
- Windows reports `thermal_monitoring = False` in `/health` and `/stats`. PCIe link speed and process CPU time are also unavailable.
- The Linux AM4 launcher, Vibe prompt and live KV spill (`--kv-spill`, `--kv-window`) are unavailable. NemoChonk still caches prefixes and keeps live KV pages in VRAM.
