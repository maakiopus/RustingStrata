# RustingStrata

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)

RustingStrata is a pure-Rust inference engine for GGUF models, built for MoE models that do not fit in VRAM. Experts
that do not fit in VRAM run on the CPU at the same time as the GPU work. It runs on CUDA and Vulkan with no C++ build
step and no ggml, and it has a chat page and an OpenAI-compatible server.

## RDNA2 fork (gfx1031)

This fork targets AMD RDNA2 and is tested on gfx1031 (Radeon RX 6700 XT 12 GB) with Linux, RADV and Mesa 26.3.3. Kernel details are in [docs/AMD.md](docs/AMD.md#rdna2-gfx1030-to-gfx1032).

> **Note:** gfx1030 and gfx1032 are untested on hardware.

Kernel changes over upstream:

- Vulkan prefill GEMM (`gemmi_r2`, `gemm_f_r2`): RDNA2 4x4 register tiles, 9-uvec2 padded LDS rows, paired 64-bit LDS loads, scale/min loads deferred past the dot loop, and one block scale/min load per 16 values for Q8_0, Q4_K and Q5_K.
- Vulkan QSA gather prefill (`attn_prefill_gather`, `STRATA_VK_QSA_GATHER=4096`): one workgroup per KV head with all 8 query heads when the model has 8 query heads per KV head, query registers hoisted across the 4 cells, transposed query layout, K/V prefetch per 32-cell chunk, and double-buffered score/weight shared memory.
- Vulkan QSA indexer scores (`qsa_score`, `qsa_score_s`): single-row decode path keeps the 4 query heads in registers and scatter-reduces them together; prefill chunks hold 4 rows per warp in registers and read each 512 B pool row directly from L1/L2 (no shared staging barrier) for 32 rows; bit-exact with the per-row kernel.
- Vulkan decode: parallel PLE table row reads, `STRATA_PLE_TILE=256` keeps more experts GPU-resident, direct block-decode fast paths for Q8_0/Q4_K/Q5_K/IQ4_XS/IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S, 64-bit activation loads, and MoE combine layers skip the device-scope barrier unless an expert spilled to the CPU.
- Vulkan Inkling 2 Mini tile attention (`ink_attn_prefill_tile`): 512 threads and two keys per step with 16-lane reductions.
- Vulkan `quant_q8`: 16-byte loads and stores with alignment guards.
- HIP: RDNA2 int8 prefill and wave32 QSA gather enabled by default on gfx1030 to gfx1032; see [docs/HIP.md](docs/HIP.md).

### Qwen4 Swift benchmarks

Host: AMD Ryzen 5 5600G, 38 GiB RAM, AMD Radeon RX 6700 XT 12 GB, RADV (Mesa 26.3.3). Model: Qwen4 Swift IQ3_XXS (Qwen4-35B-A3B with PLE n-gram table). Measured through OpenCode ACP (`opencode acp` 2.6.7) against one fresh Vulkan `rustingstrata serve` process per row, with a provider-only Local OpenCode config (no MCP servers, plugins or project instructions; 12 built-in tools). Token counts are OpenCode's ACP `usage` values: input is `totalTokens - outputTokens`, output is `outputTokens` (thinking included). Prefill and decode rates are the server phase timers for the matching request; OpenCode's one-off title-generation request is excluded. The user text repeats the `rustingstrata bench` prose paragraph, sized so the total OpenCode input (its system prompt, tool schemas and user text) reaches each target, and ends with a request to print the integers 1–80. Prefill values in the table are from the no-draft rows. Settings: `STRATA_VK_QSA_GATHER=4096 STRATA_PLE_TILE=256 STRATA_ADAPT_EVERY=0`, `--chunk 4096 --vram-margin 256`, fixed warmed expert profile, one run per row. The 256K rows sent one tiny warm-up prompt in the same ACP session so OpenCode generated its title first; OpenCode then cached ~5.2K prompt tokens from that turn.

| Prompt | Context | Input tokens (ACP) | Output tokens none / suffix | Prefill (tok/s) | Decode suffix (tok/s) | Decode no draft (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 10K | 16384 | 10,240 | 258 / 257 | 1638 | 73.0 | 86.8 |
| 32K | 36864 | 32,731 | 285 / 272 | 1704 | 74.7 | 85.1 |
| 100K | 131072 | 102,411 | 277 / 270 | 1507 | 61.0 | 68.8 |
| 256K | 270336 | 262,151 / 262,145 | 258 / 260 | 1385 | 37.8 | 48.3 |

> **Note:** OpenCode ACP sends its built-in system prompt and tool schemas on every request, so even a small prompt starts with ~5.1K tokens of OpenCode context; this is not directly comparable with the earlier direct `rustingstrata bench` table (repeated prose, no OpenCode context: 32K 1977 prefill / 95.4 no-draft decode, 100K 1834 / 88.2–91.1). Decode suffix (`--spec-type suffix`) accepted few drafts on these prompts' numbered output (0–15%), so it is slower than no-draft decode here; the earlier repeated-text suffix figures had near-100% acceptance. Resident experts at ctx 16384 / 36864 / 131072 / 270336 were 7821 / 7440 / 5680 / 3040 (2770 with suffix at 256K); expert hit rates fell to 92% at 100K and 64% (52% suffix) at 256K, matching the decode drop. Direct-bench kernel history: 100K no-draft decode rose from 30.6 to 88.2–91.1 tok/s after parallel PLE reads, direct GEMV block decode, unfused MoE down/combine, QSA score and decode-loop changes, host-mapped per-layer route history, one-shot Host copy, RDNA2 GQA decode grouping G=4, 512-thread `hc_write_norm`, two-block `qsa_score` latency hiding, warp-aggregated `qsa_select` histogram atomics, the multi-block `qsa_sel_hist`/`qsa_sel_count`/`qsa_sel_write` selection chain, decode qkv+gate `gemvq2` pairing, and prefill fusions (`hc_norm_all`/`hc_mix_norm_q` per-token scales, deferred FFN `hc_write`, `qsa_score_s` direct pool loads, `gemmi_r2`/`gemm_f_r2` FMA form, late-V gather, parallel block-scale divisions in `hc_norm_all`, vectorized `conv_seq`/`moe_combine_seq`/`hc_mix_norm_q`, 32-row 8-lane `deltanet_chunk`, and n=128 `l2_norm`/`norm_gate` single-load paths). These are single-run ACP values; the 32K suffix arm's prefill (1385 tok/s, not shown) was an outlier below its no-draft run.

Supported models: [Qwen3](docs/MODELS.md#qwen-models), [Qwen3-Next](docs/MODELS.md#qwen-models),
[Qwen3.5/3.6](docs/MODELS.md#qwen-models), [Qwen3.8-Flash-Next](docs/MODELS.md#qwen-models),
[Qwen4-35B-A3B](docs/MODELS.md#qwen4-35b-a3b-ud-q5_k_m-395-gb), [MiniCPM5](docs/MODELS.md#minicpm5-15b-a25b),
[Recursive Flint](docs/MODELS.md#recursive-flint), [Gemma 4](docs/MODELS.md#gemma-4-26b-a4b-ud-q4_k_xl-17-gb),
[DeepSeek-V4.1-Flash](docs/MODELS.md#deepseek-v41-flash-iq2_xxs-249-gb),
[GLM-5.3-Flash](docs/MODELS.md#glm-53-flash-ud-q2_k_xl-119-gb),
[Hy4-flash](docs/MODELS.md#hy4-flash-iq2_siq2_xxs-85-gb), [Hy4.1-flash](docs/MODELS.md#hy41-flash),
[Inkling 2 Mini](docs/MODELS.md#inkling-2-mini-iq4_nl-176-gb),
[Kolibri 1.1](docs/MODELS.md#kolibri-11-q4_k_m-434-gb),
[GigaChat 4](docs/MODELS.md#gigachat-4-37b-a4b-q4_k_m-23-gb),
[Muse Glimmer 1.5](docs/MODELS.md#muse-glimmer-15-30b),
[NemoChonk Nano](docs/MODELS.md#nemochonk-nano-95b-a7b-iq2_m-35-gb-q4_k_m-59-gb-mxfp4-60-gb),
[SparkV1.1 50M](docs/MODELS.md#sparkv11-50m-chat), [Spark V1 10M](docs/MODELS.md#sparkv1-10m-a7m)
and [Ternary Bonsai 2](docs/MODELS.md#ternary-bonsai-2-2b-and-9b-ptq1_0).
The GGUF types and the notes for each model are in [docs/MODELS.md](docs/MODELS.md).

Version 1.9.1.

## Numbers

Qwen3.6-35B-A3B on an RTX 3060 12 GB (Ryzen 5 7600X, 32 GB RAM), CUDA, greedy, against llama.cpp tuned for the same
file. Neither file fits in VRAM.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), decode after a 4K prompt | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, prefill of a 4K prompt | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), decode after a 4K prompt | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, prefill of a 4K prompt | 2216 tok/s | ~2236 |

### Many users at once

`serve --parallel N` decodes the requests together in one batched forward (CUDA). The table is total decode tok/s on
the same machine. The load script is `tools/loadtest.py`: N streamed chats at once, 128 reply tokens each, greedy.

| Clients | Qwen3-4B, RustingStrata (Q4_K_M) | Qwen3-4B, vLLM 0.33 (bf16) | Qwen3.6-35B-A3B UD-Q5_K_M, RustingStrata |
|---:|---:|---:|---:|
| 1 | 91.3 | 36.7 | 49.0 |
| 4 | 228.1 | 139.9 | 88.9 |
| 16 | 799.0 | 520.1 | 100.7 |
| 64 | 1698 | 1688-1765 | 129.3 |

- vLLM runs bf16 weights and RustingStrata runs Q4_K_M, so the Qwen3-4B columns are not like for like.
- The 27 GB MoE file does not fit on the 12 GB card, so vLLM was not run on it.
- The MoE column moves by about 30% between runs on this machine.

The method, Vulkan, the other models and the quality checks are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

```powershell
# Windows: installs to %LOCALAPPDATA%\Programs\RustingStrata, adds it to PATH, makes a Start menu entry
irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 | iex
```

```bash
# Linux x86_64: installs to ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh

# Arch Linux (AUR)
yay -S rustingstrata-bin

# From source (Rust 2024 edition; on Windows install the Visual Studio C++ Build Tools first)
cargo build --release    # the binary is target/release/rustingstrata
```

Binaries are also on the [releases page](https://github.com/RustingStudio/RustingStrata/releases).

`rustingstrata update` replaces the binary with the newest release. `rustingstrata update --check` only says whether
one is out, and `serve` prints a line at start when one is. A binary from a package manager (the AUR package) is
updated with that package manager.

### GPU requirements

`--gpu` picks CUDA when it loads, else Vulkan. `--backend cuda`, `--backend vulkan` or `--backend hip` chooses one.

| Backend | Needs |
|---|---|
| CUDA | An NVIDIA driver with the CUDA NVRTC library. Pascal (sm_61), Volta (sm_70), Turing (sm_75) and Ampere or newer (sm_80+). |
| Vulkan | A Vulkan 1.3 driver with int8/16/64 and subgroup size 32 or a fixed 64. shaderFloat64 is used where present; without it (Intel Arc) the FP64-free kernel variants run, see [docs/INTEL_ARC.md](docs/INTEL_ARC.md). |
| HIP | A ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`). Experimental: see [docs/HIP.md](docs/HIP.md). |

- The first CUDA run compiles the kernels (~15 s) and caches them. HIP compiles for the card's `gfx` target on first
  use.
- CUDA 13 dropped Pascal and Volta, so a P40 or a V100 needs the 12.x toolkit. Maxwell and older cards use Vulkan.
- NVRTC is found by name: `libnvrtc.so`, or `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll` on Windows (on `PATH` or
  under `%CUDA_PATH%\bin`). `STRATA_NVRTC` names another file. Without NVRTC the run falls back to Vulkan.
- A Vulkan driver without one of the features is refused at start, with the list of what it lacks.
- A user runs Inkling 2 Mini on an Intel Arc B580 with Vulkan.

Every GPU tried so far is in [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md).

### Uninstall

Delete the binary and the data folders. The models folder can be large: keep it if other tools use the files.

```bash
rm ~/.local/bin/rustingstrata           # AUR: yay -R rustingstrata-bin
rm -r ~/.cache/rusting_strata           # kernels, calibration, expert profiles
rm -r ~/.local/share/rusting_strata     # downloaded models, usage stats
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata", "$env:LOCALAPPDATA\rusting_strata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` and `--models-dir` move these folders: delete them where you pointed them. Models
that the chat page found in the Hugging Face or llama.cpp cache stay there.

## Quick start

Run `rustingstrata` with no arguments, or double-click `rustingstrata.exe` on Windows. It starts a server on
http://127.0.0.1:8080 and opens the chat page. The chat page downloads models from Hugging Face and switches between
the models in your models folder.

Any app that takes an OpenAI-compatible address can use `http://127.0.0.1:8080/v1` (Open WebUI, Jan, SillyTavern,
code editors).

`rustingstrata interface` asks a few questions in the terminal, prints the command they make and runs it.

With flags:

```bash
M=path/to/model.gguf

rustingstrata serve --gpu --open               # the chat page; it downloads models
rustingstrata calibrate --model $M --dry-run   # preview what calibrate will measure
rustingstrata calibrate --model $M             # once per model and machine: finds the fastest settings
rustingstrata chat --model $M --gpu            # --think false turns thinking off, --temp 0.7 samples
rustingstrata generate --model $M --gpu --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --gpu --addr 127.0.0.1:8080
rustingstrata serve --model $M --gpu --pretty --graph --status-interval 250ms   # live metrics and speed graphs
rustingstrata bench --model $M --gpu --pp 512,4096 --tg 128
```

Without `--gpu` the model runs on the CPU reference, which is slow and meant for checking. On a machine without a
usable GPU, use `--fast-cpu`. DeepSeek, GLM, Hy4 and Inkling 2 open the GPU by themselves.
[SparkV1.1 50M](docs/MODELS.md#sparkv11-50m-chat) runs on CPU or CUDA with `--gpu`.
[Spark V1 10M](docs/MODELS.md#sparkv1-10m-a7m) runs on the CPU without extra flags.

### RAM watchdog

Opt-in, off by default: pass `--watchdog` (a global flag, before or after the command; any generate-class
command — `generate`/`chat`/`serve`/`bench`/`score`/`perplexity`/`rpc-worker`, all architectures including
own-arch/Spark CPU paths — arms it) or, for library embedding, call
`rusting_strata::memory::enable_ram_guards()` before running inference. When enabled, the RAM watchdog and
the working-set governor arm at `run()` entry and again at runner entry (once per process). The watchdog
polls available RAM every 500 ms and hard-exits the process (exit code 3, with a `*** RAM WATCHDOG TRIP [...]`
line on stderr) to stop dirty pages spilling to the pagefile and wearing the SSD. It never trips on healthy
high utilization; it trips only near the floor or on detected spill, pagefile growth, or read storms.

- `STRATA_RAM_FLOOR_MB` sets the floor in MiB (default 2048, clamped 512-16384); it takes effect only when
  armed. Once armed there is no kill-switch. A machine already below the floor trips after ~2 s by design;
  lower the floor (minimum 512) only if you accept the spill risk.
- `STRATA_WD_READ_STORM=0` (when armed) disables only the ungated read-storm sub-trips (scattered-ops,
  sustained-bandwidth, and decode-amplification trips). The floor, spill, pagefile, and saturation-zone trips
  stay armed.
- Windows gets the full set when armed: the governor trims the working set toward measured private commit
  plus file room (soft quota only, never below private + 512 MiB, so dirty anon is never forced to spill),
  and the trim-based thrash trips are live. `STRATA_WS_CAP_MB` (when armed) tightens the governor target only,
  never below private + 2 GiB.
- Linux is watchdog-only when armed (the governor is Windows-only): below-floor and swap-pagefile trips work,
  but the process-IO and read-storm trips are inert (no counters). On other platforms the watchdog does not
  spawn at all, since available RAM cannot be measured there.
- Limitation: library embedding that bypasses both `run()` and `Engine::runner` (for example a custom
  harness) is not covered unless the harness enables and arms the guards itself.

## Docs

- [USAGE.md](docs/USAGE.md): every command and flag, the chat page, the server API, prompt caching, several GPUs.
- [MODELS.md](docs/MODELS.md): supported models and GGUF types, and the notes for each model.
- [HOSTING.md](docs/HOSTING.md): running a server for other people.
- [RPC.md](docs/RPC.md): running the first layers on a GPU in another machine.
- [CALIBRATION.md](docs/CALIBRATION.md): `rustingstrata calibrate` and the file it writes.
- [BENCHMARKS.md](docs/BENCHMARKS.md): every model against llama.cpp. Older runs are in the
  [benchmark history](docs/README.md#benchmark-history).
- [SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md), [AMD.md](docs/AMD.md), [HIP.md](docs/HIP.md): the GPUs tried so far,
  AMD notes, the HIP backend.
- [KV_STREAM.md](docs/KV_STREAM.md): `--kv-stream` — the KV cache paged between host RAM and VRAM, the two
  resident budgets, and the measured results on an RX 9070 XT.
- [VISION.md](docs/VISION.md): image input. [LORA.md](docs/LORA.md): LoRA adapters.

## Development

```bash
cargo build --release
cargo test --release      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra=--gpu --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

The command line is in `src/main.rs`, the HTTP server in `src/serve.rs`, the CPU reference forward in `src/model.rs`
and the GPU forward in `src/gpu_model.rs`. The GPU backends are `src/cuda/`, `src/vulkan/` and `src/hip/`.

## License

RustingStrata is released under the [RustingStrata License 1.0](LICENSE.md). You may use, modify and distribute it,
including for commercial services, as long as you keep the license and credit Vasyl Trefilov as the original author.
You may not sell RustingStrata itself.
