# omlx-research

Public integration mirror of [`jundot/omlx`](https://github.com/jundot/omlx) stacking our open upstream PRs and follow-up research PRs on top of upstream `main`.
Each dated section compares **`jundot/omlx` `main`** against **`omlx-research`** end-to-end (`omlx serve`). Newer updates are prepended at the top; the original upstream `README.md` follows unchanged below.

---

## 2026-12-26 · base `jundot/omlx@dca25f1d` (2026-12-23) · head `1b33cbbf`

### At a Glance (`jundot/omlx` `main` -> `omlx-research`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/research-summary-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/research-summary-light.svg">
    <img alt="omlx-research vs jundot/omlx main E2E summary across Qwen4 (M5/M4 Max) and NemoChonk 95B (M5 Max)" src="docs/images/research-summary-light.svg" width="900">
  </picture>
</p>

- **Long-context memory & 36 GiB 1Mi viability (Qwen4)**: Cuts peak `phys_footprint` by **-5.57 GiB at 512Ki on M4 Max 36 GiB** (`-20.2%`) and **-5.37 GiB at 1Mi on M5 Max 128 GiB** (`-9.5%`, Metal peak `-6.64 GiB`). On 36 GiB M4 Max, `main` throttles and aborts at 1Mi (with `HTTP 400` on follow-ups), while `omlx-research` completes 1Mi (`25.08 GiB`) and serves both immediate and +15 s follow-ups with **`HTTP 200 OK`**.
- **Long-context multi-turn TTFT & decode (Qwen4)**: Cuts follow-up TTFT by **-22.0% at 512Ki** and **-23.6% at 1Mi** on M5 Max (`-21.3%` at 256Ki on M4 Max), speeds up long-context decode by **+18.2% / +30.6% / +44.1%** at 256Ki / 512Ki / 1Mi on M5 Max (**+24.2%** at 110K on M4 Max), and cuts M4 Max steel cold prefill TTFT by **-4.9% (256Ki)** and **-6.9% (512Ki)** while keeping M5 Max NAX cold prefill neutral (`±0.6%`).
- **M5 INT8 (A8) prefill (Mistral Large 5 / NemoChonk 95B)**: Speeds up cold prefill throughput by **+14.4% at 32Ki** and **+14.2% at 64Ki** (`-12.6%` / `-12.5%` TTFT) on M5 Max with unchanged memory footprint (`60.3–60.8 GiB`).
- **Constrained decoding & tool calling (Muse Glimmer 1.5 + DFlash2)**: Eliminates 32-space JSON padding across unprompted `json_schema` requests, boosts decode speed by **+7.7% to +137.8%** (up to **121.6 tok/s**, DFlash2 **2.55 -> 6.29 tok/cycle**, acceptance **59.7% -> 88.1%** on `rgb_colors`), and restores `tools` + `response_format` parallel ATEM tool calls (**0 -> 2 calls** at **116.9 tok/s**, DFlash2 **6.22 tok/cycle / 91.0%**) with zero rejected tokens or server errors.

---

### Server E2E — Apple M5 Max 128 GiB (`Qwen4-35B-A3B-oQ4e-mtp`)

| Area | Metric | `jundot/omlx` `main` (`dca25f1d`) | `omlx-research` (`102c224b`) | Delta |
|---|---|---:|---:|---:|
| **Prefill** | Cold 256Ki (TTFT · tok/s) | 50.92 s · 5,028 | 51.11 s · 5,009 | +0.4% TTFT (neutral) |
| | Cold 512Ki (TTFT · tok/s) | 120.42 s · 4,344 | 121.20 s · 4,316 | +0.6% TTFT (neutral) |
| | Cold 1Mi (TTFT · tok/s) | 304.26 s · 3,420 | 303.95 s · 3,424 | -0.1% TTFT (neutral) |
| **Follow-up** | 256Ki (TTFT · decode) | 0.48 s · 93.5 tok/s | **0.44 s · 110.6 tok/s** | **-9.4% TTFT · +18.2% decode** |
| | 512Ki (TTFT · decode) | 0.82 s · 75.1 tok/s | **0.64 s · 98.1 tok/s** | **-22.0% TTFT · +30.6% decode** |
| | 1Mi (TTFT · decode) | 1.57 s · 51.8 tok/s | **1.20 s · 74.7 tok/s** | **-23.6% TTFT · +44.1% decode** |
| **Decode** | 4K median (3 turns) | 240.6 tok/s | **245.5 tok/s** | **+2.0%** |
| **Memory** | Peak footprint 256Ki | 41.99 GiB | **40.76 GiB** | **-1.23 GiB (-2.9%)** |
| | Peak footprint 512Ki | 47.18 GiB | **44.54 GiB** | **-2.64 GiB (-5.6%)** |
| | Peak footprint 1Mi | 56.57 GiB | **51.20 GiB** | **-5.37 GiB (-9.5%)*** |

- **Hardware / Model**: Apple M5 Max 128 GiB · macOS 27.2.1 · `Qwen4-35B-A3B-oQ4e-mtp`
- **Serving config**: backbone KV `affine4` · PLE RAM resident · A8 `ON (min_tokens=128)` · NAX kernels · adaptive MTP · `temperature=0` · ABBA (2 runs each at 256Ki/512Ki, 1 run at 1Mi) · cold `cached_tokens=0` · 0 memory throttling across all runs · `omlx-research` enables **`qwen4_qsa_indexer_kv_dtype="fp8"`** and **`mtp_head_kv_scheme="affine4"`**.
- *\*1Mi Metal peak memory drops from `54.74 GiB` to `48.10 GiB` (**`-6.64 GiB`**) as packed NAX sparse-GQA (`#16`) eliminates the 2 GiB dense K/V copy spike.*

### Server E2E — Apple M4 Max 36 GiB (`Qwen4-35B-A3B-oQ2.5h-mtp-mlfix`)

| Area | Metric | `jundot/omlx` `main` (`dca25f1d`) | `omlx-research` (`102c224b`) | Delta |
|---|---|---:|---:|---:|
| **Prefill** | Cold 110K (TTFT · tok/s) | 94.86 s · 1,156 | **91.89 s · 1,193** | **-3.1% TTFT (+3.2% tok/s)** |
| | Cold 256Ki (TTFT · tok/s) | 233.68 s · 1,095 | **222.13 s · 1,152** | **-4.9% TTFT (+5.2% tok/s)** |
| | Cold 512Ki (TTFT · tok/s) | 526.70 s · 993 | **490.36 s · 1,067** | **-6.9% TTFT (+7.4% tok/s)** |
| | Cold 1Mi (1,040,708 tok) | *throttled / aborted*† | **1,159.6 s · 897 (`200 OK`)** | **completes on 36 GiB** |
| **Follow-up** | 256Ki (+15 s: TTFT · decode) | 0.75 s · 59.6 tok/s | **0.59 s · 68.9 tok/s** | **-21.3% TTFT · +15.5% decode** |
| | 512Ki (+15 s: TTFT · decode) | *throttled (excluded)*† | **0.81 s · 63.9 tok/s** | **unthrottled** |
| | 1Mi (immediate / +15 s) | `HTTP 400` / `HTTP 400` | **`200` (2.52 s) / `200` (2.84 s · 62.0 tok/s)** | **guard fixed** |
| **Decode** | 4K median (3 turns) | 152.2 tok/s | 149.5 tok/s | -1.8% |
| | 110K follow-up (3,500 tok) | 124.0 tok/s | **154.1 tok/s** | **+24.2%** |
| **Memory** | Peak footprint 256Ki | 21.90 GiB | **19.16 GiB** | **-2.74 GiB (-12.5%)** |
| | Peak footprint 512Ki | 27.61 GiB | **22.04 GiB** | **-5.57 GiB (-20.2%)** |
| | Peak footprint 1Mi | 28.92 GiB *(aborted)* | **25.08 GiB** | **-3.84 GiB+ (fits in 36 GiB)** |

- **Hardware / Model**: Apple M4 Max 36 GiB · macOS 27.2.1 · `Qwen4-35B-A3B-oQ2.5h-mtp-mlfix`
- **Serving config**: backbone KV `affine4` · PLE SSD `mmap` · A8 `OFF` · steel kernels · adaptive MTP · `temperature=0` · cold `cached_tokens=0` · `omlx-research` enables **`qwen4_qsa_indexer_kv_dtype="fp8"`** and **`mtp_head_kv_scheme="affine4"`**.
- *†Throttled `main` speed numbers are excluded: at 512Ki follow-up, `main` triggered `adaptive_prefill_throttle` (LRU eviction pause at `27.61 GiB`), whereas `omlx-research` ran with zero throttling (`22.04 GiB`). At 1Mi on 36 GiB, `main` exceeded `max_bytes` from 36K tokens (`chunk -> 32`, 10,758 warnings) and aborted with empty output after 51.8 min, while `omlx-research` recorded zero `max_bytes` warnings and passed needle recall (`needle_ok=true`) plus both follow-ups.*

### Server E2E — Apple M5 Max 128 GiB (`NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`)

| Area | Metric | `jundot/omlx` `main` (`dca25f1d`) | `omlx-research` (`102c224b`) | Delta |
|---|---|---:|---:|---:|
| **Prefill** | Cold 32Ki (33,013 tok: TTFT · tok/s) | 9.94 s · 3,323 | **8.69 s · 3,801** | **-12.6% TTFT (+14.4% tok/s)** |
| | Cold 64Ki (65,861 tok: TTFT · tok/s) | 20.62 s · 3,194 | **18.05 s · 3,649** | **-12.5% TTFT (+14.2% tok/s)** |
| **Memory** | Peak footprint (32Ki / 64Ki) | 60.33 / 60.84 GiB | 60.35 / 60.52 GiB | unchanged |

- **Hardware / Model**: Apple M5 Max 128 GiB · macOS 27.2.1 · `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`
- **Serving config**: KV `bf16` · `a8_prefill_enabled=True (min_tokens=128)` (`Mistral Large 5 A8 prefill on 228 modules` in `omlx-research`) · MTP `ON` · `temperature=0` · ABBA (2 runs each with pre-warm + inter-run cooldown) · cold `cached_tokens=0` · all `needle_ok=true`.

### Server E2E — Apple M5 Max 128 GiB (`Muse-Glimmer-1.5-30B-oQ4e` + DFlash2)

| Area | Case | `#6742` only (`899019bc`)* | `omlx-research` (`1b33cbbf`) | Delta |
|---|---|---:|---:|---:|
| **`json_schema`** *(no prompt hint)* | `bat_ball` (`/v1/chat/completions`) | 178 tok (pad32) · 90.2 tok/s · DFlash 4.25 (81.2%) | **126 tok (0 pad) · 97.1 tok/s · DFlash 4.54 (82.2%)** | **-29.0% tok · +7.7% tok/s · 0 pad** |
| | `temp_convert` (`/v1/chat/completions`) | 179 tok (pad32) · 89.1 tok/s · DFlash 4.45 (83.7%) | **132 tok (0 pad) · 119.6 tok/s · DFlash 5.94 (87.8%)** | **-26.3% tok · +34.3% tok/s · +4.1 pp** |
| | `rgb_colors` (`/v1/chat/completions`) | 193 tok · 51.1 tok/s · DFlash 2.55 (59.7%) | **90 tok · 121.6 tok/s · DFlash 6.29 (88.1%)** | **-53.4% tok · +137.8% tok/s · +28.4 pp** |
| | `calendar` (`/v1/responses`) | 120 tok (pad32) · 1.66 s · DFlash 4.17 (81.8%) | **133 tok (0 pad) · 1.57 s · DFlash 5.15 (81.0%)** | **-5.4% time · +23.5% tok/cyc · 0 pad** |
| **`tools` + `response_format`** | Turn 1 (`get_weather` + `search_web`) | `stop`, **0 calls** (hallucinated `18.5°C`) · 51.9 tok/s · DFlash 2.78 (62.7%) | **`tool_calls`, 2 parallel calls** · **116.9 tok/s** · DFlash **6.22 (91.0%)** | **tool calling restored** |
| | Turn 2 after tool results -> JSON | *skipped (no turn-1 calls)* | **`stop`, valid JSON** (`temperature_c: 12`) · **77.7 tok/s** · DFlash **4.25 (79.4%)** | **end-to-end tool loop** |
| | Direct math (no tool needed) | `stop` `{"product": 42}` · 65.0 tok/s · DFlash 3.36 (70.8%) | **`stop` `{"product": 42}` · 91.5 tok/s · DFlash 4.93 (80.3%)** | **+40.8% tok/s · +9.5 pp** |
| **Concurrent** *(DFlash active)* | `conc_a` (JSON) + `conc_b` (`tools`+JSON) | `conc_a` 127 tok (pad32); `conc_b` **`stop`, 0 calls** | **`conc_a` 79 tok (0 pad); `conc_b` `tool_calls` (1 call)** | **concurrent tools restored** |

- **Hardware / Model**: Apple M5 Max 128 GiB · macOS 27.2.1 · `Muse-Glimmer-1.5-30B-oQ4e` (official `chat_template.jinja` `SHA-256: ea996e9c9830`) + `allwastedtime/Muse-Glimmer-1.5-30B-assistant-oQ4e` (`dflash2`, `block=9`, `adaptive=True`)
- **Serving config**: isolated `omlx serve --no-cache --headless` (`cached_tokens=0`) · KV `affine4` (`4.0` bit, `turboquant_skip_last=False`) · `a8_prefill_enabled=True (min_tokens=128)` (identical `oQ A8` kernels on both builds) · `temperature=0.0` · `reasoning_effort="low"` · `xgrammar 0.2.9` · ABBA (2 measured runs each after a full-suite warm-up pass) · zero `GrammarMatcher rejected token` and zero server `ERROR`/`Traceback` lines across all 4 runs.
- *\*Baseline uses `#6742` (`899019bc`) rather than unmodified `dca25f1d`, because `dca25f1d` lacks Muse Glimmer channel structural-tag framing for `response_format` (`jundot/omlx#6739`).*

---

### Stacked PRs on `jundot/omlx@dca25f1d` (11 fork PRs + upstream `#6742`)

| Category | Fork PR | Upstream | One-line Summary |
|---|---|---|---|
| **Qwen4 KV / QSA** | [#2](https://github.com/DT-HJ/omlx-research/pull/2) | [jundot/omlx#6938](https://github.com/jundot/omlx/pull/6938) | Opt-in FP8 pooled QSA indexer keys with fused Metal/NAX scoring kernels. |
| | [#3](https://github.com/DT-HJ/omlx-research/pull/3), [#15](https://github.com/DT-HJ/omlx-research/pull/15) | [jundot/omlx#6939](https://github.com/jundot/omlx/pull/6939) | Drop historical raw QSA indexer keys (64-tok rolling tail) + `TransformersQSAKVCache.trim`. |
| | [#16](https://github.com/DT-HJ/omlx-research/pull/16) | research only | Packed `affine4`/`affine8` sparse-GQA kernels (steel & NAX) skipping dense K/V copy on long histories. |
| **Qwen4 MTP** | [#17](https://github.com/DT-HJ/omlx-research/pull/17) | research only | Opt-in `mtp_head_kv_scheme` (`affine8`/`affine4`) cutting MTP head KV memory up to 72%. |
| **Memory Guard** | [#18](https://github.com/DT-HJ/omlx-research/pull/18) | research only | Cap & reclaim MTP sidecars under pressure, align short quantized QSA pricing, extend cleanup wait to 15 s. |
| **Mistral 5 A8** | [#1](https://github.com/DT-HJ/omlx-research/pull/1) | [jundot/omlx#6917](https://github.com/jundot/omlx/pull/6917) | M5 INT8 activation (A8) prefill for Mistral Large 5 dense projections and routed experts. |
| **Trellis SIMD** | [#4](https://github.com/DT-HJ/omlx-research/pull/4) | [jundot/omlx#6974](https://github.com/jundot/omlx/pull/6974) | Enable dense Trellis `EXPAND` prefill path on non-NAX GPUs (M1–M4). |
| | [#5](https://github.com/DT-HJ/omlx-research/pull/5) | [jundot/omlx#6975](https://github.com/jundot/omlx/pull/6975) | Use `BM=32` for dense non-NAX Trellis MoE prefill above chunk threshold. |
| **Muse Glimmer** | [#6](https://github.com/DT-HJ/omlx-research/pull/6) | [jundot/omlx#7028](https://github.com/jundot/omlx/pull/7028) | Normalize dotted bare tool names emitted by Muse Glimmer 1.5 in the ATEM parser. |
| | [#20](https://github.com/DT-HJ/omlx-research/pull/20) | research only | Pass `json_schema` `response_format` into Muse Glimmer / Spark chat template when xgrammar is active. |
| | — (`c00764c6`) | [jundot/omlx#6742](https://github.com/jundot/omlx/pull/6742) | External prerequisite PR wrapping Muse Glimmer grammar-constrained output in channel structural tags. |
| | [#21](https://github.com/DT-HJ/omlx-research/pull/21) | research only | Allow ATEM tool calls, pre-tool `to=commentary`, and repeated `to=self` reasoning in Muse Glimmer grammar. |

---

> Below is the original upstream [`jundot/omlx`](https://github.com/jundot/omlx) README (unchanged).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-rounded-dark.svg" width="140">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/icon-rounded-light.svg" width="140">
    <img alt="oMLX" src="docs/images/icon-rounded-light.svg" width="140">
  </picture>
</p>

<h1 align="center">oMLX</h1>
<p align="center"><b>LLM inference, optimized for your Mac</b><br>Continuous batching and tiered KV caching, managed directly from your menu bar.</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/python-3.11--3.13-green" alt="Python 3.11-3.13">
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple" alt="Apple Silicon">
</p>

<p align="center">
  <a href="mailto:junkim.dot@gmail.com">junkim.dot@gmail.com</a> · <a href="https://omlx.ai/me">https://omlx.ai/me</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#features">Features</a> ·
  <a href="#models">Models</a> ·
  <a href="#cli-configuration">CLI Configuration</a> ·
  <a href="https://omlx.ai/benchmarks">Benchmarks</a> ·
  <a href="https://omlx.ai">oMLX.ai</a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.it.md">Italiano</a>
</p>

---

<p align="center">
  <img src="docs/images/omlx_dashboard.png" alt="oMLX Admin Dashboard" width="800">
</p>

> *Every LLM server I tried made me choose between convenience and control. I wanted to pin everyday models in memory, auto-swap heavier ones on demand, set context limits - and manage it all from a menu bar.*
>
> *oMLX persists KV cache across a hot in-memory tier and cold SSD tier - even when context changes mid-conversation, all past context stays cached and reusable across requests, making local LLMs practical for real coding work with tools like Claude Code. That's why I built it.*

## Install

### macOS App

Download the `.dmg` from [Releases](https://github.com/jundot/omlx/releases), drag to Applications, done. The app includes in-app auto-update, so future upgrades are just one click. The macOS app also installs a lightweight `~/.omlx/bin/omlx` CLI shim so terminal commands and Apple Shortcuts can control the app-managed server.

### Homebrew

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # With native custom kernels (needs full Xcode)
# No full Xcode? brew install jundot/omlx/omlx installs without the kernels

# Upgrade to the latest version
brew update && brew upgrade omlx

# Run as a background service (auto-restarts on crash)
omlx start

# Optional: MCP (Model Context Protocol) support, then restart to load it
/opt/homebrew/opt/omlx/libexec/bin/pip install mcp
omlx restart
```

### From Source

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make install                # Editable install with the web UI and native custom kernels
# No full Xcode? make install-no-kernels installs without the kernels
make mcp                    # Optional: MCP support, restart `omlx serve` to load it
```

Requires macOS 15.0+ (Sequoia), Python 3.11–3.13, and Apple Silicon (M1/M2/M3/M4/M5).

> **Note on native custom kernels:** GLM-5.2, MiniMax M3, and Qwen3.5 need them.
> Without them those families silently fall back to much slower generic paths --
> for GLM-5.2 the fused DSA prefill is roughly 30x faster with the kernels
> (measured 845 vs ~29 tok/s on an M3 Ultra), and the fallback also uses more
> memory (#2137). `make install` builds them and checks that each one loads. That
> needs full Xcode with the Metal toolchain (`xcodebuild -downloadComponent
> MetalToolchain`); Command Line Tools alone do not provide it (`xcrun: error:
> unable to find utility "metal"`). Without Xcode, use the official DMG, which
> ships the kernels precompiled, or `make install-no-kernels`. A plain
> `pip install -e .` also skips them. `make kernels` rebuilds only the kernels
> from scratch. Homebrew builds them with `--with-custom-kernel`, which also needs
> full Xcode. To verify any install:
>
> ```bash
> python -c "from omlx.custom_kernels import native_kernel_status; print(native_kernel_status())"
> ```

## Quickstart

### macOS App

Launch oMLX from your Applications folder. The Welcome screen guides you through three steps - model directory, server start, and first model download. That's it. To connect OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, or DeepSeek Harness, see [Integrations](#integrations).

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.36.32.png" alt="oMLX Welcome Screen" width="360">
  <img src="docs/images/Screenshot 2026-02-10 at 00.34.30.png" alt="oMLX Menubar" width="240">
</p>

### CLI

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Foreground server attached to this terminal
omlx serve --model-dir ~/models
```

The server discovers LLMs, VLMs, embedding models, and rerankers from subdirectories automatically. Any OpenAI-compatible client can connect to `http://localhost:8000/v1`. A built-in chat UI is also available at `http://localhost:8000/admin/chat`.

### Homebrew Service

If you installed via Homebrew, you can run oMLX as a managed background service:

```bash
omlx start                    # Start via brew services
omlx stop                     # Stop
omlx restart                  # Restart

brew services start omlx    # Start (auto-restarts on crash)
brew services stop omlx     # Stop
brew services restart omlx  # Restart
brew services info omlx     # Check status
```

The service runs `omlx serve` with zero-config defaults (`~/.omlx/models`, port 8000). `omlx start`, `omlx stop`, and `omlx restart` are the portable lifecycle commands; Homebrew installs delegate them to `brew services`. To customize, run `omlx serve --model-dir /your/path` once to persist settings to `~/.omlx/settings.json`.

Logs are written to two locations:
- **Service log**: `$(brew --prefix)/var/log/omlx.log` (stdout/stderr)
- **Server log**: `~/.omlx/logs/server.log` (structured application log)

## Features

Supports text LLMs, vision-language models (VLM), OCR models, embeddings, and rerankers on Apple Silicon.

### Admin Dashboard

Web UI at `/admin` for real-time monitoring, model management, chat, benchmark, and per-model settings. Supports English, Korean, Japanese, Chinese, French, Russian, Spanish, and Brazilian Portuguese. All CDN dependencies are vendored for fully offline operation.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.45.34.png" alt="oMLX Admin Dashboard" width="720">
</p>

### Experimental Multi-Mac Inference

Source builds can split one downloaded language model across unequal-memory Macs
using MLX pipeline ranks over Ring or Thunderbolt RDMA/JACCL. The Cluster
dashboard handles read-only peer discovery, strict SSH/runtime verification,
byte-aware unequal shard planning, measured compute/link rebalancing,
headroom-aware execution tuning, activation, and a live shard/performance map
on both Macs. Interactive, balanced, and throughput profiles expose coalesced
batching, prompt-cache affinity, rotating-KV limits, Ring connection tuning,
and a capability-gated experimental token-only output path. See
[Distributed inference across Macs](docs/experimental/distributed-cluster.md) for setup,
security boundaries, current limitations, and the physical-hardware validation
checklist.

A paired Mac can also speed up prefill without splitting the model: the
[Prefill Accelerator](docs/experimental/prefill-accelerator.md) runs the first
layers of long prompts on the other Mac while the model, its cache and
decoding stay on this one (DeepSeek V4.1, GLM-5.3, Qwen3.8 Flash-Next,
Qwen3.8 27B, MiniMax M3, Inkling 2 and Muse Glimmer 1.5). The helper can also be a Linux machine with
NVIDIA GPUs running [omlx-cuda-helper](apps/omlx-cuda-helper/README.md).

### Vision-Language Models

Run VLMs with the same continuous batching and tiered KV cache stack as text LLMs. Supports multi-image chat, base64/URL/file image inputs, and tool calling with vision context. MiMo V2.6 checkpoints with bundled sidecars also accept sampled-frame video and 24 kHz audio. Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints (dense and MoE) and Muse Glimmer 1.5 checkpoints with a video processor accept native video input as base64 `video_url` / `input_video` data URIs; video needs OpenCV (`opencv-python-headless`). Glimmer samples up to 64 frames per clip and pairs them with timestamps. Send video separately from images and audio. oQ conversion of official MiMo V2.6 checkpoints preserves image and audio support. OCR models (DeepSeek-OCR, DOTS-OCR, GLM-OCR) are auto-detected with optimized prompts.

### Tiered KV Cache (Hot + Cold)

Block-based KV cache management inspired by vLLM, with prefix sharing and Copy-on-Write. The cache operates across two tiers:

- **Hot tier (RAM)**: Frequently accessed blocks stay in memory for fast access.
- **Cold tier (SSD)**: When the hot cache fills up, blocks are offloaded to SSD in safetensors format. On the next request with a matching prefix, they're restored from disk instead of recomputed from scratch - even after a server restart.

While the cache is enabled, decision models (Clef, OpenJev) also reuse the system prompt, images and state that `/v1/systemone` requests repeat with other questions, kept in memory per model up to 1 GB.

Optional [Affine4](docs/affine4.md) and [Affine8](docs/affine8.md) KV compression add signed 4-bit and 8-bit cache formats with Metal TensorOps decode attention and a portable fallback. Select either under **Model settings → Memory Saving → KV cache compression**.

<p align="center">
  <img src="docs/images/omlx_hot_cold_cache.png" alt="oMLX Hot & Cold Cache" width="720">
</p>

### Continuous Batching

Handles concurrent requests through mlx-lm's BatchGenerator. Max concurrent requests is configurable via CLI or admin panel.

### Claude Code Optimization

Runs smaller context models with Claude Code by reporting the model's real context window to auto-compact instead of scaling token counts, and SSE keep-alive prevents read timeouts during long prefill.

### Multi-Model Serving

Load LLMs, VLMs, embedding models, and rerankers within the same server. Models are managed through a combination of automatic and manual controls:

- **LRU eviction**: Least-recently-used models are evicted automatically when memory runs low.
- **Manual load/unload**: Interactive status badges in the admin panel let you load or unload models on demand.
- **Model pinning**: Pin frequently used models to keep them always loaded.
- **Per-model TTL**: Set an idle timeout per model to auto-unload after a period of inactivity.
- **Process memory enforcement**: Total memory limit (default: system RAM - 8GB) prevents system-wide OOM.

### Per-Model Settings

Configure sampling parameters, chat template kwargs, TTL, model alias, model type override, and more per model directly from the admin panel. Changes apply immediately without server restart.

- **Model alias**: set a custom API-visible name. `/v1/models` returns the alias, and requests accept both the alias and directory name.
- **Model type override**: manually set a model as LLM or VLM regardless of auto-detection.
- **External engine**: serve the models [Splash](https://github.com/incoai/splash) supports, including GGUF files, from your model directories on Splash's Metal engine in its own process. See [docs/Splash.md](docs/Splash.md) for the supported models and Splash versions.
- **Profiles**: save named bundles of per-model settings and switch between them from the admin panel. A profile can optionally be exposed as its own model: `/v1/models` then also lists `<model>:<profile>` (e.g. `qwen3-8b:thinking`), which serves on the same engine as the base model with the profile's settings overlaid per request — no extra memory, no reload. When the base model has an alias, the exposed ID is advertised as `<alias>:<profile>`; the directory-name form keeps working, just like for the base model.

<p align="center">
  <img src="docs/images/omlx_ChatTemplateKwargs.png" alt="oMLX Chat Template Kwargs" width="480">
</p>

### Built-in Chat

Chat directly with any loaded model from the admin panel. Supports conversation history, model switching, dark mode, reasoning model output, and image upload for VLM/OCR models.

Document attachments support PDF, DOCX, PPTX, TXT, and MD. Attachments are accepted by filename extension. If the client reports a MIME type oMLX does not recognize, such as `application/octet-stream`, the converter MIME type is inferred from the extension.

<p align="center">
  <img src="docs/images/ScreenShot_2026-03-14_104350_610.png" alt="oMLX Chat" width="720">
</p>


### Model Downloader

Search and download models from HuggingFace directly in the admin dashboard, in MLX, GGUF or all formats. Browse model cards, then pick the files to download: an MLX checkpoint keeps the files it needs, and a GGUF brings its vision projector.

<p align="center">
  <img src="docs/images/downloader_omlx.png" alt="oMLX Model Downloader" width="720">
</p>

### Integrations

Set up OpenClaw, OpenCode, Codex, Hermes Agent, Copilot, Pi, Oh My Pi, Mistral Vibe, and DeepSeek Harness directly from the admin dashboard with a single click. No manual config editing required.

<p align="center">
  <img src="docs/images/omlx_integrations.png" alt="oMLX Integrations" width="720">
</p>

`omlx launch codex` and `omlx launch codex_app` give Codex a catalog of every chat model on the server, so you switch models with `/model` or the app's model picker. `--model`, the saved Codex model, or the server default picks the starting model. This needs Codex 0.148 or newer; relaunch after you add or remove models.

`omlx launch copilot` gives Copilot CLI a catalog of every chat model on the server, so you switch models with `/model`. `--model`, the saved Copilot model, or the server default picks the starting model. The catalog goes into Copilot's `providers.json` next to your other providers, and the file is kept at `0600` because it holds the server's API key. This needs Copilot CLI 1.0.83 or newer; relaunch after you add or remove models.

Install [Mistral Vibe](https://github.com/mistralai/mistral-vibe) 2.26.0 or newer with `uv tool install mistral-vibe`, then run `omlx launch vibe` to select a local model, or `omlx launch vibe --model <model-id>`. Vibe's provider, model, API-key reference and context window are configured for that process through its `VIBE_*` environment overrides. Existing `config.toml`, `VIBE_HOME`, tool permissions and cloud configuration are preserved. Pass Vibe arguments after `--`, for example `omlx launch vibe --model <model-id> -- --resume`.

### Performance Benchmark

One-click benchmarking from the admin panel. Measures prefill (PP) and text generation (TG) tokens per second, with partial prefix cache hit testing for realistic performance numbers.

<p align="center">
  <img src="docs/images/benchmark_omlx.png" alt="oMLX Benchmark Tool" width="720">
</p>

### macOS Menubar App

Native Swift / SwiftUI menubar app (not Electron). Start, stop, and monitor the server without opening a terminal. Includes [local usage history](docs/usage-analytics.md) with per-model totals and an hourly heatmap, persistent serving stats (survives restarts), auto-restart on crash, and built-in auto-update.

<p align="center">
  <img src="docs/images/Screenshot 2026-02-10 at 00.51.54.png" alt="oMLX Menubar Stats" width="400">
</p>

### API Compatibility

Drop-in replacement for OpenAI and Anthropic APIs. Supports streaming usage stats (`stream_options.include_usage`), llama.cpp-style prefill progress (`return_progress`), Anthropic adaptive thinking, and vision inputs (images as base64 or URL, video as base64).

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat completions (streaming) |
| `POST /v1/completions` | Text completions (streaming) |
| `POST /v1/messages` | Anthropic Messages API |
| `POST /v1/embeddings` | [Text and multimodal embeddings](#multimodal-embeddings) |
| `POST /v1/rerank` | Document reranking |
| `POST /v1/systemone` | Typed decisions with decision models or chat models (TypeSafe System One) |
| `GET /v1/models` | List available models |
| `GET /v1/models/{model_id}` | Retrieve one model |
| `POST /v1/audio/transcriptions` | Speech-to-text, including speaker labels when supported |
| `POST /tokenize`, `POST /detokenize` | vLLM-compatible tokenizer API (also under `/v1`); embedding models take `prompt` only |

The admin API for settings, models, downloads, quantization, and benchmarks takes the main API key as a Bearer token and also works in headless mode. See [Admin API](docs/admin-api.md).

#### Multimodal embeddings

For multimodal batches, `POST /v1/embeddings` aims to match the [OpenRouter embeddings contract](https://github.com/OpenRouterTeam/python-sdk/blob/46295ba3e889273023095bb8bf8cfc9c5ba58688/.speakeasy/in.openapi.yaml#L53802-L53899) for `input` objects with a `content` array. Each object produces one vector, in input order. A flat list of content parts still produces a single vector. Text inputs and the existing `items` field work as before.

This example produces two vectors, one for the caption and image together and one for the video. Replace the model ID and the base64 placeholders with your local model and media.

```json
{
  "model": "embeddinggemma-2",
  "input": [
    {"content": [
      {"type": "text", "text": "A cat at the window"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    ]},
    {"content": [
      {"type": "input_video", "input_video": {"data": "data:video/mp4;base64,...", "format": "mp4"}}
    ]}
  ]
}
```

Use inline base64 data URIs for images and videos. For audio, use `input_audio` with `data` and `format` on a model with audio enabled. Each item can include at most one image, one audio clip and one video, subject to model support. oMLX joins text parts with newlines and groups media by type. It does not preserve arbitrary interleaving or support OpenRouter's `input_file`, remote media URLs or local file paths.

#### Transcription with speaker labels

Select an installed speech model that supports timed speaker attribution, such as VibeVoice-ASR or Nemotron 3.5 Transcribe. Send a multipart request with the model ID from `GET /v1/models`:

```sh
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $OMLX_API_KEY" \
  -F "file=@meeting.wav" \
  -F "model=$MODEL_ID" \
  -F "response_format=diarized_json" \
  -F "chunking_strategy=auto"
```

The response includes text, the audio duration, and one segment per speaker turn with `speaker`, `start`, `end`, and `text`. Speaker labels are local to the recording.

Streaming is not supported, and `chunking_strategy` must be `auto` or omitted; the whole file goes to the model. Models without timed speaker labels, including Nemotron checkpoints without the CTC alignment files, return HTTP 400.

### Tool Calling & Structured Output

Supports all function calling formats available in mlx-lm, JSON schema validation, and MCP tool integration. Tool calling requires the model's chat template to support the `tools` parameter. The following model families are auto-detected:

| Model Family | Format |
|---|---|
| Llama, Qwen, DeepSeek, etc. | JSON `<tool_call>` |
| Qwen3.5 Series, Raon-1 mini | XML `<function=...>` |
| Gemma | `<start_function_call>` |
| GLM (4.7, 5) | `<arg_key>/<arg_value>` XML |
| MiniMax | Namespaced `<minimax:tool_call>` |
| Mistral | `[TOOL_CALLS]` |
| IFM K2 Horizon | XML or JSON inside `<ifm\|tool_calls>`. Requires `omlx[grammar]` |
| Kimi K2 | `<\|tool_calls_section_begin\|>` |
| Longcat | `<longcat_tool_call>` |

Models not listed above may still work if their chat template accepts `tools` and their output uses a recognized `<tool_call>` XML format. For tool-enabled streaming, assistant text is emitted incrementally while known tool-call control markup is suppressed from visible content; structured tool calls are emitted after parsing the completed turn.

When tools are combined with `response_format` or `structured_outputs`, models with declared tool-call markers can make tool calls before returning the final text answer in the requested format; `tool_choice="none"` disables them. Tool arguments retain the existing parser validation. JSON format instructions stay in the leading system message across tool turns, so clients do not need to repeat the schema in their prompt. Requests without tools, models without declared markers, and Inkling 2 and Harmony models, which write tool calls as separate messages, keep their existing prompt and grammar.

A bare JSON, EBNF, or regex grammar constrains the answer from the first generated token, so `thinking_budget` is ignored. Configure a compatible `reasoning_parser` to combine constrained output with a separate, budgeted reasoning phase. Qwen4 (`qwen4_moe`) automatically uses its native `qwen4` structural tag when no parser is configured. It closes the reasoning block already opened by the chat encoder, including empty reasoning, and constrains the answer immediately after `</think>` without requiring padding newlines. `enable_thinking=false` or `reasoning_effort="off"` constrains the answer directly because the encoder prefills the closed block. Explicit parser selections take precedence.

## Models

Point `--model-dir` at a directory containing MLX-format model subdirectories. Two-level organization folders (e.g., `mlx-community/model-name/`) are also supported. GGUF files in these folders are listed one model per file and run on an [external engine](docs/Splash.md#gguf-models).

```
~/models/
├── Step-3.5-Flash-8bit/
├── Qwen3-Coder-Next-8bit/
├── gpt-oss-120b-MXFP4-Q8/
├── Qwen3.5-122B-A10B-4bit/
└── bge-m3/
```

Models are auto-detected by type. You can also download models directly from the admin dashboard.

| Type | Models |
|------|--------|
| LLM | Any model supported by [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| VLM | Qwen3.5 Series, GLM-4V, Pixtral, and other [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) models |
| OCR | DeepSeek-OCR, DOTS-OCR, GLM-OCR |
| Embedding | BERT, BGE-M3, ModernBERT, EmbeddingGemma 2, Jina Embeddings v5 omni |
| Reranker | ModernBERT, XLM-RoBERTa |
| Decision | Clef, Clef-Flash, OpenJev, Decision 3.0 (d3, d3-flash, d3-mini, d3-nano, d3-lite, d3-edge) |

## CLI Configuration

```bash
# Managed background server (macOS app or Homebrew install)
omlx start
omlx stop
omlx restart

# Start with default settings (memory guard tier = balanced, manage via admin UI)
omlx serve --model-dir ~/models

# Choose a memory guard tier at startup
omlx serve --model-dir ~/models --memory-guard safe

# Set a custom memory guard ceiling in GB
omlx serve --model-dir ~/models --memory-guard-gb 48

# Enable SSD cache for KV blocks
omlx serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache

# Set in-memory hot cache size
omlx serve --model-dir ~/models --hot-cache-max-size 20%

# Adjust max concurrent requests (default: 8)
omlx serve --model-dir ~/models --max-concurrent-requests 16

# With MCP tools
omlx serve --model-dir ~/models --mcp-config mcp.json

# HuggingFace mirror endpoint (for restricted regions)
omlx serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
omlx serve --model-dir ~/models --api-key your-secret-key
# Localhost-only: skip verification via admin panel global settings

# Network access requires authentication
omlx serve --model-dir ~/models --host 0.0.0.0 --api-key your-secret-key

# Serve the API and dashboard over HTTPS on the configured host
omlx serve --model-dir ~/models \
  --host 0.0.0.0 --api-key your-secret-key \
  --tls-port 8443 \
  --tls-cert ~/certs/chain.pem \
  --tls-key ~/certs/key.pem

# Inference and admin APIs only, without the web UI (not saved to settings)
omlx serve --model-dir ~/models --headless
```

With TLS enabled, `--host` and `--tls-port` (default `8443`) serve HTTPS, and plain HTTP on `--port` moves to `127.0.0.1` for the macOS app and other local tools. `chain.pem` starts with the server certificate, then any intermediates. The certificate must list every DNS name or IP that remote clients use, and those clients need its CA in their trust store. TLS cannot be combined with distributed inference yet.

The default SSD cache limit, `auto`, uses 50% of the sum of free disk space and existing SSD cache files, including GDN sidecars. The budget is refreshed during use and does not shrink simply because the cache grows or the server restarts. Other disk usage can change the budget. Set `--paged-ssd-cache-max-size 20GB` for a fixed limit.


Most settings can also be configured from the web admin panel at `/admin`. Settings are persisted to `~/.omlx/settings.json`, and CLI flags take precedence.
Set the main API key before changing the server host to a LAN address or `0.0.0.0`, or save both settings together. oMLX refuses to start on any non-loopback address without a main API key. "Disable all authentication" (`skip_api_key_verification`) turns off both inference and admin authentication, so it stays restricted to loopback-only binds.

For keyless inference on a network bind, turn on "Allow inference without API key" in the web admin settings or the Security screen of the macOS app. It sets `auth.allow_unauthenticated_inference`, defaults to `false`, and applies without a restart. This allows anyone who can reach the server to use inference (including stored Responses and audio), MCP tools, and web search. Management endpoints still require the main API key or an admin login.

<details>
<summary>Architecture</summary>

```
FastAPI Server (OpenAI / Anthropic API)
    │
    ├── EnginePool (multi-model, LRU eviction, TTL, manual load/unload)
    │   ├── BatchedEngine (LLMs, continuous batching)
    │   ├── VLMEngine (vision-language models)
    │   ├── EmbeddingEngine
    │   ├── RerankerEngine
    │   └── DecisionEngine
    │
    ├── ProcessMemoryEnforcer (total memory limit, TTL checks)
    │
    ├── Scheduler (FCFS, configurable concurrency)
    │   └── mlx-lm BatchGenerator
    │
    └── Cache Stack
        ├── PagedCacheManager (GPU, block-based, CoW, prefix sharing)
        ├── Hot Cache (in-memory tier, write-back)
        └── PagedSSDCacheManager (SSD cold tier, safetensors format)
```

</details>

## Development

### Build commands

| Command | What it does |
|---|---|
| `make install` | Editable install of the server and the web UI, then the native custom kernels |
| `make install-no-kernels` | The same without the kernels, for machines without full Xcode |
| `make mcp` | Add MCP (Model Context Protocol) support |
| `make dev` | Same as `make install`, with dev tools (`make dev-no-kernels` skips the kernels) |
| `make kernels` | Delete any built native custom kernels, compile them again in place, and check that each one loads |
| `make web` | Rebuild the web UI CSS and normalize the translation files |
| `make app` | Stage a runnable `oMLX.app` with freshly compiled native custom kernels |

The native custom kernels need full Xcode with the Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`).

### CLI Server

```bash
git clone https://github.com/jundot/omlx.git
cd omlx
make dev
pytest
```

### Web UI

The web admin UI lives in `apps/omlx-web/` and ships in the same package, so `make dev` installs it too. After editing its templates, JavaScript, or translations, run `make web` to rebuild the CSS and normalize the translation files.

### macOS App

The native SwiftUI app lives at `apps/omlx-mac/`. Requires Xcode 26.5+ and Python 3.11+. venvstacks is declared as a dev dependency so `make dev` (or `uv sync --dev`) brings the pinned version in. The build script also falls back to `uvx venvstacks` or `pipx run venvstacks` if you prefer a host-global tool runner.

```bash
# Stage a runnable oMLX.app (xcodebuild + venvstacks Python layers + native kernels + ad-hoc sign)
make app

# Result lands at apps/omlx-mac/build/Stage/oMLX.app
open apps/omlx-mac/build/Stage/oMLX.app

# Force a fresh venvstacks rebuild (otherwise it's cached by fingerprint)
apps/omlx-mac/Scripts/build.sh release --rebuild-donor
```

First cold build takes 10–20 minutes (venvstacks Python layer assembly). Subsequent builds reuse the cached `packaging/_export/` and finish in about 4 minutes. See [packaging/README.md](packaging/README.md) for the layer configuration and [apps/omlx-mac/](apps/omlx-mac/) for the Swift sources.

## Contributing

Contributions are welcome! See [Contributing Guide](docs/CONTRIBUTING.md) for details.

- Bug fixes and improvements
- Performance optimizations
- Documentation improvements

## License

[Apache 2.0](LICENSE)

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) - Vision-language model inference on Apple Silicon
- [vllm-mlx](https://github.com/waybarrios/vllm-mlx) - oMLX started from vllm-mlx v0.1.0 and evolved significantly with multi-model serving, tiered KV caching, VLM with full paged cache support, an admin panel, and a macOS menu bar app
- [venvstacks](https://venvstacks.lmstudio.ai) - Portable Python environment layering for the macOS app bundle
- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) - Embedding model support for Apple Silicon
- [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) - Block diffusion speculative decoding on Apple Silicon
- [MTPLX](https://github.com/youssofal/mtplx) - Lightning MTP's verify-shape Metal kernels are powered by MTPLX by Youssof Altoukhi, which also inspired the depth-k pipeline
- [mlx-serve](https://github.com/ddalcu/mlx-serve) - Qwen GDN and QSA kernels (one via its mlxfast-challenge port) and the Linux helper's expert kernels and MLX CUDA patches are adapted from its MIT-licensed code
- [TensorFold](https://github.com/ashhart/TensorFold) - The Linux helper's sparse-attention and Gated DeltaNet CUDA kernels for MiniMax M3, GLM-5.3 and Qwen3.8 Flash-Next are adapted from its Apache-2.0 kernels
- [QTIP](https://arxiv.org/abs/2406.11235) - oQh builds on QTIP's trellis quantization for LLMs by Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa
- [FITQ](https://github.com/Morrowmake/fitq) - oQh uses FITQ's trellis code types (spec by Morrowmake, CC BY 4.0), and its tile search rules and rounding are adapted from the FITQ converter (Apache-2.0) and rewritten for Metal
- [@robrrrrt](https://github.com/robrrrrt) - The shared oQh v2 expert offloader adapts the layout checks, slot cache and memory estimate from [Flint expert offload in #6404](https://github.com/jundot/omlx/pull/6404).
- [suntp/vllm-metal](https://github.com/suntp/vllm-metal) - Qwen4's packed QSA verify scoring and radix block selection kernels for batches beyond the Metal selector limit are adapted from suntp's Qwen4 work
- [Splash](https://github.com/incoai/splash) - The verify-shape linear and attention kernels and GGUF tokenizer loading are adapted from its Apache-2.0 code, and it can serve models as an external engine
- [SiliconScope](https://github.com/kennss/SiliconScope) - The menu bar statistics take their design and rendering approach from SiliconScope by Kennt Kim, which also inspired the energy-efficient re-render gating
- [m5gpu](https://github.com/beamivalice/m5gpu) - The GPU power limit writes the AGX GPU power target that m5gpu by beamivalice documented (`SetMaxGPUAbsolutePower` with `AbsoluteTarget`, and `-1000` to remove it)
- [ming-tts-serve](https://github.com/sbusso/ming-tts-serve) - Ming-3.0-tts's pipelined decode loop follows Stéphane Busso's ming-tts-serve, and its fused DiT kernels are adapted from ming-tts-serve's MIT-licensed `ming_fused.zig`
- [Wikipedia](https://www.wikipedia.org) - Parts of the built-in oQ and oQe calibration text are truncated excerpts of Wikipedia articles, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
