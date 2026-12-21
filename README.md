---
license: apache-2.0
tags:
- vllm
- jetson
- dgx-spark
- nvfp4
- benchmarking
- agents
- muse-glimmer
---

# Muse Glimmer 1.5 on Jetson Thor and DGX Spark

vLLM patches, a launcher and an end-to-end agent benchmark for Meta's Muse Glimmer 1.5 30B NVFP4 on 128 GB unified-memory machines. Tested on Jetson AGX Thor. The DGX Spark path is written but untested on hardware. No weights or NVIDIA binaries are bundled.

[GitHub](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark) · [Hugging Face](https://huggingface.co/pribeiro99/muse-glimmer-thor-spark) · [Raw results](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/results/agents) · [Gallery](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/gallery)

[![Muse and Qwen4 building the same 3D scene and dashboard under Pi, side by side](gallery/muse-vs-qwen4-builds.gif)](gallery/muse-vs-qwen4-builds.mp4)

*Same prompts, same harness (Pi), same Thor. Left: Muse with the Thor defaults. Right: Qwen4 35B-A3B NVFP4. Click for the full-resolution MP4.*

## Results at a glance

* **Aider Polyglot, 34 Python exercises:** Muse passed 34/34 in 13.3 min. Qwen4 passed 26/34 in 54.4 min (p = 0.008, 4.1x slower).
* **Thor defaults in agent work:** with FA4, BF16 prefill and 1,024-token chunks, Claude Code finished Polyglot in 13.5 min instead of 15.7 (1.16x, 95% CI 1.07 to 1.26, same weights) and Pi in 11.2 min. Still 34/34.
* **Mixed Marlin/CUTLASS configuration** finished 1.31x faster than Marlin alone at the same score. Batch limits differed.
* **Prefix cache:** turning it off made 3-turn builds 1.9x to 3.0x slower.
* **Memory on Thor** — The mixed MLP adds about 11 GiB over Marlin. BF16 prefill copies add another 13.96 GiB. With the current Thor settings, the long profile reserves about 51.5 GiB for weights and KV combined, compared with 38.6 GiB for the original Marlin long profile.
* **Long context on Thor** — The first 383,399-token request took 271.0 s with FA4 and 511.9 s with FA2, including the answer. Both recovered all four records. A separate 256-token follow-up ran at 27.6 and 13.2 tokens/s respectively.
* **Four concurrent sessions** ran on one Thor. In a separate Claude Code test, all 68 submissions passed across four DFlash2 draft lengths.

## Thor tuning, on by default

`./muse thor serve` now starts with three settings that measured fastest on Thor: FA4 attention, BF16 prefill copies and 1,024-token prefill chunks. Set `FA4=0`, `BF16_PREFILL=0` or `BATCH_TOKENS=2048` to opt out. Spark keeps the previous defaults until someone can measure them there.

**FlashAttention 4 is the biggest single change on Thor.** The pinned vLLM image ships FA4 and it runs on SM 11.0, but vLLM only selects it for compute capability 10.x, so Thor falls back to FA2. The launcher forces FA4 on Thor. On one 383,399-token conversation with the edited model:

| Attention | Records recovered | First request (prefill + answer) | 256-token follow-up |
|---|---:|---:|---:|
| FA2 (vLLM's choice on Thor, `FA4=0`) | 4/4 | 511.9 s | 19.34 s (13.2 tok/s) |
| Packed FA2 (`FA4=0 PACKED_DECODE=1`) | 4/4 | 503.9 s | 11.14 s (23.0 tok/s) |
| **FA4 (default)** | 4/4 | **271.0 s** | **9.27 s (27.6 tok/s)** |

FA4 uses Blackwell tensor-core instructions and groups the 16 query heads that share each KV head. One global-attention layer at 131K context prefilled a 1,024-token chunk in 18.7 ms instead of 51.7 ms, and verified 16 draft tokens in 0.66 ms instead of 4.06 ms. Outputs differed from FA2 by at most 0.0002. Four short checks (coding, retrieval, ledger, a two-turn Claude Code task) passed three times. FA4 is untested on Spark.

BF16 prefill copies reduced a 32K retrieval request from 21.3 to 17.4 seconds at 1,024-token chunks (three runs each). They cost **13.96 GiB extra** on top of the mixed MLP and slow the first concurrent burst after start. With `KERNEL=marlin` they stay off.

For long sessions on Thor: `MODEL=abl PROFILE=parallel ./muse thor serve`. `PACKED_DECODE=1` remains as an FA2 fallback and turns FA4 off. [Measurements, tradeoffs and reproduction commands](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/results/thor). Rows marked "Thor defaults" below were rerun with these settings on the edited model. The other agent rows predate them; reproducing those needs `FA4=0 BF16_PREFILL=0 BATCH_TOKENS=2048`.

## How it was measured

Each original agent timing is wall clock for a coding agent to finish a whole task: CLI start, model calls, file edits, test runs and retries. One Jetson AGX Thor 128 GB in MAXN mode served one model at a time with vLLM. The agents ran on a separate host in network-isolated containers. Settings for every run: temperature 0, a 75-call budget and 8,192 output tokens per call. Muse used low reasoning effort and Qwen4 had thinking off. Server arguments for each row are in [`results/agents/servers/`](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/results/agents/servers).

Qwen4 is Qwen4 35B-A3B NVFP4 with 3-token MTP, on the same vLLM image. Under Claude Code it used up the call budget on 8 of the first 19 exercises, so it is compared on Pi only. That partial run stays in the results folder.

## Aider Polyglot, Python

The [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark) Python set at commit `7e0611e`: 34 exercises, one session each, 600 s limit. The agent could run the tests. Grading restores the original test file and runs it offline.

| Model, kernels · harness | Passed | Total time | Median per exercise | Model calls |
|---|---:|---:|---:|---:|
| Muse edited, Thor defaults · Pi 1.10.0 | 34/34 | 11.2 min | 17.9 s | 141 |
| Muse edited, Thor defaults · Claude Code 2.1.353 | 34/34 | 13.5 min | 24.2 s | 144 |
| Muse, mixed · Pi 1.10.0 | 34/34 | 13.3 min | 21.8 s | 162 |
| Muse edited, mixed · Claude Code 2.1.353 | 34/34 | 15.7 min | 26.6 s | 143 |
| Muse, mixed · Claude Code | 34/34 | 15.8 min | 25.3 s | 144 |
| Muse, Marlin only · Claude Code | 34/34 | 20.7 min | 32.1 s | 147 |
| Qwen4 35B-A3B · Pi | 26/34 | 54.4 min | 51.6 s | 708 |

Paired over the same exercises ([stats](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/results/agents/stats.txt)):

| Comparison | Score | Time ratio (95% bootstrap CI) |
|---|---|---|
| Muse vs Qwen4, Pi | 34 vs 26, exact McNemar p = 0.008 | 4.1x (2.75 to 5.53) |
| Mixed vs Marlin only, Claude Code | 34 vs 34 | 1.31x (1.09 to 1.60), faster on 29 of 34 |
| Stock vs edited weights, Claude Code | 34 vs 34 | 0.99x (0.84 to 1.14) |
| Pi vs Claude Code, Muse mixed | 34 vs 34 | 1.19x (0.94 to 1.45) |
| Thor defaults vs mixed, edited weights, Claude Code | 34 vs 34 | 1.16x (1.07 to 1.26), faster on 25 of 34 |
| Thor defaults (edited) vs mixed (stock), Pi | 34 vs 34 | 1.18x (1.00 to 1.46), faster on 21 of 34 |

Seven Qwen4 Pi sessions ended without a final response or timed out. One left a passing solution. All 34 attempts count toward time and all final workspaces were graded.

## Multi-turn builds

Each build is three user turns in one continued session.

| Build | Muse Thor defaults · Pi | Muse Thor defaults · Claude Code | Muse · Pi | Muse · Claude Code | Muse Marlin · Claude Code | Qwen4 · Pi |
|---|---:|---:|---:|---:|---:|---:|
| 3D island in Three.js: scene, then animation and day/night, then orbit controls | 153 s | 154 s | 160 s | 258 s, turn 3 broke | 249 s | 147 s |
| Weather dashboard: page, then saved dark mode and SVG chart, then 390 px layout | 211 s | 202 s | 173 s | 261 s | 225 s | 199 s |
| Box-office app: seat holds, then confirm/cancel, then races and a report | 123 s | 110 s | 149 s | 148 s | 187 s | not run |

Each build ran once, so single-build differences of 10 to 40 s are within run-to-run spread: the Pi dashboard was slower with the Thor defaults, the Claude Code builds were all faster. Short builds without tests are close. The gap opens on tasks with tests, where Qwen4 loops. In turn 3 of the 3D build, stock Muse under Claude Code imported a Three.js helper that was not vendored, so the page fails to load. The other scenes stayed under 60 draw calls. All but one had no console errors: the Thor-defaults Claude Code scene logs a Three.js NaN bounding-sphere error from turn 2 but renders correctly. Every dashboard kept its theme across reload, drew an SVG chart and had no horizontal scroll at 390 px. Every box-office submission passed 27/27 acceptance checks and its own tests. All Muse versions failed one review probe: a hold that expires during a lock wait still sells the seat twice.

![3D island after each turn, one row per configuration](gallery/three-sheet.png)

![Weather dashboard in light and saved dark mode, one row per configuration](gallery/ui-desktop.png)

Per-turn screenshots for every session are in [`gallery/`](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/gallery).

## Why it is fast

### Mixed kernels

Muse's NVFP4 feed-forward projections run fastest on Marlin with BF16 activations for small batches and on CUTLASS with FP4 activations for large ones. The mixed kernel keeps both weight layouts and picks one by row count inside a PyTorch custom operator: Marlin up to 64 rows (decode and captured CUDA graphs), CUTLASS above that (prefill). Agents resend a long prompt on every call, so prefill speed shows up in task time. By default, attention projections and the DFlash2 assistant stay on Marlin. Tensor parallelism is unsupported.

The two configurations also differed in scheduler budget. Mixed used 2,048 tokens per step and Marlin used 4,096. This limit affects prefill chunking and temporary memory. Both allowed one request with a 409,600-token context. The 1.31x result includes both changes. To isolate the kernel choice, set `BATCH_TOKENS=2048` on both launches.

### Prefix cache

The edited model reran two 3-turn builds under Claude Code with prefix caching disabled:

| Session | Cache on | Cache off | Prompt tokens computed |
|---|---:|---:|---:|
| Box-office feature | 132 s | 401 s (3.0x) | 19,728 vs 495,648 |
| 3D scene | 246 s | 468 s (1.9x) | 26,116 vs 419,087 |

Across cache-enabled configurations, measured reuse ranged from 79% to 97% in aggregate. Individual sessions ranged from 48.2% to 97.2%. The Qwen4 Pi Polyglot figure of 87.6% covers 27 of 34 sessions. The seven failed sessions lack cache counters and account for 454 of 708 calls and 6.26M of 8.50M recorded prompt tokens.

### Speculative decoding

DFlash2 drafts 15 tokens per step. In agent sessions it accepted 32% of drafted tokens on Polyglot, 34 to 39% on the visual builds and 40 to 47% on the box-office feature: 5.8 to 8.1 tokens per verification step.

### Does a longer draft help?

I ran the edited Muse checkpoint with Claude Code on two fixed sets of Aider exercises. The first set ran one exercise at a time. Four workers shared the server for the second set. Each of the 17 exercises ran once per draft length. All 68 submitted solutions passed the restored upstream tests, with zero recorded preemptions.

| Draft tokens | Six serial exercises, summed agent time | Eleven exercises with four workers, elapsed phase time |
|---:|---:|---:|
| 4 | 252.7 s | 221.0 s |
| 7 | 222.4 s | **174.4 s** |
| 10 | 209.5 s | 197.4 s |
| 15 | **191.7 s** | 184.2 s |

Compare down each column. The four-worker time includes launching containers and waiting for counters. The serial column excludes that overhead. Fifteen remains the default. Seven had the shortest parallel run here, about 10 seconds ahead of fifteen. Output lengths and tool calls varied. On the serial set, a single exercise (dominoes) accounts for more than the gap between 15 and 10.

The [measurements and solutions](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/results/dflash) include both timing definitions. The longest individual prompt was 25,926 tokens. The 1,048,576-token limit describes the server configuration. Full-window retrieval remains untested.

## Memory

Keeping both MLP layouts costs about 11 GiB over Marlin. The additional 13.96 GiB for BF16 attention and draft-model weights applies when BF16 prefill is enabled. The old long profile also reserved 18 GiB of KV cache, which vLLM reported as 1.31M tokens for a 409,600-token window. Only Glimmer's 13 global-attention layers grow with context. The 39 sliding-window layers keep a fixed window, so 6 GiB covers one long session. The table separates historical runs from the current Thor settings.

| Configuration | Weights | KV cache | Weights + KV | Full Polyglot, Claude Code |
|---|---:|---:|---:|---:|
| Marlin, historical long | 20.6 GiB | 18 GiB | 38.6 GiB | 20.7 min |
| Mixed, historical long, BF16 off | 31.6 GiB | 18 GiB | 49.6 GiB | 15.8 min |
| Mixed, long, BF16 off | 31.6 GiB | 6 GiB | 37.6 GiB | — |
| Mixed, long, BF16 on (current Thor) | ~45.5 GiB | 6 GiB | ~51.5 GiB | — |
| Marlin, long | 20.6 GiB | 6 GiB | 26.6 GiB | — |
| Mixed, max, BF16 off | 31.6 GiB | 15 GiB | 46.6 GiB | — |
| Mixed, parallel, BF16 off | 31.6 GiB | 32 GiB | 63.6 GiB | — |
| Mixed, parallel, BF16 on (current Thor) | 45.5 GiB | 32 GiB | 77.5 GiB | — |

The long BF16 row uses the measured BF16 weight footprint plus the long KV reservation. The sums exclude activations, graph buffers and runtime overhead. A dash means no full 34-exercise run with that reservation.

Both new mixed profiles started and answered short requests on Thor. vLLM reports 436,629 cache tokens for 6 GiB and 1,160,826 for 15 GiB. Use `KERNEL=marlin` when memory is tight.

A [CPU test of vLLM’s block allocator](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/benchmarks/cache_capacity.py) reconstructed the logged layout and advanced a single synthetic request in 2,048-token chunks. At 409,600 tokens the minimum free pool was 121 of 1,890 blocks. At 1,048,576 tokens it was 461 of 4,726. Both released all blocks. This tests allocation only. It measures neither GPU peak memory nor retrieval quality. Run the test from the repository root on the prepared ARM64 host.

```bash
source runtime.env
docker run -i --rm --network none --runtime nvidia -e NVIDIA_DISABLE_REQUIRE=1 \
  -e CUDA_VISIBLE_DEVICES='' -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_LOGGING_LEVEL=ERROR --entrypoint python3 "$image" - < benchmarks/cache_capacity.py
```

## Install

Use a single Linux ARM64 GPU host with Docker, NVIDIA Container Toolkit, Python 3.11+, Bash, curl, patch, tar and unzip. Commands assume your user can run Docker. Allow space for the container, about 20 GB for one target plus its assistant, and another 3.84 GB for long mode. Run on an idle GPU. Use a checkout path without spaces or colons.

* **Thor** uses JetPack 7.1, driver 580 and the host CUDA 13.0 toolkit. The pinned container has CUDA 13.2. Its PTX failed on this host, so the installer verifies and mounts three extensions from an official ARM64 CUDA 13.0 vLLM wheel. This mixed build is specific to this recipe. Keep the digest pinned.
* **DGX Spark** uses a separate SM 12.1 path with Docker GPU passthrough and the native CUDA 13.2 image libraries. Use a compatible driver. The Spark commands have been tested for argument construction only. No Spark hardware was available. Start with the short profile. The 409,600-token profile targets machines with 128 GB of unified memory.

```bash
git clone https://github.com/pauloacribeiro92/muse-glimmer-thor-spark.git
cd muse-glimmer-thor-spark
export DEVICE=thor    # set to spark on a GB10
./prepare.sh "$DEVICE"
python3 fetch.py
./muse "$DEVICE" verify
./muse "$DEVICE" serve
```

The server listens on loopback port 18003 in the foreground. Keep it private. In another terminal run `python3 benchmarks/smoke.py` to check a native Messages tool call and its follow-up. Use `docker stop muse15-thor` or `docker stop muse15-spark` before changing profiles. To use another port, set `PORT` for both the launcher and the smoke test.

The default is [Meta's NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and its [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant). For the [community edit by Bzzimmy](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) (rows marked *edited*), replace the fetch command with `python3 fetch.py --abl` and set `export MODEL=abl` before running the launcher. This changes model behavior. Review the model card before use. Each download is pinned and hash checked.

### Profiles

| Command | Context | KV cache | Notes |
|---|---:|---:|---|
| `./muse "$DEVICE" serve` | 32,768 | 2 GiB | text only, 2 parallel requests |
| `PROFILE=long ./muse "$DEVICE" serve` | 409,600 | 6 GiB | text and one image |
| `PROFILE=max ./muse "$DEVICE" serve` | 1,048,576 | 15 GiB | starts and answers on Thor, no long-context quality run yet |
| `PROFILE=parallel ./muse "$DEVICE" serve` | 1,048,576 per request | 32 GiB shared | up to 4 active sequences |

For the four-worker run on Thor, select `MODEL=abl PROFILE=parallel DRAFT_TOKENS=15 ./muse thor serve` after fetching and preparing the edited weights. The 32 GiB pool holds about 2.48M cache tokens in total on this configuration. Four simultaneous requests share it. Four full 1M contexts exceed its capacity and can trigger preemption and recomputation. Set `DRAFT_TOKENS` to 4, 7, 10 or 15. The CUDA graph limit scales with slots and draft length.

Run `./muse "$DEVICE" vision` once before the long, max or parallel profile. The CPU conversion expands only the shared vision shard into a separate BF16 overlay for this vLLM loader. Original files stay intact. The shorter profile is text only. If the runtime reports insufficient free CUDA memory, release other GPU workloads first. The launcher does not clear host caches.

### Spark verification and tuning

The mixed Spark launcher checks both native operators on real checkpoint tensors before starting the server. It stops on a device mismatch, unsupported kernel or numerical mismatch. All 20 dispatch comparisons passed on Thor. The comparison target is the selected backend at each size. Marlin and CUTLASS can produce different answers.

```bash
set -o pipefail
./muse "$DEVICE" profile | tee timings.txt
python3 benchmarks/check.py < timings.txt
MARLIN_MAX_ROWS=32 ./muse "$DEVICE" verify
MARLIN_MAX_ROWS=32 ./muse "$DEVICE" serve
```

The helper scores five candidate cutoffs with equal weight per shape and input size. The fresh Thor microbenchmark slightly favored 32. The published serving results used 64. Measure your own prompts before changing that default. If CUTLASS is unavailable, try `KERNEL=marlin ./muse "$DEVICE" serve`. The Marlin path skips the mixed-kernel check and still needs a working Marlin implementation.

### Claude Code

The server exposes the Anthropic Messages interface. With a separately installed Claude Code CLI, run this from the project you want to edit. It uses a dedicated configuration directory. Review permission prompts as usual. The placeholder credential is only for the local endpoint.

```bash
model=muse-glimmer-1.5-30b-nvfp4  # for the edit use muse-glimmer-1.5-30b-abl-nvfp4
CLAUDE_CONFIG_DIR="$HOME/.claude-muse" \
ANTHROPIC_BASE_URL=http://127.0.0.1:18003 ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_DEFAULT_HAIKU_MODEL="$model" ANTHROPIC_DEFAULT_SONNET_MODEL="$model" \
ANTHROPIC_DEFAULT_OPUS_MODEL="$model" CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 ENABLE_TOOL_SEARCH=false \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192 \
CLAUDE_CODE_EXTRA_BODY='{"temperature":0,"chat_template_kwargs":{"reasoning_effort":"low"}}' \
MAX_THINKING_TOKENS=0 claude --strict-mcp-config --model "$model"
```

For long mode change the client window to 409600 (1048576 for max or parallel) and allow a long first response, for example `API_TIMEOUT_MS=1800000`. This example runs the CLI on the host. The server provides no authentication or sandbox for client-side tools.

## Reproduce

`python3 -m unittest discover -s tests -v` checks launcher arguments and that the Polyglot table above matches `results/agents/polyglot.csv`. No GPU needed.

See the [agent benchmark instructions](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/agentbench/README.md) for a clean setup, offline regrading and matched runs. The runner connects to a server you start separately. It runs Pi or Claude Code in a network-isolated Docker container, relays requests over a socket and records wall time and vLLM counters. Both harnesses use Chat Completions during the benchmark. Claude Code goes through the included protocol adapter.

For the original comparison, per-session data, final code and full transcripts (`transcripts.tar.xz`) are in `results/agents/`. Earlier single-request measurements are in `results/`, with their scripts in `benchmarks/`.

## Limits

The original agent benchmark used one machine and one run per configuration at temperature 0. DGX Spark commands are tested for argument construction only. The longest new retrieval test used 383,399 tokens on the parallel profile. Retrieval at the 1M limit is untested.

## Credits and scope

Exercise stubs, tests and instructions come from [Exercism Python](https://github.com/exercism/python) and [problem specifications](https://github.com/exercism/problem-specifications) via Aider Polyglot. The original MIT notices are in [licenses](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/licenses).

The embedding patch passes the quantization configuration and module path on the pinned image. See the [upstream Muse changes](https://github.com/vllm-project/vllm/pull/75696) and [vLLM recipe](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B). The row-based dispatcher is an experimental overlay specific to these two projection shapes. The project includes AI-assisted code and documentation. See [Apache 2.0](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/LICENSE) and [NOTICE](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/NOTICE).
