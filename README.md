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

**Tested on Jetson AGX Thor. Experimental on DGX Spark.** vLLM patches, a launcher and an end-to-end agent benchmark for Meta's Muse Glimmer 1.5 30B NVFP4 on 128 GB unified-memory machines. The weights download from their publishers. No weights or NVIDIA binaries are bundled.

[GitHub source](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark) · [Hugging Face mirror](https://huggingface.co/pribeiro99/muse-glimmer-thor-spark) · [Agent results](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/results/agents) · [Gallery and video](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/gallery)

Every number below is wall-clock time for a coding agent to finish a whole task: CLI start, model calls, file edits, test runs and retries. One Jetson AGX Thor 128 GB in MAXN mode served one model at a time. The agents ran on a separate host in network-isolated containers. All runs used temperature 0, a 75-call budget and 8,192 output tokens per call. Muse used low reasoning effort and Qwen4 had thinking off.

## Aider Polyglot, Python, 34 exercises

The [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark) Python set, commit `7e0611e`. One session per exercise, 600 s limit. The agent could run the tests. Grading restores the original test file and runs it offline.

| Model, kernels · harness | Passed | Total time | Median per exercise | Model calls |
|---|---:|---:|---:|---:|
| Muse, mixed · Pi 1.10.0 | 34/34 | 13.3 min | 21.8 s | 162 |
| Muse edited, mixed · Claude Code 2.1.353 | 34/34 | 15.7 min | 26.6 s | 143 |
| Muse, mixed · Claude Code | 34/34 | 15.8 min | 25.3 s | 144 |
| Muse, Marlin only · Claude Code | 34/34 | 20.7 min | 32.1 s | 147 |
| Qwen4 35B-A3B · Pi | 26/34 | 54.4 min | 51.6 s | 708 |

Paired over the same 34 exercises ([stats](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/results/agents/stats.txt)):

* **Muse vs Qwen4 on Pi:** 34 vs 26 passed (exact McNemar p = 0.008). Qwen4 took 4.1x as long (95% bootstrap CI 2.75 to 5.53). Seven of its sessions hit the call budget or the time limit.
* **Mixed vs Marlin-only kernels:** same score, 1.31x faster (CI 1.09 to 1.60), faster on 29 of 34 exercises.
* **Stock vs edited weights** and **Pi vs Claude Code:** no significant difference.

Qwen4 is the [Huihui abliterated NVFP4](https://huggingface.co/huihui-ai) build of Qwen4 35B-A3B with 3-token MTP, on the same vLLM image. It is not the stock Qwen release. Under Claude Code it exhausted the call budget on 8 of the first 19 exercises, so that run was stopped and is excluded from the comparison. Its data stays in the results folder.

## Kernels and memory

Muse's calibrated NVFP4 feed-forward projections run fastest on Marlin with BF16 activations for small batches and on CUTLASS with FP4 activations for large ones. The mixed kernel keeps both weight layouts and picks one by row count inside a PyTorch custom operator: Marlin up to 64 rows, which covers decode and captured CUDA graphs, CUTLASS above that. Attention and the DFlash2 assistant stay on Marlin. Tensor parallelism is unsupported.

Keeping both layouts costs about 11 GiB. The previous long profile also reserved 18 GiB of KV cache, which vLLM reports as 1.31M tokens for a 409,600-token window. Right-sizing that pays for the second layout:

| Long profile, 409,600 tokens | Weights loaded | KV cache | Total | Polyglot, Claude Code |
|---|---:|---:|---:|---:|
| Marlin only, old 18 GiB KV | 20.6 GiB | 18 GiB | 38.6 GiB | 20.7 min |
| **Mixed, 6 GiB KV (default)** | 31.6 GiB | 6 GiB | 37.6 GiB | 15.8 min |
| Marlin only, 6 GiB KV | 20.6 GiB | 6 GiB | 26.6 GiB | 20.7 min |

Use `KERNEL=marlin` when memory is tight. The benchmark ran with 18 GiB of KV. Only the reservation changed afterwards.

## Prefix cache and speculative decoding

The edited model reran two 3-turn builds under Claude Code with prefix caching disabled:

| Session | Cache on | Cache off | Prompt tokens computed |
|---|---:|---:|---:|
| Box-office feature | 132 s | 401 s (3.0x) | 19,728 vs 495,648 |
| 3D scene | 246 s | 468 s (1.9x) | 26,116 vs 419,087 |

Agents resend their whole history on every call, so cache reuse sat between 79% and 97% across all sessions.

DFlash2 drafts 15 tokens per step. In these agent sessions 32% of drafted tokens were accepted on Polyglot, 34 to 39% on the visual builds and 40 to 47% on the box-office feature: 5.8 to 8.1 tokens per verification step.

## Multi-turn builds

Each build is three user turns in one continued session. Screenshots and auto-checks are in the [gallery](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/gallery).

| Build | Muse · Pi | Muse · Claude Code | Muse, Marlin · Claude Code | Qwen4 · Pi |
|---|---:|---:|---:|---:|
| 3D island in Three.js: scene, then animation and day/night, then orbit controls | 160 s | 258 s, turn 3 broke | 249 s | 147 s |
| Weather dashboard: page, then saved dark mode and SVG chart, then 390 px layout | 173 s | 261 s | 225 s | 199 s |
| Box-office app: seat holds, then confirm/cancel, then races and a report | 149 s | 148 s | 187 s | not run |

All dashboards passed the automatic checks: theme toggle saved across reload, SVG chart present, no horizontal scroll at 390 px. In turn 3 of the 3D build, stock Muse under Claude Code imported a Three.js helper that was not vendored, so the page fails to load. The other scenes stayed under 60 draw calls with no console errors. Every box-office submission passed 27/27 acceptance checks and its own tests. All Muse versions failed the same review probe: a hold that expires during a lock wait still sells the seat twice.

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

### Long context and one image

```bash
./muse "$DEVICE" vision
PROFILE=long ./muse "$DEVICE" serve   # 409,600 tokens, 6 GiB KV cache
PROFILE=max ./muse "$DEVICE" serve    # 1,048,576 tokens, 15 GiB KV cache
```

Only Glimmer's 13 global-attention layers grow their KV cache with context. The 39 sliding-window layers keep a fixed window. vLLM reports 436,629 cache tokens for 6 GiB and 1,160,826 for 15 GiB on Thor. The `max` profile starts and answers on Thor. It has no long-context quality run yet.

The CPU conversion expands only the shared vision shard into a separate BF16 overlay for this vLLM loader. Original files stay intact. The shorter profile is text only. If the runtime reports insufficient free CUDA memory, release other GPU workloads first. The launcher does not clear host caches.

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

For long mode change the client window to 409600 and allow a long first response, for example `API_TIMEOUT_MS=1800000`. This example runs the CLI on the host. The server provides no authentication or sandbox for client-side tools.

## Reproduction

`python3 -m unittest discover -s tests -v` checks launcher arguments and that this README matches the committed results. No GPU needed.

The agent benchmark (the "harness") is in `agentbench/`. `make_polyglot.py` builds the 34 suites from a polyglot-benchmark checkout. `orchestrate.sh` switches the GPU host between configurations over SSH (`THOR=user@host`) and runs each session with `run.py`, which starts the harness in a network-isolated container and relays its model calls through a socket while recording timing and vLLM counters. `grade_polyglot.py`, `grade.sh`, `render_visual.mjs` and `stats.py` produce the grades, screenshots, render checks and paired statistics. Per-session data, final code and full transcripts (`transcripts.tar.xz`) are in `results/agents/`. Server arguments for each configuration are in `results/agents/servers/`.

Earlier single-request measurements (time to first token, decode rate, the 6,356-token ledger prompt, and Pi tool calls at 261K and 408K tokens) remain in `results/` with the scripts in `benchmarks/`.

## Credits and scope

The embedding patch passes the quantization configuration and module path on the pinned image. See the [upstream Muse changes](https://github.com/vllm-project/vllm/pull/75696) and [vLLM recipe](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B). The row-based dispatcher is an experimental overlay specific to these two projection shapes. The project includes AI-assisted code and documentation. See [Apache 2.0](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/LICENSE) and [NOTICE](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/NOTICE).
