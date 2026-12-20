---
license: apache-2.0
tags:
- vllm
- jetson
- dgx-spark
- nvfp4
- benchmarking
- muse-glimmer
---

# Muse Glimmer 1.5 on Jetson Thor and DGX Spark

**Tested on Jetson AGX Thor. Experimental on DGX Spark.** This repository contains vLLM patches, a launcher and reproducible measurements. It downloads the original weights directly from their publishers. No model weights or NVIDIA binaries are bundled.

[GitHub source](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark) · [Hugging Face mirror](https://huggingface.co/pribeiro99/muse-glimmer-thor-spark) · [Raw measurements](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/tree/main/results)

On one Thor, a 6,356-token input reached its first output token in **3.43 s with mixed kernels versus 9.07 s with Marlin**. In that single trial Marlin returned the correct final ledger entry and the mixed path named the wrong station. The mixed path also used about **11 GiB more memory**. Choose it for prompt latency when memory permits, and check accuracy on your own long prompts. Try Marlin first for short coding tasks or tight memory budgets.

## What changes

Muse uses calibrated NVFP4 feed-forward projections. Small matrix multiplications favor Marlin with BF16 activations on our Thor. Large ones favor CUTLASS with FP4 activations. We keep both weight layouts for these projections and select the kernel inside a PyTorch custom operator. In the benchmark configuration Marlin handles up to 64 token rows, including captured decode graphs. CUTLASS handles larger inputs. Attention and the DFlash2 assistant keep their original Marlin path. Tensor parallelism is unsupported.

The [measured kernel timings](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/results/linear.txt) explain why. On the first fused gate/up projection, 16 rows took 0.651 ms with Marlin and 0.933 ms with CUTLASS. At 2,048 rows the same operations took 26.990 ms and 2.602 ms. Those are individual operations. End-to-end results follow.

## Measurements on Thor

One 128 GB Jetson AGX Thor in MAXN mode, edited NVFP4 checkpoint, greedy direct answers, DFlash2 with 15 draft tokens. The short profile has 32,768 tokens, two slots and a 2 GiB KV cache. The scheduler limits were 4,096 batched tokens for Marlin and 2,048 for mixed. These are profile comparisons. The kernels change activation precision and can change the answer.

| Measurement | Marlin | Mixed |
|---|---:|---:|
| Prose time to first token, median of three prompts | 398 ms | 159 ms |
| Prose throughput, wall tokens/s | 30.06 | 31.73 |
| Python throughput, wall tokens/s | 80.42 | 75.21 |
| Ledger time to first token | 9.070 s | 3.429 s |
| Ledger correct | Yes | No (wrong station) |
| vLLM model load memory | 16.84 GiB | 27.81 GiB |

The Python sample was one truncated 512-token generation. The ledger was a single request per profile. A separate mixed-kernel test retrieved five numbered rows correctly, with a cold time of 3.399 s and a median of 0.229 s on four follow-ups. Template rendering is outside the direct-answer timer. See `results/timing.csv` and `results/runs/` for the prompts, responses and timing samples.

The **long profile** has one slot, 18 GiB of BF16 KV cache and a 409,600-token budget including tool definitions and output. A separate Pi test asked for exact values scattered through synthetic records, issued a local tool receipt and checked the next reply. It ran 256K first with prefix caching enabled. These are single retrieval trials.

| Input | Correct arguments | First turn | Receipt turn |
|---|---:|---:|---:|
| 261,045 tokens | 3/3 | 310.25 s | 2.38 s |
| 408,500 tokens | 4/4 | 632.19 s | 3.22 s |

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

The default is [Meta's NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and its [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant). For the [community edit by Bzzimmy](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) used in the tables, replace the fetch command with `python3 fetch.py --abl` and set `export MODEL=abl` before running the launcher. This changes model behavior. Review the model card before use. Each download is pinned and hash checked.

### Long context and one image

```bash
./muse "$DEVICE" vision
PROFILE=long ./muse "$DEVICE" serve
```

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

Run `python3 -m unittest discover -s tests -v` without a GPU. This checks command construction and recomputes the summary from raw measurements. For the short benchmark use the edited model on the default port. Start a fresh server per profile. From `benchmarks/` with Python requests installed, run the matching command.

```bash
python3 bench.py muse-abl-answer-long-marlin  # KERNEL=marlin
python3 bench.py muse-abl-answer-long-dual    # KERNEL=dual
python3 bench.py muse-abl-answer-reuse-dual   # mixed server, document reuse
python3 summarize.py
```

Here `long` in a run label means 512 output tokens. Run labels select prompt formatting and output paths. The server selects the actual kernel. For the Pi test, start the long server, then run `npm install --ignore-scripts` in `benchmarks/` with Node 22+ and run `node agent.mjs abl` or `node agent.mjs stock`. Use a new label beginning with the corresponding variant for repeat trials.

## Credits and scope

The embedding patch passes the quantization configuration and module path on the pinned image. See the [upstream Muse changes](https://github.com/vllm-project/vllm/pull/75696) and [vLLM recipe](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B). The row-based dispatcher is an experimental overlay specific to these two projection shapes. The project includes AI-assisted code and documentation. See [Apache 2.0](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/LICENSE) and [NOTICE](https://github.com/pauloacribeiro92/muse-glimmer-thor-spark/blob/main/NOTICE).
