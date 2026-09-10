# Muse Glimmer 30B on DGX Spark

This launcher follows the verified vLLM DGX Spark recipe. It serves the
ModelOpt NVFP4 W4A4 checkpoint with Muse Glimmer's dedicated reasoning/tool
parsers and its DFlash speculative decoder.

Use the main launcher for start, stop, and status:

```bash
cd ~/muse_glimmer
./muse_glimmer.sh start
./muse_glimmer.sh stop
./muse_glimmer.sh status
```

Normal starts reuse the tested local runtime image. This prevents a mutable
upstream image tag from breaking an otherwise working restart. To deliberately
pull the current base image and rebuild the compatibility layer:

```bash
REBUILD_IMAGE=1 ./muse_glimmer.sh start
```

`stop` retains both downloaded checkpoints. To follow startup and server logs:

```bash
./muse_glimmer.sh logs
```

The existing `start.sh` and `stop.sh` wrappers remain available for backward
compatibility.

The OpenAI-compatible API is served on port 8000:

```bash
curl http://localhost:8000/v1/models
```

From another machine on the current LAN, use:

```text
http://10.0.4.26:8000/v1
```

The served model name is `muse-glimmer-30b`. `status` reports `API status:
ready` only after model loading, compilation, FP4 tuning, and CUDA graph capture
are complete. A cold start can take several minutes.

## Required folder contents

Keep these files together in `~/muse_glimmer`:

- `muse_glimmer.sh` — primary `start|stop|status` lifecycle command
- `Dockerfile` — builds the local compatibility runtime
- `patch_vllm_muse_dflash.py` — version-aware Muse/DFlash compatibility patch
- `README.md` — operating instructions
- `start.sh` and `stop.sh` — optional backward-compatible wrappers

The host also needs Docker with NVIDIA GPU container support. Model files and
compiler caches are stored outside this folder under
`~/.cache/huggingface` and the Docker-managed runtime cache, so `stop` does not
delete them.

Defaults:

- Base image: `vllm/vllm-openai:muse-glimmer` (vLLM 0.27 development image)
- Runtime image: `muse-glimmer-vllm:official-dflash-fix`
- Target: `Inferact/Muse-Glimmer-30B-NVFP4-W4A4`
- Drafter: `meta-models/Muse-Glimmer-30B-assistant`
- Speculation: DFlash, exactly 15 speculative tokens
- Context: 131072 tokens
- Tensor parallelism: 1 (the DGX Spark has one GB10 GPU)

To reduce the context/KV-cache footprint:

```bash
MAX_MODEL_LEN=32768 ./muse_glimmer.sh start
```

Published request sampling is `temperature=1.0`, `top_p=0.95`, and `top_k=64`.
Do not use greedy decoding for this reasoning model.

## Troubleshotting

If your DGX spark keeps crashing, using smaller memory limit

```
GPU_MEMORY_UTILIZATION=0.55 \
MAX_MODEL_LEN=32768 \
MAX_NUM_SEQS=1 \
MAX_IMAGES=1 \
./muse_glimmer.sh start
```

## Compatibility layer

The launcher builds a narrow compatibility layer over the official image; it
does not replace the official Muse or DFlash implementation. The patch is
version-aware: it recognizes fixes already present in newer base images and
only adds missing compatibility behavior.

The layer preserves the assistant checkpoint's published
`sliding_window: 2048`, maps its two residual-adapter tensor names to the names
expected by the generic DFlash loader, and supports both older and newer vLLM
Muse wrapper/registry layouts. Normal starts reuse the tested local runtime
image. This is important because the upstream `muse-glimmer` tag is mutable.

Recipe: <https://recipes.vllm.ai/meta-models/Muse-Glimmer-30B?variant=nvfp4&hardware=dgx_spark_gb10>
