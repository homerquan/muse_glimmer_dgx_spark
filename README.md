# Muse Glimmer 1.5 30B on DGX Spark

This launcher follows the [vLLM Muse Glimmer 1.5 recipe for DGX
Spark](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B?variant=nvfp4&hardware=dgx_spark_gb10).
It serves Meta's NVFP4 checkpoint
([`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4))
with Muse Glimmer's dedicated reasoning and tool parsers, plus its DFlash-2
speculative decoder
([`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)).

Upgrading from the Muse Glimmer 1.0 launcher: stop and remove the old
`muse_glimmer_30b` container first — 1.5 runs under a new container name
(`muse_glimmer_15_30b`) and pulls a new base image and checkpoints on first
start. The Hugging Face cache otherwise survives unchanged.

## Quick start

Use the main launcher for start, stop, status, and logs:

```bash
cd ~/muse_glimmer

./muse_glimmer.sh start
./muse_glimmer.sh status
./muse_glimmer.sh logs
./muse_glimmer.sh stop
```

The existing `start.sh` and `stop.sh` wrappers remain available for backward
compatibility.

A normal start reuses the local runtime image snapshot. This prevents a mutable
upstream image tag from breaking an otherwise working restart. To deliberately
pull the current base image and re-snapshot it:

```bash
REBUILD_IMAGE=1 ./muse_glimmer.sh start
```

`stop` retains both downloaded checkpoints and the compiler caches. A cold
start can take several minutes because model loading, compilation, FP4 tuning,
and CUDA graph capture must finish before the API becomes ready.

Check readiness with:

```bash
./muse_glimmer.sh status
```

The server is ready only when the command reports:

```text
API status: ready
```

## API endpoint

The OpenAI-compatible API is served on port `8000`.

For requests from the DGX Spark itself:

```text
http://localhost:8000/v1
```

For requests from another computer on the current LAN:

```text
http://10.0.4.26:8000/v1
```

The served model name is:

```text
muse-glimmer-1.5-30b
```

The LAN address may change if the DGX Spark receives a different address from
DHCP. Update the examples below when necessary.

## API usage with `curl`

### 1. Set the API base URL

For local requests on the DGX Spark:

```bash
export MUSE_API_BASE="http://localhost:8000/v1"
```

For requests from another machine on the same LAN:

```bash
export MUSE_API_BASE="http://10.0.4.26:8000/v1"
```

Using an environment variable makes the remaining commands work with either
endpoint.

### 2. List served models

```bash
curl -sS "$MUSE_API_BASE/models"
```

Pretty-print the response with `jq`:

```bash
curl -sS "$MUSE_API_BASE/models" | jq
```

### 3. Check API readiness from a script

```bash
if curl -fsS "$MUSE_API_BASE/models" >/dev/null; then
  echo "Muse Glimmer API is ready"
else
  echo "Muse Glimmer API is not ready"
fi
```

### 4. Run a basic chat completion

Published request sampling is `temperature=1.0`, `top_p=0.95`, and `top_k=64`.
Do not use greedy decoding for this reasoning model.

Reasoning depth is set per request with `reasoning_effort` (`low`, `medium`,
`high`, or `xhigh`; the default is `xhigh`). Use a low value for short tasks
like this one — it replaces the 1.0-style system message
`Reasoning strength: low`.

```bash
curl -sS "$MUSE_API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [
      {
        "role": "user",
        "content": "Reply with exactly: READY"
      }
    ],
    "reasoning_effort": "low",
    "max_tokens": 128,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64
  }'
```

Expected final answer:

```text
READY
```

### 5. Print only the final answer with `jq`

```bash
curl -sS "$MUSE_API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [
      {
        "role": "user",
        "content": "Reply with exactly: READY"
      }
    ],
    "max_tokens": 128,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64
  }' | jq -r '.choices[0].message.content'
```

### 6. Send a shell variable safely as the prompt

This form uses `jq` to construct valid JSON, avoiding manual escaping when the
prompt contains quotes or multiple lines.

```bash
PROMPT='Explain in three sentences why speculative decoding can improve generation speed.'

jq -n --arg prompt "$PROMPT" '{
  model: "muse-glimmer-1.5-30b",
  messages: [
    {role: "user", content: $prompt}
  ],
  reasoning_effort: "low",
  max_tokens: 512,
  temperature: 1.0,
  top_p: 0.95,
  top_k: 64
}' | curl -sS "$MUSE_API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  --data-binary @- \
  | jq -r '.choices[0].message.content'
```

### 7. Stream a response

`curl -N` disables output buffering so Server-Sent Events are displayed as
they arrive.

```bash
curl -N -sS "$MUSE_API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [
      {
        "role": "user",
        "content": "Give me five practical uses for a local reasoning model."
      }
    ],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "stream": true
  }'
```

The raw output contains `data:` event lines and ends with `data: [DONE]`.

### 8. Save the complete JSON response

```bash
curl -sS "$MUSE_API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [
      {
        "role": "user",
        "content": "Summarize the benefits of running an LLM on a DGX Spark."
      }
    ],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64
  }' \
  -o muse-response.json

jq -r '.choices[0].message.content' muse-response.json
```

### 9. Test automatic tool calling

The model can return a tool-call request using the OpenAI-compatible function
schema. This request only asks the model to select and populate a tool; the
client is responsible for executing the function and returning its result in a
follow-up message.

```bash
curl -sS "$MUSE_API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [
      {
        "role": "user",
        "content": "What is the weather in New York City?"
      }
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get the current weather for a city.",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {
                "type": "string",
                "description": "City name, such as New York City"
              }
            },
            "required": ["city"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "max_tokens": 256,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64
  }' | jq '.choices[0].message'
```

## Required folder contents

Keep these files together in `~/muse_glimmer`:

- `muse_glimmer.sh` — primary `start|stop|status|logs` lifecycle command
- `Dockerfile` — snapshots the upstream `muse-glimmer-15` image under a local tag
- `README.md` — operating instructions
- `start.sh` and `stop.sh` — optional backward-compatible wrappers

The host also needs Docker with NVIDIA GPU container support. Model files and
compiler caches are stored outside this folder under `~/.cache/huggingface` and
the Docker-managed runtime cache, so `stop` does not delete them.

## Runtime defaults

- Base image: `vllm/vllm-openai:muse-glimmer-15` (vLLM 0.36 nightly line, CUDA 13.0)
- Runtime image: `muse-glimmer-15-vllm:official` (local snapshot of the base image)
- Target checkpoint: `meta-models/Muse-Glimmer-1.5-30B-NVFP4`
- Drafter checkpoint: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`
- Speculation method: DFlash-2 (`dflash` in vLLM)
- Speculative tokens: exactly `15`
- Maximum context: `1048576` tokens (native; only the 13 full-attention layers
  grow the KV cache across the full window)
- Tensor parallelism: `1` because the DGX Spark has one GB10 GPU
- GPU memory utilization: `0.60`, max sequences `1` — deliberately below the
  recipe's `0.7` / `64` for single-user DGX Spark stability; raise them if you
  want the recipe's concurrency headroom

The recipe lets vLLM fit the context to the memory left after the weights
(`--max-model-len auto`). To use that, or to reduce the context and KV-cache
footprint:

```bash
MAX_MODEL_LEN=auto ./muse_glimmer.sh start
MAX_MODEL_LEN=32768 ./muse_glimmer.sh start
```

For long or high-resolution videos, lift vLLM's per-request media decode cap:

```bash
VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=0 ./muse_glimmer.sh start
```

## Troubleshooting

If your DGX Spark keeps crashing, use a smaller memory limit:

```
GPU_MEMORY_UTILIZATION=0.55 \
MAX_MODEL_LEN=32768 \
MAX_NUM_SEQS=1 \
MAX_IMAGES=1 \
./muse_glimmer.sh start
```

## Upstream image (no local patch)

The 1.0 launcher patched the 1.0 image locally (`patch_vllm_muse_dflash.py`:
DFlash registry alias, assistant tensor-name mapping, sliding-window handling
for the Muse wrapper). Those fixes have since landed upstream, and DFlash-2
drafters are supported natively, so the patch file was removed for 1.5. The
`muse-glimmer-15` image carries the remaining 1.5 support from
[vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696) — quantized
embeddings and vision encoder, `use_ij_pos_encoding`, and 1.5 video — without
which the NVFP4 checkpoint does not load. `Dockerfile` now only snapshots that
image under a local tag.

Normal starts reuse the local runtime image snapshot. This is important because
the upstream `muse-glimmer-15` tag is mutable; use `REBUILD_IMAGE=1` to refresh
it deliberately.

## Reference

- [Official vLLM Muse Glimmer 1.5 recipe for DGX Spark](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B?variant=nvfp4&hardware=dgx_spark_gb10)
- [Muse Glimmer 1.5 NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
- [Muse Glimmer 1.5 getting started guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md)
