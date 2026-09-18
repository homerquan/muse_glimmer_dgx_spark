# Muse Glimmer 30B on DGX Spark

This launcher follows the verified vLLM DGX Spark recipe. It serves the
ModelOpt NVFP4 W4A4 checkpoint with Muse Glimmer's dedicated reasoning and tool
parsers, plus its DFlash speculative decoder.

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

A normal start reuses the tested local runtime image. This prevents a mutable
upstream image tag from breaking an otherwise working restart. To deliberately
pull the current base image and rebuild the compatibility layer:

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
muse-glimmer-30b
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

```bash
curl -sS "$MUSE_API_BASE/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-30b",
    "messages": [
      {
        "role": "system",
        "content": "Reasoning strength: low"
      },
      {
        "role": "user",
        "content": "Reply with exactly: READY"
      }
    ],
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
    "model": "muse-glimmer-30b",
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
  model: "muse-glimmer-30b",
  messages: [
    {role: "system", content: "Reasoning strength: low"},
    {role: "user", content: $prompt}
  ],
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
    "model": "muse-glimmer-30b",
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
    "model": "muse-glimmer-30b",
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
    "model": "muse-glimmer-30b",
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
- `Dockerfile` — builds the local compatibility runtime
- `patch_vllm_muse_dflash.py` — version-aware Muse/DFlash compatibility patch
- `README.md` — operating instructions
- `start.sh` and `stop.sh` — optional backward-compatible wrappers

The host also needs Docker with NVIDIA GPU container support. Model files and
compiler caches are stored outside this folder under `~/.cache/huggingface` and
the Docker-managed runtime cache, so `stop` does not delete them.

## Runtime defaults

- Base image: `vllm/vllm-openai:muse-glimmer` (vLLM 0.27 development image)
- Runtime image: `muse-glimmer-vllm:official-dflash-fix`
- Target checkpoint: `Inferact/Muse-Glimmer-30B-NVFP4-W4A4`
- Drafter checkpoint: `meta-models/Muse-Glimmer-30B-assistant`
- Speculation method: DFlash
- Speculative tokens: exactly `15`
- Maximum context: `131072` tokens
- Tensor parallelism: `1` because the DGX Spark has one GB10 GPU

To reduce the context and KV-cache footprint:

```bash
MAX_MODEL_LEN=32768 ./muse_glimmer.sh start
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

## Compatibility layer

The launcher builds a narrow compatibility layer over the official image; it
does not replace the official Muse or DFlash implementation. The patch is
version-aware: it recognizes fixes already present in newer base images and
only adds missing compatibility behavior.

The layer:

- preserves the assistant checkpoint's published `sliding_window: 2048`;
- maps its two residual-adapter tensor names to the names expected by the
  generic DFlash loader; and
- supports both older and newer vLLM Muse wrapper and registry layouts.

Normal starts reuse the tested local runtime image. This is important because
the upstream `muse-glimmer` tag is mutable.

## Reference

- [Official vLLM Muse Glimmer recipe for DGX Spark](https://recipes.vllm.ai/meta-models/Muse-Glimmer-30B?variant=nvfp4&hardware=dgx_spark_gb10)
