#!/usr/bin/env bash
set -euo pipefail

# Muse Glimmer 1.5 30B on NVIDIA DGX Spark / GB10.
# Defaults follow the vLLM recipe for the NVFP4 checkpoint and the model's
# DFlash-2 speculative decoder:
#   https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B?variant=nvfp4&hardware=dgx_spark_gb10
# The muse-glimmer-15 image carries the 1.5 engine support (vLLM PR #75696:
# quantized embeddings/vision encoder, ij position encoding, video), so no
# local compatibility patch is applied on top of it any more.
#
# Usage:
#   muse_glimmer.sh start|stop|status

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-muse_glimmer_15_30b}"
BASE_IMAGE="${BASE_IMAGE:-vllm/vllm-openai:muse-glimmer-15}"
IMAGE="${IMAGE:-muse-glimmer-15-vllm:official}"

MODEL="${MODEL:-meta-models/Muse-Glimmer-1.5-30B-NVFP4}"
DRAFT_MODEL="${DRAFT_MODEL:-meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-muse-glimmer-1.5-30b}"

HOST_PORT="${HOST_PORT:-8000}"
CONTAINER_PORT="${CONTAINER_PORT:-8000}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"

# The model supports 1048576 tokens (1M). Only the 13 full-attention layers
# keep a KV cache for the whole context, so the full window fits alongside the
# weights on GB10. Set MAX_MODEL_LEN=auto to let vLLM fit the context to the
# memory left after the weights (the vLLM recipe default), or a smaller value
# such as 131072 for a lighter KV-cache footprint.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.60}"
# The DGX Spark recipe passes no KV override, so vLLM uses the checkpoint's
# default (bf16 KV). 1.5 also offers a trained 4-bit KV cache
# (KV_CACHE_DTYPE=nvfp4_swa_fp8, needs flashinfer-cubin); TurboQuant rejects
# sliding window, so it needs KV_CACHE_DTYPE_SKIP_LAYERS=sliding_window.
# Use KV_CACHE_DTYPE=auto (omit flag), fp8, fp8_e4m3, turboquant_4bit_nc, etc.
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
KV_CACHE_DTYPE_SKIP_LAYERS="${KV_CACHE_DTYPE_SKIP_LAYERS:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_IMAGES="${MAX_IMAGES:-4}"
if [[ -z "${SPECULATIVE_CONFIG:-}" ]]; then
    SPECULATIVE_CONFIG="{\"method\":\"dflash\",\"model\":\"${DRAFT_MODEL}\",\"num_speculative_tokens\":15}"
fi

require_docker() {
    if ! command -v docker >/dev/null 2>&1; then
        echo "Error: docker is not installed or is not in PATH." >&2
        exit 1
    fi
    if [[ ! -f "$SCRIPT_DIR/Dockerfile" ]]; then
        echo "Error: Dockerfile is missing from $SCRIPT_DIR." >&2
        exit 1
    fi
    mkdir -p "$HF_CACHE_DIR"
}

build_image() {
    if docker image inspect "$IMAGE" >/dev/null 2>&1 \
        && [[ "${REBUILD_IMAGE:-0}" != "1" ]]; then
        echo "Using existing Muse Glimmer 1.5 runtime image: $IMAGE"
        echo "Set REBUILD_IMAGE=1 to pull the base image and rebuild it."
        return
    fi

    echo "Pulling Muse Glimmer 1.5 base image: $BASE_IMAGE"
    docker pull "$BASE_IMAGE"
    echo "Snapshotting it as the local runtime image: $IMAGE"
    docker build \
        --build-arg "BASE_IMAGE=$BASE_IMAGE" \
        --tag "$IMAGE" \
        "$SCRIPT_DIR"
}

container_exists() {
    docker ps -aq --filter "name=^/${CONTAINER_NAME}$" | grep -q .
}

container_running() {
    docker ps -q --filter "name=^/${CONTAINER_NAME}$" | grep -q .
}

start_container() {
    require_docker

    if container_running; then
        echo "Container '$CONTAINER_NAME' is already running."
        echo "API: http://localhost:${HOST_PORT}/v1"
        return
    fi

    # Recreate stopped containers so environment overrides and launch options
    # always take effect. The Hugging Face cache remains mounted on the host.
    if container_exists; then
        echo "Removing stopped container '$CONTAINER_NAME'..."
        docker rm "$CONTAINER_NAME" >/dev/null
    fi

    build_image

    echo "Starting Muse Glimmer 1.5 30B (NVFP4 + DFlash-2)..."
    echo "Target: $MODEL"
    echo "Drafter: $DRAFT_MODEL"
    echo "API:     http://localhost:${HOST_PORT}/v1"
    echo "The first start downloads both checkpoints into $HF_CACHE_DIR."

    docker_args=(
        --detach
        --name "$CONTAINER_NAME"
        --gpus all
        --ipc=host
        --ulimit memlock=-1
        --ulimit stack=67108864
        --volume "$HF_CACHE_DIR:/root/.cache/huggingface"
        --publish "${HOST_PORT}:${CONTAINER_PORT}"
    )

    # Only pass --kv-cache-dtype when explicitly set (fp8, turboquant_4bit_nc...).
    # "auto" (or empty) omits the flag so vLLM uses bf16 KV per the recipe.
    kv_cache_args=()
    normalized_kv_dtype="$(echo "${KV_CACHE_DTYPE:-auto}" | tr '[:upper:]' '[:lower:]')"
    if [[ -n "$normalized_kv_dtype" && "$normalized_kv_dtype" != "auto" ]]; then
        kv_cache_args=(--kv-cache-dtype "$KV_CACHE_DTYPE")
    fi
    if [[ -n "${KV_CACHE_DTYPE_SKIP_LAYERS:-}" ]]; then
        # Space-separated list, e.g. "sliding_window" or "0 1 23".
        # shellcheck disable=SC2206
        kv_cache_args+=(--kv-cache-dtype-skip-layers $KV_CACHE_DTYPE_SKIP_LAYERS)
    fi
    # SPECULATIVE_CONFIG=none|off|disabled omits --speculative-config.
    # Needed because DFlash-2 requires non-causal attention, which TurboQuant
    # does not support.
    spec_args=()
    normalized_spec="$(echo "${SPECULATIVE_CONFIG:-}" | tr '[:upper:]' '[:lower:]')"
    if [[ -n "$normalized_spec" && "$normalized_spec" != "none" && "$normalized_spec" != "off" && "$normalized_spec" != "disabled" ]]; then
        spec_args=(--speculative-config "$SPECULATIVE_CONFIG")
    fi

    if [[ -n "${HF_TOKEN:-}" ]]; then
        docker_args+=(--env "HF_TOKEN=$HF_TOKEN")
    fi
    # Lift vLLM's per-request media decode cap for long/high-resolution
    # videos (recipe known issue). Unset keeps vLLM's default cap.
    if [[ -n "${VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES:-}" ]]; then
        docker_args+=(--env "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=$VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES")
    fi

    docker run "${docker_args[@]}" "$IMAGE" \
        "$MODEL" \
        --served-model-name "$SERVED_MODEL_NAME" \
        --host 0.0.0.0 \
        --port "$CONTAINER_PORT" \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        "${kv_cache_args[@]}" \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
        --enable-auto-tool-choice \
        --tool-call-parser muse_glimmer \
        --reasoning-parser muse_glimmer \
        --generation-config auto \
        "${spec_args[@]}"

    echo
    echo "Started. Follow download and startup with:"
    echo "  $0 logs"
}

stop_container() {
    require_docker
    if container_running; then
        echo "Stopping container '$CONTAINER_NAME'..."
        docker stop "$CONTAINER_NAME"
    else
        echo "No running container named '$CONTAINER_NAME' found."
    fi
}

remove_container() {
    require_docker
    if container_exists; then
        echo "Removing container '$CONTAINER_NAME' (model cache is retained)..."
        docker rm -f "$CONTAINER_NAME"
    else
        echo "No container named '$CONTAINER_NAME' found."
    fi
}

logs_container() {
    require_docker
    if container_exists; then
        docker logs --follow "$CONTAINER_NAME"
    else
        echo "No container named '$CONTAINER_NAME' found." >&2
        exit 1
    fi
}

status_container() {
    require_docker
    if container_running; then
        echo "Muse Glimmer: running"
        docker ps --filter "name=^/${CONTAINER_NAME}$" \
            --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
        echo
        if curl --fail --silent --show-error \
            "http://localhost:${HOST_PORT}/v1/models" >/dev/null 2>&1; then
            echo "API status: ready"
        else
            echo "API status: starting or unavailable"
        fi
        echo "API: http://localhost:${HOST_PORT}/v1"
    elif container_exists; then
        echo "Muse Glimmer: stopped"
        docker ps -a --filter "name=^/${CONTAINER_NAME}$" \
            --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
    else
        echo "Muse Glimmer: not created"
    fi
}

usage() {
    cat >&2 <<'EOF'
Usage: muse_glimmer.sh start|stop|status

  start   Start the Muse Glimmer API container.
  stop    Stop the container and retain the model cache.
  status  Show the container state and API readiness.

Additional actions: restart, logs, remove

Set REBUILD_IMAGE=1 with start to pull the base image and rebuild the runtime.
EOF
}

case "${1:-}" in
    start) start_container ;;
    stop) stop_container ;;
    restart)
        stop_container
        start_container
        ;;
    rm|remove) remove_container ;;
    logs) logs_container ;;
    status) status_container ;;
    *)
        usage
        exit 1
        ;;
esac
