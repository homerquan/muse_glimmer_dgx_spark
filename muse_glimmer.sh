#!/usr/bin/env bash
set -euo pipefail

# Muse Glimmer 30B on NVIDIA DGX Spark / GB10.
# Defaults follow the verified vLLM recipe for the NVFP4 checkpoint and the
# model's DFlash speculative decoder.
#
# Usage:
#   muse_glimmer.sh start|stop|status

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-muse_glimmer_30b}"
BASE_IMAGE="${BASE_IMAGE:-vllm/vllm-openai:muse-glimmer}"
IMAGE="${IMAGE:-muse-glimmer-vllm:official-dflash-fix}"

MODEL="${MODEL:-Inferact/Muse-Glimmer-30B-NVFP4-W4A4}"
DRAFT_MODEL="${DRAFT_MODEL:-meta-models/Muse-Glimmer-30B-assistant}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-muse-glimmer-30b}"

HOST_PORT="${HOST_PORT:-8000}"
CONTAINER_PORT="${CONTAINER_PORT:-8000}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"

# The model supports 131072 tokens. A smaller value can be supplied for a
# lighter KV-cache footprint, for example MAX_MODEL_LEN=32768 ./start.sh.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.92}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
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
        echo "Using existing Muse Glimmer runtime image: $IMAGE"
        echo "Set REBUILD_IMAGE=1 to pull the base image and rebuild it."
        return
    fi

    echo "Pulling verified Muse Glimmer base image: $BASE_IMAGE"
    docker pull "$BASE_IMAGE"
    echo "Building local DFlash checkpoint-name compatibility layer: $IMAGE"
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

    echo "Starting Muse Glimmer 30B (NVFP4 + DFlash)..."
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

    if [[ -n "${HF_TOKEN:-}" ]]; then
        docker_args+=(--env "HF_TOKEN=$HF_TOKEN")
    fi

    docker run "${docker_args[@]}" "$IMAGE" \
        "$MODEL" \
        --served-model-name "$SERVED_MODEL_NAME" \
        --host 0.0.0.0 \
        --port "$CONTAINER_PORT" \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --max-model-len "$MAX_MODEL_LEN" \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
        --enable-auto-tool-choice \
        --tool-call-parser muse_glimmer \
        --reasoning-parser muse_glimmer \
        --generation-config auto \
        --speculative-config "$SPECULATIVE_CONFIG"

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
