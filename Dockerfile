ARG BASE_IMAGE=vllm/vllm-openai:muse-glimmer-15
FROM ${BASE_IMAGE}

# No local compatibility layer for Muse Glimmer 1.5: the muse-glimmer-15
# image already carries the 1.5 vLLM support (PR #75696) and native DFlash-2
# speculative decoding, which upstreamed the fixes the 1.0 launcher needed
# in patch_vllm_muse_dflash.py. This Dockerfile only snapshots the upstream
# image under a local tag, so a later start does not silently pick up a
# rebuilt muse-glimmer-15 tag. Use REBUILD_IMAGE=1 to refresh it.
