ARG BASE_IMAGE=vllm/vllm-openai:muse-glimmer
FROM ${BASE_IMAGE}

# Preserve the official implementation and patch two narrow integration gaps
# between its Muse multimodal wrapper and the published DFlash checkpoint.
COPY patch_vllm_muse_dflash.py /opt/patch_vllm_muse_dflash.py
RUN python3 /opt/patch_vllm_muse_dflash.py
