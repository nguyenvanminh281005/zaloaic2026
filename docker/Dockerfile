# LifeMate demo server. The image is only a thin Ubuntu layer: the Python env (12 GB, vLLM + torch), the code, the data
# and the model weights are mounted from /mnt/data (see compose.yaml), because / on this machine has little free space.
# Ubuntu 24.04 matches the host's glibc, which the mounted conda env was built against.
FROM ubuntu:24.04

# gcc: Triton (used by vLLM) compiles a small C helper at first use; ca-certificates: HTTPS for API backends;
# libgl1 + libglib2.0-0: OpenCV (imported by vLLM's multimodal code even for text-only use) needs libGL.so.1
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev ca-certificates libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    HOME=/app/outputs/serve/home
WORKDIR /app
EXPOSE 3636
ENTRYPOINT ["bash", "docker/entrypoint.sh"]
