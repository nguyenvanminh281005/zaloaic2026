# Base image with CUDA >= 12.8 & Blackwell (sm_120) support for RTX 5060 Ti / RTX 5090
FROM vllm/vllm-openai:latest

WORKDIR /workspace/datamate

# Copy requirements and install offline-ready packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, configs, and local model weights (<15B total params)
COPY configs/ ./configs/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY README.md predict.sh ./
# Model weights directory (populated via scripts/download_models.py prior to docker build)
COPY models/ ./models/

RUN chmod +x /workspace/datamate/predict.sh

ENTRYPOINT ["/workspace/datamate/predict.sh"]
