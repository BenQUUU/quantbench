# 24.03-py3 bundles TensorRT 8.6.3 + CUDA 12.4 (supports Pascal SM 6.1 through Ada SM 8.9).
# For TensorRT 10.x on Turing+ (SM 7.5+), override via --build-arg BASE_IMAGE=nvcr.io/nvidia/tensorrt:24.12-py3.
ARG BASE_IMAGE=nvcr.io/nvidia/tensorrt:24.03-py3
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/usr/src/tensorrt/bin:${PATH}" \
    HOME="/tmp" \
    PYTHONUNBUFFERED=1

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# Precompile ModelOpt C++ extension once at image build time instead of every container start.
RUN python3 -c "import modelopt.onnx.quantization"

COPY worker.py /opt/quantbench/worker.py
RUN chmod -R a+rX /opt/quantbench

WORKDIR /workspace
