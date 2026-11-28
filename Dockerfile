# CUDA + OpenCL (hologram simulation) + PyTorch (training) environment of the published runs.
#   docker build -t hololoc .
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
# python3-dev and a C compiler are needed by torch.compile.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git \
        ocl-icd-libopencl1 ocl-icd-opencl-dev clinfo \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /etc/OpenCL/vendors \
    && echo "libnvidia-opencl.so.1" > /etc/OpenCL/vendors/nvidia.icd

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    USER=hololoc \
    PYOPENCL_CTX=0 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /workspace
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONPATH=/workspace/src:/workspace/third_party/pyxholo
