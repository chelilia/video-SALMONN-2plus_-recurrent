# video-SALMONN 2+ Dockerfile
# 用于构建推理环境镜像（4×A100 40GB）
# 基于 PyTorch devel 镜像，支持编译 flash-attn

# ========== 使用 devel 版本基础镜像（包含 nvcc） ==========
# 注意：如果遇到网络问题，使用 DOCKER_BUILDKIT=0 禁用 BuildKit
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

# ========== 元数据 ==========
LABEL maintainer="video-SALMONN-2"
LABEL description="video-SALMONN 2+ 推理环境（devel版本）"
LABEL version="2.0"

# ========== 环境变量 ==========
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TOKENIZERS_PARALLELISM=false
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENV PYTHONPATH=/workspace/video-SALMONN-2-main
ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

# ========== 安装系统依赖 ==========
# PyTorch devel 镜像已包含 Python、pip、PyTorch 和 CUDA 开发工具
RUN set -eux; \
    printf '%s\n%s\n%s\n' \
      'deb http://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy main restricted universe multiverse' \
      'deb http://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy-updates main restricted universe multiverse' \
      'deb http://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy-security main restricted universe multiverse' \
      > /etc/apt/sources.list; \
    printf 'Acquire::http::Proxy "false";\nAcquire::https::Proxy "false";\n' > /etc/apt/apt.conf.d/99noproxy; \
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    apt-get update -o Acquire::Retries=5; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    # 构建工具（编译 flash-attn 等需要）
    build-essential \
    gcc \
    g++ \
    cmake \
    ninja-build \
    # Git（用于下载一些依赖）
    git \
    git-lfs \
    # 视频处理依赖
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    # 音频处理依赖
    libsndfile1 \
    libsndfile1-dev \
    # 其他工具
    wget \
    curl \
    vim \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/apt/apt.conf.d/99noproxy

# 验证 CUDA 工具链
RUN nvcc --version && echo "CUDA compiler available" || echo "Warning: nvcc not found"

# ========== 配置 pip ==========
RUN set -eux; \
    pip3 config set global.index-url ${PIP_INDEX_URL}; \
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    pip3 config unset global.proxy || true; \
    pip3 install --no-cache-dir --upgrade pip setuptools wheel

# ========== 设置工作目录 ==========
WORKDIR /workspace

# ========== 复制项目文件 ==========
COPY requirements_docker.txt /workspace/requirements_docker.txt

# 可选：复制本地 wheel 文件目录
COPY torchcodec_wheels/ /workspace/torchcodec_wheels/
COPY flash_wheels/ /workspace/flash_wheels/
# 如果根目录有 flash_attn wheel，取消注释下面这行：
# COPY flash_attn-*.whl /workspace/

# ========== 安装 Python 依赖（按 requirements_docker.txt）==========
# 注意：PyTorch、torchvision、torchaudio 已预装在基础镜像中，无需重复安装

# 1. 安装 torchcodec（优先使用本地 wheel，如果不兼容则回退到在线安装）
# 提前安装，因为它只依赖 PyTorch（基础镜像已有）
RUN set -eux; \
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    pip3 config unset global.proxy || true; \
    if ls /workspace/torchcodec_wheels/*.whl 1> /dev/null 2>&1; then \
        echo "Attempting to install torchcodec from local wheel..."; \
        pip3 install --no-cache-dir /workspace/torchcodec_wheels/*.whl || \
        (echo "Local wheel not compatible, falling back to online installation..." && \
         pip3 install --no-cache-dir --prefer-binary --timeout 180 -i ${PIP_INDEX_URL} --extra-index-url https://pypi.org/simple torchcodec==0.4.0); \
    else \
        echo "Installing torchcodec from index"; \
        pip3 install --no-cache-dir --prefer-binary --timeout 180 -i ${PIP_INDEX_URL} --extra-index-url https://pypi.org/simple torchcodec==0.4.0; \
    fi; \
    rm -rf /workspace/torchcodec_wheels || true

# 2. 安装 Liger Kernel（必须安装，失败即终止）
# 提前安装，因为它只依赖 PyTorch（基础镜像已有）
RUN set -eux; \
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    pip3 config unset global.proxy || true; \
    if ls /workspace/flash_wheels/liger_kernel-*.whl 1> /dev/null 2>&1; then \
        echo "Installing liger-kernel from local wheel"; \
        pip3 install --no-cache-dir /workspace/flash_wheels/liger_kernel-*.whl; \
    else \
        echo "Installing liger-kernel from index"; \
        pip3 install --no-cache-dir --prefer-binary -i https://pypi.org/simple --extra-index-url ${PIP_INDEX_URL} liger-kernel==0.5.10; \
    fi

# 3. 安装 Flash Attention（可选，优先使用 wheel，如果不兼容则从源码编译）
# 提前安装，因为它只依赖 PyTorch 和 CUDA（基础镜像已有）
ARG ENABLE_FLASH_ATTN=1
RUN set -eux; \
    if [ "$ENABLE_FLASH_ATTN" = "1" ]; then \
        unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
        pip3 config unset global.proxy || true; \
        if ls /workspace/flash_wheels/flash_attn-*.whl 1> /dev/null 2>&1; then \
            echo "Attempting to install Flash-Attn from local wheel..."; \
            pip3 install --no-cache-dir /workspace/flash_wheels/flash_attn-*.whl || \
            (echo "Local wheel not compatible, falling back to source compilation..." && \
             pip3 install --no-cache-dir flash-attn==2.7.4.post1 --no-build-isolation || \
             (echo "Flash Attention 编译失败，将使用 PyTorch SDPA" && echo "Flash Attention 安装失败")); \
        elif ls /workspace/flash_attn-*.whl 1> /dev/null 2>&1; then \
            echo "Attempting to install Flash-Attn from workspace root wheel..."; \
            pip3 install --no-cache-dir /workspace/flash_attn-*.whl || \
            (echo "Local wheel not compatible, falling back to source compilation..." && \
             pip3 install --no-cache-dir flash-attn==2.7.4.post1 --no-build-isolation || \
             (echo "Flash Attention 编译失败，将使用 PyTorch SDPA" && echo "Flash Attention 安装失败")); \
        else \
            echo "No wheel found, building Flash-Attn from source (this may take a while)..."; \
            pip3 install --no-cache-dir flash-attn==2.7.4.post1 --no-build-isolation || \
            (echo "Flash Attention 编译失败，将使用 PyTorch SDPA" && echo "Flash Attention 安装失败"); \
        fi; \
        rm -f /workspace/flash_wheels/flash_attn-*.whl /workspace/flash_attn-*.whl || true; \
    else \
        echo "ENABLE_FLASH_ATTN=0, skip Flash-Attn (use SDPA)"; \
    fi

# 4. 安装核心依赖
RUN set -eux; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    pip3 config unset global.proxy || true; \
    pip3 install --no-cache-dir --prefer-binary --timeout 180 -i ${PIP_INDEX_URL} --extra-index-url https://pypi.org/simple \
    transformers==4.51.3 \
    tokenizers==0.21.0 \
    peft==0.15.2 \
    accelerate==1.7.0 \
    deepspeed==0.16.0 \
    datasets==2.19.0 \
    numpy==1.24.4 \
    pandas==2.3.3 \
    pillow==11.3.0 \
    scipy==1.13.1 \
    scikit-learn==1.6.1 \
    safetensors==0.6.2 \
    einops==0.8.1 \
    nltk==3.9.2 \
    dotmap==1.3.30 \
    filelock==3.19.1 \
    packaging==25.0 \
    PyYAML==6.0.3 \
    tqdm==4.67.1 \
    requests==2.28.1 \
    huggingface-hub==0.36.0 \
    bitsandbytes==0.44.1

# 5. 安装音频处理库
RUN set -eux; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    pip3 config unset global.proxy || true; \
    pip3 install --no-cache-dir --prefer-binary --timeout 180 -i ${PIP_INDEX_URL} --extra-index-url https://pypi.org/simple \
    soundfile==0.12.1 \
    librosa==0.11.0 \
    torchlibrosa==0.1.0 \
    audioread==3.1.0 \
    soxr==1.0.0

# 6. 安装视频处理库
RUN set -eux; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    pip3 config unset global.proxy || true; \
    pip3 install --no-cache-dir --prefer-binary --timeout 180 -i ${PIP_INDEX_URL} --extra-index-url https://pypi.org/simple \
    decord==0.6.0 \
    moviepy==1.0.3 \
    ffmpeg-python==0.2.0 \
    imageio==2.37.0 \
    imageio-ffmpeg==0.6.0

# 7. 安装其他工具依赖
RUN set -eux; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true; \
    pip3 config unset global.proxy || true; \
    pip3 install --no-cache-dir --prefer-binary --timeout 180 -i ${PIP_INDEX_URL} --extra-index-url https://pypi.org/simple \
    certifi==2022.12.7 \
    charset-normalizer==2.1.1 \
    click==8.1.8 \
    idna==3.4 \
    urllib3==1.26.13 \
    fsspec==2024.3.1 \
    joblib==1.5.2 \
    multiprocess==0.70.16 \
    dill==0.3.8

# ========== 复制项目代码 ==========
COPY . /workspace/video-SALMONN-2-main/

# ========== 设置工作目录 ==========
WORKDIR /workspace/video-SALMONN-2-main

# ========== 验证安装 ==========
RUN python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')" && \
    python3 -c "import torchvision; print(f'TorchVision: {torchvision.__version__}')" && \
    python3 -c "import torchaudio; print(f'TorchAudio: {torchaudio.__version__}')" && \
    python3 -c "import transformers; print(f'Transformers: {transformers.__version__}')" && \
    python3 -c "import deepspeed; print(f'DeepSpeed: {deepspeed.__version__}')" && \
    python3 -c "import torchcodec; print(f'TorchCodec: {torchcodec.__version__}')" && \
    python3 -c "import liger_kernel; print('Liger Kernel: OK')" && \
    python3 -c "import soundfile; print('SoundFile: OK')" && \
    python3 -c "import librosa; print('Librosa: OK')" && \
    python3 -c "import decord; print('Decord: OK')" && \
    python3 -c "import moviepy; print('MoviePy: OK')" && \
    python3 -c "try: import flash_attn; print('Flash Attention: OK'); except: print('Flash Attention: Not installed (using SDPA)')" || \
    echo "部分依赖验证失败，请检查"

# ========== 创建必要的目录 ==========
RUN mkdir -p /workspace/video-SALMONN-2-main/output \
    /workspace/video-SALMONN-2-main/dataset \
    /workspace/video-SALMONN-2-main/video_SALMONN2_plus/output \
    /workspace/video-SALMONN-2-main/video_SALMONN2_plus/dataset

# ========== 设置默认命令 ==========
CMD ["/bin/bash"]

# ========== 构建说明 ==========
# 构建镜像（默认启用 Flash Attention）：
#   docker build -t video-salmonn2:latest .
#
# 构建镜像（禁用 Flash Attention，使用 SDPA）：
#   docker build --build-arg ENABLE_FLASH_ATTN=0 -t video-salmonn2:latest .
#
# 运行容器（需要 GPU）：
#   docker run --gpus all -it --rm \
#     -v /path/to/checkpoint:/workspace/checkpoint \
#     -v /path/to/data:/workspace/data \
#     video-salmonn2:latest
#
# 运行推理：
#   docker run --gpus all -it --rm \
#     -v /path/to/checkpoint:/workspace/checkpoint \
#     -v /path/to/data:/workspace/data \
#     video-salmonn2:latest \
#     bash video_SALMONN2_plus/scripts/test_server.sh
