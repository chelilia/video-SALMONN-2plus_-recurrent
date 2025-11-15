#!/usr/bin/env bash
# Singularity 测试启动脚本
# 用于运行优化后的 test_server2.sh（使用 torchrun 并行启动所有 GPU）

# ========== 配置参数（请根据实际情况修改）==========
# 代码目录（容器内映射到 /code）
CODE_DIR="/dssg/home/cn1234/ai_studio/video-salmonn/video-SALMONN-2-main"

# 数据目录（容器内映射到 /data，包含测试数据集）
DATA_DIR="/dssg/home/cn1234/ai_studio/datasource/salmonndata"

# 输出目录（容器内映射到 /output，包含训练权重和测试结果）
OUTPUT_DIR="/dssg/home/cn1234/ai_studio/output"

# 基础模型目录（如果需要，容器内映射到 /model）
# MODEL_DIR="/dssg/home/cn1234/ai_studio/trained_models/salmonnckpt/merge"

# Singularity 镜像路径
SIF_FILE="video-salmonn2-latest.sif"

# GPU 数量（应与 test_server2.sh 中的 ARNOLD_WORKER_GPU 一致）
GPU_NUM=2

# ========== 执行 Singularity 命令 ==========
singularity run --nv \
  -B "${CODE_DIR}:/code" \
  -B "${DATA_DIR}:/data" \
  -B "${OUTPUT_DIR}:/output" \
  ${MODEL_DIR:+-B "${MODEL_DIR}:/model"} \
  "${SIF_FILE}" \
  bash /code/video_SALMONN2_plus/scripts/test_server2.sh

echo "=========================================="
echo "测试完成！"
echo "结果保存在: ${OUTPUT_DIR}/test/"
echo "=========================================="

