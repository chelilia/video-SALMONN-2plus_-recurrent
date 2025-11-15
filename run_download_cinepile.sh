#!/bin/bash
# CinePile 数据集下载快速启动脚本

# ========== 配置区域 ==========
OUTPUT_DIR="./data/cinepile"
SPLIT="train"              # train 或 test
MAX_SAMPLES=""             # 测试时设置，正式运行留空（如：1000）
SAVE_FORMAT="json"         # json 或 parquet
CONVERT_TO_TRAINING=false  # 是否转换为训练格式
TOKEN=""                   # HuggingFace token（可选，也可以手动登录）

# ========== 执行 ==========
echo "=========================================="
echo "CinePile 数据集下载"
echo "=========================================="
echo "输出目录: $OUTPUT_DIR"
echo "数据集分割: $SPLIT"
echo "保存格式: $SAVE_FORMAT"
if [ -n "$MAX_SAMPLES" ]; then
    echo "最大样本数: $MAX_SAMPLES (测试模式)"
fi
echo "=========================================="
echo ""

# 检查依赖
if ! python -c "import datasets" 2>/dev/null; then
    echo "错误: 需要安装 datasets 库"
    echo "运行: pip install datasets"
    exit 1
fi

# 构建命令
CMD="python download_cinepile.py \
    --output_dir \"$OUTPUT_DIR\" \
    --split $SPLIT \
    --save_format $SAVE_FORMAT"

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi

if [ -n "$TOKEN" ]; then
    CMD="$CMD --token \"$TOKEN\""
fi

if [ "$CONVERT_TO_TRAINING" = "true" ]; then
    CMD="$CMD --convert"
fi

# 执行
echo "开始下载..."
echo ""
eval $CMD

echo ""
echo "=========================================="
echo "下载完成！"
echo "=========================================="
echo "数据位置: $OUTPUT_DIR"
echo ""
echo "注意事项:"
echo "1. CinePile 数据集包含 YouTube 视频链接，需要单独下载视频"
echo "2. 如果下载失败，请先访问 https://huggingface.co/datasets/tomg-group-umd/cinepile"
echo "3. 同意条件后，使用 hf auth login 登录"
echo "4. 或使用 --token 参数提供 HuggingFace token"

