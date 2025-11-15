#!/bin/bash
# 本地重新生成音频对齐数据集 JSON 文件

# 设置路径
AUDIOCAPS_CACHE="$HOME/.cache/modelscope/hub/datasets/OpenSound___audio_caps"
# LibriSpeech 根目录（脚本会自动处理嵌套结构）
LIBRISPEECH_ROOT="data/audio/LibriSpeech"
AUDIO_OUTPUT_DIR="data/audio_alignment/audio"
OUTPUT_DIR="data/audio_alignment"

# 样本量控制（用于测试，设置为空则处理全部）
MAX_AUDIOCAPS_SAMPLES=${1:-""}  # 第一个参数：AudioCaps 每个 split 的最大样本数
MAX_LIBRISPEECH_SAMPLES=${2:-""}  # 第二个参数：LibriSpeech 每个 split 的最大样本数

# 检查 AudioCaps 缓存是否存在
if [ ! -d "$AUDIOCAPS_CACHE" ]; then
    echo "错误: AudioCaps 缓存目录不存在: $AUDIOCAPS_CACHE"
    exit 1
fi

# 检查 LibriSpeech 根目录是否存在
if [ ! -d "$LIBRISPEECH_ROOT" ]; then
    echo "错误: LibriSpeech 根目录不存在: $LIBRISPEECH_ROOT"
    exit 1
fi

# 创建输出目录
mkdir -p "$AUDIO_OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "=== 开始重新生成音频对齐数据集 ==="
echo "AudioCaps 缓存: $AUDIOCAPS_CACHE"
echo "LibriSpeech 根目录: $LIBRISPEECH_ROOT"
echo "音频输出目录: $AUDIO_OUTPUT_DIR"
echo "JSON 输出目录: $OUTPUT_DIR"
if [ -n "$MAX_AUDIOCAPS_SAMPLES" ]; then
    echo "AudioCaps 每个 split 最大样本数: $MAX_AUDIOCAPS_SAMPLES"
fi
if [ -n "$MAX_LIBRISPEECH_SAMPLES" ]; then
    echo "LibriSpeech 每个 split 最大样本数: $MAX_LIBRISPEECH_SAMPLES"
fi
echo ""

# 构建命令参数
CMD_ARGS=(
    --audiocaps-cache "$AUDIOCAPS_CACHE"
    --audio-output-dir "$AUDIO_OUTPUT_DIR"
    --librispeech-root "$LIBRISPEECH_ROOT"
    --librispeech-splits train-clean-100 train-clean-360 train-other-500
    --output-json "$OUTPUT_DIR/train.json"
    --val-output-json "$OUTPUT_DIR/val.json"
    --server-prefix "/data"
    --overwrite
    --force-regenerate-audio
    --seed 42
)

# 添加样本量限制参数（如果指定）
if [ -n "$MAX_AUDIOCAPS_SAMPLES" ]; then
    CMD_ARGS+=(--max-audiocaps-samples "$MAX_AUDIOCAPS_SAMPLES")
fi
if [ -n "$MAX_LIBRISPEECH_SAMPLES" ]; then
    CMD_ARGS+=(--max-librispeech-samples "$MAX_LIBRISPEECH_SAMPLES")
fi

# 运行脚本（直接生成服务器格式路径，强制重新生成 AudioCaps WAV 文件）
python3 build_audio_alignment_dataset.py "${CMD_ARGS[@]}"

echo ""
echo "=== 生成完成 ==="
echo "训练集: $OUTPUT_DIR/train.json (已包含服务器路径格式)"
echo "验证集: $OUTPUT_DIR/val.json (已包含服务器路径格式)"
echo ""
echo "✓ 文件已直接生成服务器格式路径，无需转换！"
echo ""
echo "使用方法："
echo "  处理全部数据: bash regenerate_audio_dataset.sh"
echo "  限制样本量:   bash regenerate_audio_dataset.sh <audiocaps_max> <librispeech_max>"
echo "  示例（测试）: bash regenerate_audio_dataset.sh 100 1000"

