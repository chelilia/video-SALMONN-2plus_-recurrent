#!/bin/bash
# CinePile 数据集批量处理快速启动脚本（基于 finevideo 逻辑）

# ========== 配置区域 ==========
# 数据集配置
SPLIT="train"              # train 或 test
USE_MODELSCOPE=true        # 是否从 ModelScope 下载（精简版，推荐）
USE_HUGGINGFACE=false      # 是否从 HuggingFace 下载（完整版，~305,000 个视频）
PARQUET_DIR=""             # 本地 parquet 目录（如果都不使用）

# 服务器配置
SERVER_HOST="10.0.28.5"
SERVER_USER="cn1234"
SERVER_PORT=22
SERVER_KEY=""
SERVER_PASSWORD="zO787Oy6AJ"

REMOTE_VIDEO_DIR="/dssg/home/cn1234/ai_studio/datasource/salmonndata/stage2/cinepile"
LOCAL_JSON_BACKUP="./data/cinepile/train.json"

# 优化参数
BATCH_SIZE=40          # 每批传输40个文件
USE_RSYNC=true         # 使用rsync（更高效），设为false使用scp批量
PARALLEL_DOWNLOAD=4    # 并行下载线程数（YouTube视频下载）
PARALLEL_EXTRACT=4     # 并行提取线程数（读取parquet）
MAX_SAMPLES=""         # 测试时设置，正式运行留空（如：100）

# ========== 执行 ==========
echo "=========================================="
echo "CinePile 数据集批量处理（基于 finevideo 逻辑）"
echo "=========================================="
echo "数据集分割: $SPLIT"
if [ "$USE_MODELSCOPE" = "true" ]; then
    echo "数据源: ModelScope (精简版，推荐)"
elif [ "$USE_HUGGINGFACE" = "true" ]; then
    echo "数据源: HuggingFace (完整版，~305,000 个视频)"
else
    echo "数据源: 本地: $PARQUET_DIR"
fi
if [ -n "$SERVER_HOST" ]; then
    echo "服务器: $SERVER_USER@$SERVER_HOST:$SERVER_PORT"
    echo "远程视频目录: $REMOTE_VIDEO_DIR"
fi
echo "批量大小: $BATCH_SIZE 个文件/批"
echo "传输方式: $([ "$USE_RSYNC" = "true" ] && echo "rsync" || echo "scp批量")"
echo "并行下载: $PARALLEL_DOWNLOAD 线程"
echo "并行提取: $PARALLEL_EXTRACT 线程"
if [ -n "$MAX_SAMPLES" ]; then
    echo "⚠️  测试模式: 只处理 $MAX_SAMPLES 个样本"
fi
echo "=========================================="
echo ""

# 检查依赖
echo "检查依赖..."
if ! python -c "import datasets" 2>/dev/null; then
    echo "错误: 需要安装 datasets 库"
    echo "运行: pip install datasets"
    exit 1
fi

if ! python -c "import pyarrow.parquet" 2>/dev/null; then
    echo "错误: 需要安装 pyarrow 库"
    echo "运行: pip install pyarrow"
    exit 1
fi

if ! command -v yt-dlp &> /dev/null; then
    echo "⚠️  警告: 未找到 yt-dlp，需要安装才能下载 YouTube 视频"
    echo "运行: pip install yt-dlp"
    echo "继续执行（如果视频已下载）..."
fi

# 检查rsync
if [ "$USE_RSYNC" = "true" ]; then
    if ! command -v rsync &> /dev/null; then
        echo "错误: 未找到 rsync，请安装: sudo apt-get install rsync"
        exit 1
    fi
fi

# 构建命令
CMD="python convert_cinepile_batch.py \
    --split $SPLIT \
    --local_json_backup \"$LOCAL_JSON_BACKUP\" \
    --batch_size $BATCH_SIZE \
    --parallel_download $PARALLEL_DOWNLOAD \
    --parallel_extract $PARALLEL_EXTRACT"

if [ "$USE_MODELSCOPE" = "true" ]; then
    CMD="$CMD --use_modelscope"
elif [ "$USE_HUGGINGFACE" = "true" ]; then
    CMD="$CMD --use_huggingface"
else
    if [ -z "$PARQUET_DIR" ]; then
        echo "错误: 需要指定数据源（USE_MODELSCOPE 或 USE_HUGGINGFACE）或 PARQUET_DIR"
        exit 1
    fi
    CMD="$CMD --parquet_dir \"$PARQUET_DIR\""
fi

if [ -n "$SERVER_HOST" ]; then
    CMD="$CMD --server_host \"$SERVER_HOST\" \
        --server_user \"$SERVER_USER\" \
        --server_port $SERVER_PORT \
        --remote_video_dir \"$REMOTE_VIDEO_DIR\""
    
    if [ -n "$SERVER_KEY" ]; then
        CMD="$CMD --server_key \"$SERVER_KEY\""
    fi
    
    if [ -n "$SERVER_PASSWORD" ]; then
        CMD="$CMD --server_password \"$SERVER_PASSWORD\""
    fi
    
    if [ "$USE_RSYNC" = "true" ]; then
        CMD="$CMD --use_rsync"
    fi
fi

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi

# 执行
echo "开始处理..."
echo ""
eval $CMD

echo ""
echo "=========================================="
echo "处理完成！"
echo "=========================================="
echo "数据位置: $LOCAL_JSON_BACKUP"
echo ""
echo "注意事项:"
echo "1. CinePile 数据集需要从 YouTube 下载视频，可能需要较长时间"
echo "2. 如果下载失败，请检查网络连接和 yt-dlp 安装"
echo "3. 如果从 HuggingFace 下载失败，请先登录: hf auth login"
echo "4. 访问 https://huggingface.co/datasets/tomg-group-umd/cinepile 同意条件"

