#!/bin/bash
# finevideo 批量提取和传输快速启动脚本（优化版）

# ========== 配置区域 ==========
PARQUET_DIR="/media/chelili/Elements/video-salmonn/finevideo/data"
SERVER_HOST="10.0.28.5"
SERVER_USER="cn1234"
SERVER_PORT=22
SERVER_KEY=""
SERVER_PASSWORD="zO787Oy6AJ"

REMOTE_VIDEO_DIR="/dssg/home/cn1234/ai_studio/datasource/salmonndata/stage2/finevideo"
LOCAL_JSON_BACKUP="./data/finevideo/train.json"

# 优化参数
BATCH_SIZE=40          # 每批传输40个文件（减少临时文件内存占用）
USE_RSYNC=true         # 使用rsync（更高效），设为false使用scp批量
PARALLEL_EXTRACT=4     # 并行提取线程数（16GB内存可支持4-6线程）
MAX_SAMPLES=""         # 测试时设置，正式运行留空

# ========== 执行 ==========
echo "=========================================="
echo "finevideo 批量提取和传输（优化版）"
echo "=========================================="
echo "Parquet 目录: $PARQUET_DIR"
echo "服务器: $SERVER_USER@$SERVER_HOST:$SERVER_PORT"
echo "远程视频目录: $REMOTE_VIDEO_DIR"
echo "批量大小: $BATCH_SIZE 个文件/批"
echo "传输方式: $([ "$USE_RSYNC" = "true" ] && echo "rsync" || echo "scp批量")"
echo "并行提取: $PARALLEL_EXTRACT 线程"
echo "=========================================="
echo ""

# 检查rsync
if [ "$USE_RSYNC" = "true" ]; then
    if ! command -v rsync &> /dev/null; then
        echo "错误: 未找到 rsync，请安装: sudo apt-get install rsync"
        exit 1
    fi
fi

# 构建命令
CMD="python convert_finevideo_batch.py \
    --parquet_dir \"$PARQUET_DIR\" \
    --server_host \"$SERVER_HOST\" \
    --server_user \"$SERVER_USER\" \
    --server_port $SERVER_PORT \
    --remote_video_dir \"$REMOTE_VIDEO_DIR\" \
    --local_json_backup \"$LOCAL_JSON_BACKUP\" \
    --batch_size $BATCH_SIZE \
    --parallel_extract $PARALLEL_EXTRACT"

if [ -n "$SERVER_KEY" ]; then
    CMD="$CMD --server_key \"$SERVER_KEY\""
fi

if [ -n "$SERVER_PASSWORD" ]; then
    CMD="$CMD --server_password \"$SERVER_PASSWORD\""
fi

if [ "$USE_RSYNC" = "true" ]; then
    CMD="$CMD --use_rsync"
fi

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
    echo "⚠️  测试模式: 只处理 $MAX_SAMPLES 个样本"
fi

# 执行
echo "开始执行..."
echo ""
eval $CMD

