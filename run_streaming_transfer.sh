#!/bin/bash
# finevideo 流式提取和传输快速启动脚本

# ========== 配置区域 ==========
# 请根据实际情况修改以下配置

PARQUET_DIR="/media/chelili/Elements/video-salmonn/finevideo/data"
SERVER_HOST="10.0.28.5"  # 修改为你的服务器地址（不要包含 http://）
SERVER_USER="cn1234"     # 修改为你的用户名
SERVER_PORT=22                  # SSH 端口
SERVER_KEY=""                   # SSH 密钥文件路径（如果使用密钥认证）
SERVER_PASSWORD="zO787Oy6AJ"              # SSH 密码（如果使用密码认证，留空则手动输入）

REMOTE_VIDEO_DIR="/dssg/home/cn1234/ai_studio/datasource/salmonndata/stage2/finevideo"
LOCAL_JSON_BACKUP="./data/finevideo/train.json"  # JSON只保存在本地

# 测试模式（设置最大样本数，正式运行时设为空）
MAX_SAMPLES=""  # 例如: 100 表示只处理100个样本

# ========== 执行 ==========

echo "=========================================="
echo "finevideo 流式提取和传输"
echo "=========================================="
echo "Parquet 目录: $PARQUET_DIR"
echo "服务器: $SERVER_USER@$SERVER_HOST:$SERVER_PORT"
echo "远程视频目录: $REMOTE_VIDEO_DIR"
echo "视频路径格式: /data/stage2/finevideo/文件名"
echo "本地 JSON 保存: $LOCAL_JSON_BACKUP"
echo "=========================================="
echo ""

# 检查 parquet 目录
if [ ! -d "$PARQUET_DIR" ]; then
    echo "错误: parquet 目录不存在: $PARQUET_DIR"
    exit 1
fi

# 构建命令
CMD="python convert_finevideo_streaming.py \
    --parquet_dir \"$PARQUET_DIR\" \
    --server_host \"$SERVER_HOST\" \
    --server_user \"$SERVER_USER\" \
    --server_port $SERVER_PORT \
    --remote_video_dir \"$REMOTE_VIDEO_DIR\" \
    --local_json_backup \"$LOCAL_JSON_BACKUP\""

# 添加可选参数
if [ -n "$SERVER_KEY" ]; then
    CMD="$CMD --server_key \"$SERVER_KEY\""
fi

if [ -n "$SERVER_PASSWORD" ]; then
    CMD="$CMD --server_password \"$SERVER_PASSWORD\""
    echo "⚠️  使用密码认证（密码已配置）"
else
    echo "⚠️  未配置密码，如果使用密码认证，请安装 sshpass:"
    echo "   sudo apt-get install sshpass"
    echo "   或手动输入密码（每次传输都需要输入）"
fi

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
    echo "⚠️  测试模式: 只处理 $MAX_SAMPLES 个样本"
fi

# 执行
echo "开始执行..."
echo ""
eval $CMD

