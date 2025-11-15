#!/usr/bin/env bash
# 评估脚本：计算 benchmark 指标
# 使用方法: bash scripts/evaluate.sh <prediction_results.json>

set -euo pipefail

SCRIPT_DIR="$(cd $(dirname $0); pwd)"
ROOT_DIR="${SCRIPT_DIR}/.."
cd "$ROOT_DIR"

# 检查参数
if [ $# -lt 1 ]; then
    echo "使用方法: $0 <prediction_results.json> [output_eval.json]"
    echo ""
    echo "示例:"
    echo "  $0 output/test/server_inference/all_results.json"
    echo "  $0 output/test/server_inference/all_results.json eval_results.json"
    exit 1
fi

PRED_RESULTS="$1"
EVAL_OUTPUT="${2:-evaluation_results.json}"
DATASET_JSON="data/video-SALMONN_2_testset/video_salmonn2_test.json"
EVAL_SCRIPT="data/video-SALMONN_2_testset/eval.py"

# 检查文件是否存在
if [ ! -f "$PRED_RESULTS" ]; then
    echo "错误: 预测结果文件不存在: $PRED_RESULTS"
    exit 1
fi

if [ ! -f "$EVAL_SCRIPT" ]; then
    echo "错误: 评估脚本不存在: $EVAL_SCRIPT"
    exit 1
fi

# 检查 API Key
if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "错误: 请设置 OPENAI_API_KEY 环境变量"
    echo ""
    echo "设置方法:"
    echo "  export OPENAI_API_KEY='your-api-key'"
    exit 1
fi

echo "=========================================="
echo "开始评估"
echo "预测结果: $PRED_RESULTS"
echo "输出文件: $EVAL_OUTPUT"
echo "数据集: $DATASET_JSON"
echo "=========================================="

# 备份原始 eval.py
EVAL_BACKUP="${EVAL_SCRIPT}.backup"
if [ ! -f "$EVAL_BACKUP" ]; then
    cp "$EVAL_SCRIPT" "$EVAL_BACKUP"
    echo "已备份原始 eval.py 到: $EVAL_BACKUP"
fi

# 修改 eval.py 中的路径（使用绝对路径）
PRED_RESULTS_ABS="$(cd "$(dirname "$PRED_RESULTS")" && pwd)/$(basename "$PRED_RESULTS")"
EVAL_OUTPUT_ABS="$(cd "$(dirname "$EVAL_OUTPUT")" && pwd)/$(basename "$EVAL_OUTPUT")"
DATASET_JSON_ABS="$(cd "$(dirname "$DATASET_JSON")" && pwd)/$(basename "$DATASET_JSON")"

# 恢复原始文件
cp "$EVAL_BACKUP" "$EVAL_SCRIPT"

# 修改路径
sed -i "s|res_file = .*|res_file = \"$PRED_RESULTS_ABS\"|" "$EVAL_SCRIPT"
sed -i "s|output_json = .*|output_json = \"$EVAL_OUTPUT_ABS\"|" "$EVAL_SCRIPT"
sed -i "s|events_file = .*|events_file = \"$DATASET_JSON_ABS\"|" "$EVAL_SCRIPT"

echo "已更新 eval.py 路径配置"
echo ""

# 运行评估
cd "$(dirname "$EVAL_SCRIPT")"
echo "运行评估脚本..."
python3 eval.py

echo ""
echo "=========================================="
echo "评估完成！"
echo "结果保存在: $EVAL_OUTPUT_ABS"
echo "=========================================="

# 恢复原始文件
cp "$EVAL_BACKUP" "$EVAL_SCRIPT"
echo "已恢复原始 eval.py"

