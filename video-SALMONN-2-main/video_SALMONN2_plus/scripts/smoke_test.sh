#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd $(dirname $0); pwd)"
ROOT_DIR="${SCRIPT_DIR}/.."
cd "$ROOT_DIR"

export ARNOLD_WORKER_GPU=${ARNOLD_WORKER_GPU:-1}
export ARNOLD_WORKER_NUM=${ARNOLD_WORKER_NUM:-1}
export ARNOLD_ID=${ARNOLD_ID:-0}
export METIS_WORKER_0_HOST=${METIS_WORKER_0_HOST:-127.0.0.1}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

DATASET_JSON="/home/chelili/桌面/video-SALMOMN-2/video-SALMONN-2-main/video-SALMONN_2_testset/video_salmonn2_test.json"
MODEL_BASE="/home/chelili/桌面/video-SALMOMN-2/video-SALMONN-2-main/checkpoint/qwencheckpoint"
MODEL_PATH="$MODEL_BASE"

mkdir -p output dataset
python3 scripts/split_data.py "$DATASET_JSON" 1 dataset/

TRAIN_PY="${ROOT_DIR}/qwenvl/train/train_qwen.py"
if [ ! -f "$TRAIN_PY" ]; then
  echo "找不到入口脚本: $TRAIN_PY" >&2
  exit 2
fi
echo "SMOKE using TRAIN_PY: $TRAIN_PY"

# 关键：开启 SMOKE_TEST 以跳过模型加载，仅验证流程
SMOKE_TEST=1 CUDA_VISIBLE_DEVICES=0 python "$TRAIN_PY" \
  --model_base "$MODEL_BASE" \
  --model_name_or_path "$MODEL_PATH" \
  --run_test True \
  --pred_rank 0 \
  --dataset_use dataset/0.json \
  --bf16 \
  --output_dir output/smoke \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_pixels 50176 --min_pixels 784 \
  --video_max_frame_pixels 50176 --video_min_frame_pixels 784 \
  --eval_strategy "no" \
  --save_strategy "steps" --save_steps 1000 --save_total_limit 1 \
  --learning_rate 2e-5 --weight_decay 0 --warmup_ratio 0.03 --max_grad_norm 1 \
  --lr_scheduler_type "cosine" --logging_steps 1 \
  --model_max_length 4096 --gradient_checkpointing True \
  --dataloader_num_workers 0 \
  --run_name smoke_ok \
  --report_to none \
  --video_min_frames 4 --video_max_frames 4 --base_interval 0.2 \
  --no_audio

echo "Smoke test done. See: ${ROOT_DIR}/output/smoke/smoke_ok/test_results_rank0.json"


