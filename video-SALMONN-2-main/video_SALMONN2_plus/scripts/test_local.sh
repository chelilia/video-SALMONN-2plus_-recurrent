#!/usr/bin/env bash

# 本地单机评测脚本（视觉优先，LoRA 可选）
set -euo pipefail

SCRIPT_DIR="$(cd $(dirname $0); pwd)"
ROOT_DIR="${SCRIPT_DIR}/.."
cd "$ROOT_DIR"

# 设置本机默认环境（避免依赖 ARNOLD/METIS 变量）
export ARNOLD_WORKER_GPU=${ARNOLD_WORKER_GPU:-1}
export ARNOLD_WORKER_NUM=${ARNOLD_WORKER_NUM:-1}
export ARNOLD_ID=${ARNOLD_ID:-0}
export METIS_WORKER_0_HOST=${METIS_WORKER_0_HOST:-127.0.0.1}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# 本机绝对路径（已根据你的目录结构对齐）
DATASET_JSON="/home/chelili/桌面/video-SALMOMN-2/video-SALMONN-2-main/video-SALMONN_2_testset/video_salmonn2_test.json"
MODEL_BASE="/home/chelili/桌面/video-SALMOMN-2/video-SALMONN-2-main/checkpoint/qwencheckpoint"
MODEL_PATH="$MODEL_BASE"
LORA_CKPT_DIR="/home/chelili/桌面/video-SALMOMN-2/video-SALMONN-2-main/checkpoint/loracheckpoint"

# 绝对入口脚本路径，避免相对路径被错误拼接
TRAIN_PY="${ROOT_DIR}/qwenvl/train/train_qwen.py"
if [ ! -f "$TRAIN_PY" ]; then
  echo "找不到入口脚本: $TRAIN_PY" >&2
  exit 2
fi
echo "Using TRAIN_PY: $TRAIN_PY"

# 运行参数（可按需调整）
BS=1
ACCUM_STEPS=1
RUN_NAME="local_test"
DEEPSPEED=2
EPOCH=1
# 降低图像分辨率上限，减少显存占用
MAX_PIXELS=100352
MIN_PIXELS=784
# 降低帧数，减少显存占用
MIN_FRAMES=16
MAX_FRAMES=48
INTERVAL=0.2

# 是否启用 LoRA（若想先仅用 base，可设为 "No"）
USE_LORA=false
# 若需要启用 LoRA：设置环境变量 FORCE_USE_LORA=true 且目录存在
if [ "${FORCE_USE_LORA:-false}" = true ] && [ -d "$LORA_CKPT_DIR" ]; then
  USE_LORA=true
fi

LORA_ARG="--lora_ckpt No"
if [ "$USE_LORA" = true ]; then
  LORA_ARG="--lora_ckpt ${LORA_CKPT_DIR} --use_lora --lora_r 128 --lora_alpha 256 --lora_dropout 0.05"
fi

# 是否关闭音频（先跑通视觉-only；若想启用音频，去掉 --no_audio 即可）
NO_AUDIO_ARG="--no_audio"

mkdir -p output dataset

# 拆分数据并单机多进程推理（若仅 1 卡则只起一个进程）
python3 scripts/split_data.py "$DATASET_JSON" $((ARNOLD_WORKER_GPU*ARNOLD_WORKER_NUM)) dataset/

HOST_ADDR_VAR=METIS_WORKER_${ARNOLD_ID}_HOST
HOST_ADDR=${!HOST_ADDR_VAR:-127.0.0.1}

for i in $(seq 0 $((${ARNOLD_WORKER_GPU}-1))); do
  CUDA_VISIBLE_DEVICES=$i torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 --master_addr="${HOST_ADDR}" --master_port=$((12800 + i + 8 * ARNOLD_ID)) \
    "$TRAIN_PY" \
      --model_base "$MODEL_BASE" \
      --run_test True \
      --pred_rank $((ARNOLD_WORKER_GPU * ARNOLD_ID + i)) \
      --deepspeed scripts/zero${DEEPSPEED}.json \
      --model_name_or_path "$MODEL_PATH" \
      --dataset_use dataset/$((ARNOLD_WORKER_GPU * ARNOLD_ID + i)).json \
      --bf16 \
      --output_dir output/test \
      --num_train_epochs $EPOCH \
      --per_device_train_batch_size $BS \
      --gradient_accumulation_steps $ACCUM_STEPS \
      --max_pixels $MAX_PIXELS \
      --min_pixels $MIN_PIXELS \
      --video_max_frame_pixels $MAX_PIXELS \
      --video_min_frame_pixels $MIN_PIXELS \
      --eval_strategy "no" \
      --save_strategy "steps" \
      --save_steps 1000 \
      --save_total_limit 5 \
      --learning_rate 2e-5 \
      --weight_decay 0 \
      --warmup_ratio 0.03 \
      --max_grad_norm 1 \
      --lr_scheduler_type "cosine" \
      --logging_steps 1 \
      --model_max_length 131072 \
      --gradient_checkpointing True \
      --dataloader_num_workers 2 \
      --run_name "$RUN_NAME" \
      --report_to none \
      --video_min_frames $MIN_FRAMES \
      --video_max_frames $MAX_FRAMES \
      --base_interval $INTERVAL \
      $LORA_ARG \
      $NO_AUDIO_ARG &
done

wait

echo "本地评测完成。输出目录: ${ROOT_DIR}/output/test"


