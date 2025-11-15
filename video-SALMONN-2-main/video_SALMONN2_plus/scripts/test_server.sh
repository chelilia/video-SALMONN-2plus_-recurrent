#!/usr/bin/env bash
# 服务器推理启动脚本（4×A100 40GB）
# 用于 video-SALMONN 2+ 7B 模型推理

set -euo pipefail

SCRIPT_DIR="$(cd $(dirname $0); pwd)"
ROOT_DIR="${SCRIPT_DIR}/.."
cd "$ROOT_DIR"

# ========== 服务器环境变量配置 ==========
export ARNOLD_WORKER_GPU=4        # 4张GPU
export ARNOLD_WORKER_NUM=1        # 单机
export ARNOLD_ID=0                # 节点ID
export METIS_WORKER_0_HOST=127.0.0.1  # 本机地址
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# ========== 路径配置（根据实际情况修改）==========
MODEL="/path/to/checkpoint/qwencheckpoint"
MODEL_BASE="/path/to/checkpoint/qwencheckpoint"
DATASET="/path/to/video-SALMONN_2_testset/video_salmonn2_test.json"
LORA_CKPT="/path/to/checkpoint/loracheckpoint"

# ========== 推理参数配置 ==========
RUN_NAME="server_inference_$(date +%Y%m%d_%H%M%S)"
DEEPSPEED=2  # 使用 zero2.json
BS=1
ACCUM_STEPS=1
MAX_PIXELS=176400
MIN_PIXELS=784
MIN_FRAMES=64
MAX_FRAMES=128
INTERVAL=0.2

# LoRA配置
USE_LORA=true
LORA_R=128
LORA_ALPHA=256
LORA_DROPOUT=0.05

# 音频配置（如需要启用音频，去掉 --no_audio）
NO_AUDIO=false  # false=启用音频, true=仅视觉

# ========== 执行推理 ==========
mkdir -p output dataset

# 数据拆分
python3 scripts/split_data.py "$DATASET" $((ARNOLD_WORKER_GPU*ARNOLD_WORKER_NUM)) dataset/

HOST_ADDR_VAR=METIS_WORKER_${ARNOLD_ID}_HOST
HOST_ADDR=${!HOST_ADDR_VAR:-127.0.0.1}

echo "=========================================="
echo "开始推理任务"
echo "模型: $MODEL"
echo "数据集: $DATASET"
echo "GPU数量: $ARNOLD_WORKER_GPU"
echo "DeepSpeed: zero${DEEPSPEED}"
echo "=========================================="

# 每个GPU启动一个进程
for i in $(seq 0 $((${ARNOLD_WORKER_GPU}-1))); do
    echo "启动 GPU $i 进程..."
    CUDA_VISIBLE_DEVICES=$i torchrun \
        --nproc_per_node=1 \
        --nnodes=1 \
        --node_rank=0 \
        --master_addr="${HOST_ADDR}" \
        --master_port=$((12800 + i + 8 * ARNOLD_ID)) \
        qwenvl/train/train_qwen.py \
        --model_base "$MODEL_BASE" \
        --model_name_or_path "$MODEL" \
        --run_test True \
        --pred_rank $((ARNOLD_WORKER_GPU * ARNOLD_ID + i)) \
        --deepspeed scripts/zero${DEEPSPEED}.json \
        --dataset_use dataset/$((ARNOLD_WORKER_GPU * ARNOLD_ID + i)).json \
        --bf16 \
        --output_dir output/test \
        --num_train_epochs 1 \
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
        --dataloader_num_workers 8 \
        --run_name "$RUN_NAME" \
        --report_to none \
        --video_min_frames $MIN_FRAMES \
        --video_max_frames $MAX_FRAMES \
        --base_interval $INTERVAL \
        --use_lora $USE_LORA \
        --lora_r $LORA_R \
        --lora_alpha $LORA_ALPHA \
        --lora_dropout $LORA_DROPOUT \
        --lora_ckpt "$LORA_CKPT" \
        --num_sample 1 \
        --do_sample False \
        $([ "$NO_AUDIO" = true ] && echo "--no_audio" || echo "") &
done

wait

echo "=========================================="
echo "推理完成！"
echo "结果目录: ${ROOT_DIR}/output/test/${RUN_NAME}/"
echo "结果文件: test_results_rank*.json"
echo "=========================================="

# 合并结果（可选）
echo "合并结果文件..."
python3 - << 'PY'
import json
import glob
import os

result_dir = f"output/test/{os.environ.get('RUN_NAME', 'server_inference')}"
result_files = sorted(glob.glob(f"{result_dir}/test_results_rank*.json"))
all_results = []
for f in result_files:
    with open(f, 'r') as fin:
        all_results.extend(json.load(fin))

output_file = f"{result_dir}/all_results.json"
with open(output_file, 'w') as fout:
    json.dump(all_results, fout, indent=2, ensure_ascii=False)
print(f"合并完成，共 {len(all_results)} 条结果，保存至: {output_file}")
PY

