#!/bin/bash
# Stage 2 Training Script for Audio-Visual SFT
# 
# Default configuration: Audio-Visual SFT (--train_qformer --train_proj with LoRA)
# Based on README step 4: audio-visual SFT
#
# IMPORTANT: Do NOT use --train_audio for AV-SFT stage!
# - Audio Alignment (step 3): --train_qformer --train_audio (NO LoRA, NO train_proj)
# - Audio-Visual SFT (step 4): --train_qformer --train_proj (NO train_audio, WITH LoRA)
#
# To use for Audio Alignment (step 3), add: --train_audio --no_train_proj --no_lora
# Example: bash train2.sh --train_audio --no_train_proj --no_lora --run_name audio_alignment --save_steps 5000
#
# Default AV-SFT params: --train_qformer --train_proj --use_lora --max_frames 768 --max_pixels 61250 --interval 0.1

cd "$(cd $(dirname $0); pwd)/.."

# Set default environment variables for distributed training (if not set)
export ARNOLD_WORKER_GPU=${ARNOLD_WORKER_GPU:-2}
export ARNOLD_WORKER_NUM=${ARNOLD_WORKER_NUM:-1}
export ARNOLD_ID=${ARNOLD_ID:-0}
export METIS_WORKER_0_HOST=${METIS_WORKER_0_HOST:-127.0.0.1}

# Stage 2 Training (Audio-Visual SFT) Default Parameters
# Based on README: audio-visual SFT uses --train_qformer --train_proj with LoRA
DATASET=preprocess_dataset/vAnnt_merge.json
MODEL=Qwen2.5-VL-7B-Instruct
MODEL_BASE=Qwen2.5-VL-7B-Instruct
LR=2e-5
BS=1
ACCUM_STEPS=1
RUN_NAME="av_sft"
DEEPSPEED=2
TRAIN_LLM=False
TRAIN_PROJ=True  # Stage 2 AV-SFT: Enable projection training by default
TRAIN_ENC=False
TRAIN_AUDIO=False  # Stage 2 AV-SFT: Do NOT train audio encoder (only train QFormer + Proj)
TRAIN_QFORMER=True  # Stage 2 AV-SFT: Enable QFormer training by default
EPOCH=5  # Stage 2: Default 5 epochs
MAX_PIXELS=61250  # Stage 2: Recommended max_pixels (768 frames)
MIN_PIXELS=784
SAVE_STEPS=2000  # Stage 2 AV-SFT: Default save_steps (from README)
MIN_FRAMES=64
MAX_FRAMES=768  # Stage 2: Recommended max_frames for audio-visual SFT
INTERVAL=0.1  # Stage 2: Recommended interval for audio-visual SFT
USE_LORA=True  # Stage 2 AV-SFT: Use LoRA by default (from README)
LORA_R=128
LORA_ALPHA=256
LORA_DROPOUT=0.05
LORA_CKPT=No
TRAIN_TYPE=sft
NUM_WORKER=16  # 增加到16以加速数据加载，减少GPU等待时间（可通过--num_worker覆盖）
NO_AUDIO=False
ENABLE_GPU_MONITOR=True  # GPU 监控开关（默认开启）
GPU_MONITOR_INTERVAL=10  # 监控间隔（秒），默认10秒，减少开销


mkdir -p dataset

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift ;;
        --model_base) MODEL_BASE="$2"; shift ;;
        --lr) LR="$2"; shift ;;
        --run_name) RUN_NAME="$2"; shift ;;
        --bs) BS="$2"; shift ;;
        --accum_steps) ACCUM_STEPS="$2"; shift ;;
        --dataset) DATASET="$2"; shift ;;
        --deepspeed) DEEPSPEED="$2"; shift ;;
        --train_llm) TRAIN_LLM=True ;;
        --train_proj) TRAIN_PROJ=True ;;
        --no_train_proj) TRAIN_PROJ=False ;;
        --train_enc) TRAIN_ENC=True ;;
        --train_audio) TRAIN_AUDIO=True ;;
        --no_train_audio) TRAIN_AUDIO=False ;;
        --train_qformer) TRAIN_QFORMER=True ;;
        --no_train_qformer) TRAIN_QFORMER=False ;;
        --max_pixels) MAX_PIXELS="$2"; shift ;;
        --min_pixels) MIN_PIXELS="$2"; shift ;;
        --epoch) EPOCH="$2"; shift ;;
        --save_steps) SAVE_STEPS="$2"; shift ;;
        --min_frames) MIN_FRAMES="$2"; shift ;;
        --max_frames) MAX_FRAMES="$2"; shift ;;
        --interval) INTERVAL="$2"; shift ;;
        --use_lora) USE_LORA=True ;;
        --no_lora) USE_LORA=False ;;
        --lora_r) LORA_R="$2"; shift ;;
        --lora_alpha) LORA_ALPHA="$2"; shift ;;
        --lora_dropout) LORA_DROPOUT="$2"; shift ;;
        --lora_ckpt) LORA_CKPT="$2"; shift ;;
        --train_type) TRAIN_TYPE="$2"; shift ;;
        --num_worker) NUM_WORKER="$2"; shift ;;
        --no_audio) NO_AUDIO=True ;;
        --disable_gpu_monitor) ENABLE_GPU_MONITOR=False ;;
        --gpu_monitor_interval) GPU_MONITOR_INTERVAL="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# GPU 显存监控设置（可选，默认开启）
MONITOR_PID=""
if [ "$ENABLE_GPU_MONITOR" = "True" ]; then
    GPU_MONITOR_LOG="/output/${RUN_NAME}/gpu_monitor.log"
    mkdir -p "/output/${RUN_NAME}"
    
    # 启动 GPU 显存监控（后台运行，低开销模式）
    start_gpu_monitor() {
        echo "=========================================="
        echo "启动 GPU 显存监控（间隔: ${GPU_MONITOR_INTERVAL}秒）..."
        echo "监控日志将保存到: $GPU_MONITOR_LOG"
        echo "提示: 使用 --disable_gpu_monitor 可关闭监控"
        echo "=========================================="
        
        # 启动监控进程（低开销：只记录关键信息，降低频率）
        (
            while true; do
                timestamp=$(date '+%Y-%m-%d %H:%M:%S')
                # 只记录关键信息：显存使用、GPU利用率（减少I/O开销）
                nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | \
                    awk -v ts="$timestamp" '{printf "[%s] GPU %s: %s/%s MB, Util: %s%%\n", ts, $1, $2, $3, $4}' >> "$GPU_MONITOR_LOG"
                sleep ${GPU_MONITOR_INTERVAL}
            done
        ) &
        MONITOR_PID=$!
        echo "GPU 监控进程 PID: $MONITOR_PID"
        echo "实时查看监控: tail -f $GPU_MONITOR_LOG"
        echo "=========================================="
    }
    
    # 停止 GPU 监控
    stop_gpu_monitor() {
        if [ ! -z "$MONITOR_PID" ]; then
            echo ""
            echo "=========================================="
            echo "停止 GPU 显存监控 (PID: $MONITOR_PID)..."
            kill $MONITOR_PID 2>/dev/null
            wait $MONITOR_PID 2>/dev/null
            echo "GPU 监控已停止"
            echo "监控日志已保存到: $GPU_MONITOR_LOG"
            echo "=========================================="
        fi
    }
    
    # 设置退出时清理监控进程
    trap stop_gpu_monitor EXIT INT TERM
    
    # 启动监控
    start_gpu_monitor
    
    # 等待一下确保监控进程启动
    sleep 0.5
fi

torchrun --nproc_per_node=${ARNOLD_WORKER_GPU} --nnodes="${ARNOLD_WORKER_NUM}" --node_rank="${ARNOLD_ID}" --master_addr="${METIS_WORKER_0_HOST}" --master_port=12396 \
    qwenvl/train/train_qwen.py \
        --deepspeed scripts/zero${DEEPSPEED}.json \
        --model_name_or_path "$MODEL" \
        --dataset_use $DATASET \
        --tune_mm_vision $TRAIN_ENC \
        --tune_mm_mlp $TRAIN_PROJ \
        --tune_mm_llm $TRAIN_LLM \
        --bf16 \
        --output_dir /output/$RUN_NAME \
        --num_train_epochs $EPOCH \
        --per_device_train_batch_size $BS \
        --gradient_accumulation_steps $ACCUM_STEPS \
        --max_pixels $MAX_PIXELS \
        --min_pixels $MIN_PIXELS \
        --video_max_frame_pixels $MAX_PIXELS \
        --video_min_frame_pixels $MIN_PIXELS \
        --eval_strategy "no" \
        --save_strategy "steps" \
        --save_steps $SAVE_STEPS \
        --save_total_limit 5 \
        --learning_rate $LR \
        --weight_decay 0 \
        --warmup_ratio 0.03 \
        --max_grad_norm 1 \
        --lr_scheduler_type "cosine" \
        --logging_steps 1 \
        --model_max_length 131072 \
        --gradient_checkpointing True \
        --dataloader_num_workers $NUM_WORKER \
        --run_name $RUN_NAME \
        --report_to none \
        --video_min_frames $MIN_FRAMES \
        --video_max_frames $MAX_FRAMES \
        --base_interval $INTERVAL \
        --model_base $MODEL_BASE \
        --use_lora $USE_LORA \
        --lora_r $LORA_R \
        --lora_alpha $LORA_ALPHA \
        --lora_dropout $LORA_DROPOUT \
        --lora_ckpt $LORA_CKPT \
        --train_type $TRAIN_TYPE \
        --tune_mm_audio $TRAIN_AUDIO \
        --tune_mm_qformer $TRAIN_QFORMER \
        --no_audio $NO_AUDIO 

