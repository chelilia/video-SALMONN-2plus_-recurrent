
import torch
import shutil
import sys
import os
# 项目根目录（容器内的路径，即 qwenvl 所在的目录）
PROJECT_ROOT = "/workspace/video-SALMONN-2-main/video_SALMONN2_plus"  # 请根据实际挂载路径调整

# 将项目根目录添加到 Python 搜索路径
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from qwenvl.model.modeling_qwen2_5_vl import video_SALMONN2_plus
from transformers import AutoTokenizer, AutoModelForSpeechSeq2Seq

# ==================== 仅修改路径部分（适配容器挂载）====================
# 容器内的原始模型路径（对应服务器挂载的Qwen2.5-VL模型目录）
path_in = "/original_model"
# 容器内的输出路径（融合后的模型将保存在这里）
path_to_save = "/output_model"
# 容器内的Whisper模型路径（对应服务器挂载的Whisper模型目录）
model_id = "/whisper_model"

# ==================== 以下代码完全不变 ====================
tokenizer = AutoTokenizer.from_pretrained(
    path_in,
    model_max_length=131072,
    padding_side="right",
    use_fast=False,
)

tokenizer.add_tokens(["<|audio_pad|>"])
# 
tokenizer.save_pretrained(path_to_save)

attn_implementation="flash_attention_2"

model = video_SALMONN2_plus.from_pretrained(
    path_in,
    attn_implementation=attn_implementation,
    torch_dtype=(torch.bfloat16),
)

# Align to local Whisper path (downloaded model directory)
whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, torch_dtype=torch.bfloat16
)

for k, v in model.audio.named_parameters():
    if k in whisper_model.model.encoder.state_dict() and v.shape == whisper_model.model.encoder.state_dict()[k].shape:
        v.data = whisper_model.model.encoder.state_dict()[k].data
    else:
        print(k)

model.audio.q_tokens.data.normal_(mean=0.0, std=0.02)

model.save_pretrained(path_to_save)

shutil.copy(
    f"{path_in}/chat_template.json",
    f"{path_to_save}/chat_template.json"
)

shutil.copy(
    f"{path_in}/preprocessor_config.json",
    f"{path_to_save}/preprocessor_config.json"
)
