import sys
import os
import torch

# #######################################
# 只做2件事：1. 解决模块路径 2. 适配model.module
# #######################################
# 1. 强制添加根路径，彻底解决 No module named 'qwenvl'
root_dir = '/workspace/video-SALMONN-2-main/video_SALMONN2_plus'
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
print(f'=== 已添加根路径到Python搜索路径 ===', file=sys.stderr)

# 2. 替换DeepSpeed的initialize，只加module属性（无其他逻辑）
import deepspeed
original_ds_initialize = deepspeed.initialize

def simple_initialize(model, optimizer=None, **kwargs):
    # 调用原生DeepSpeed初始化
    ds_model, ds_optimizer, _, _ = original_ds_initialize(model=model, optimizer=optimizer,** kwargs)
    # 只做一件事：给模型加module属性
    if not hasattr(ds_model, 'module'):
        ds_model.module = ds_model
        print(f'=== 已添加model.module属性 ===', file=sys.stderr)
    return (ds_model, ds_optimizer, None, None)

deepspeed.initialize = simple_initialize

# 3. 直接执行原脚本（用execfile，最原生的方式）
script_path = '/workspace/video-SALMONN-2-main/video_SALMONN2_plus/qwenvl/train/train_qwen.py'
print(f'=== 开始执行原脚本: {script_path} ===', file=sys.stderr)

# 用execfile执行（比exec更稳定，保留脚本原有环境）
exec(open(script_path).read(), globals())
