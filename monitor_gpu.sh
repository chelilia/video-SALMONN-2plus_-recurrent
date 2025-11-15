#!/bin/bash
# 监控 GPU 显存使用情况

# 方法1: 使用 watch 持续监控（每2秒刷新一次）
# watch -n 2 nvidia-smi

# 方法2: 使用 nvidia-smi 的循环模式（每1秒刷新一次）
# nvidia-smi -l 1

# 方法3: 只显示显存使用情况（更简洁）
# watch -n 1 'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv'

# 方法4: 使用 gpustat（如果已安装，更美观）
# watch -n 1 gpustat

# 方法5: 保存到文件（用于后续分析）
# nvidia-smi -l 1 > gpu_monitor.log

echo "GPU 显存监控方法："
echo "1. 实时监控（推荐）: watch -n 1 'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv'"
echo "2. 完整信息: nvidia-smi -l 1"
echo "3. 保存日志: nvidia-smi -l 1 > gpu_monitor.log"
echo ""
echo "当前 GPU 状态："
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

