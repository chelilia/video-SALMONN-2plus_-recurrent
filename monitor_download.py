#!/usr/bin/env python3
"""监控 FineVideo 数据集下载进度"""

import time
from pathlib import Path

target_dir = Path("/media/chelili/Elements/video-salmonn/finevideo/data")

print("监控下载进度...")
print("按 Ctrl+C 停止监控\n")

last_count = 0
last_size = 0

try:
    while True:
        if target_dir.exists():
            files = list(target_dir.glob("*.parquet"))
            current_count = len(files)
            current_size = sum(f.stat().st_size for f in files) / 1024 / 1024 / 1024
            
            if current_count > last_count or abs(current_size - last_size) > 0.1:
                print(f"[{time.strftime('%H:%M:%S')}] 文件数: {current_count}/1357 ({current_count/1357*100:.1f}%), "
                      f"大小: {current_size:.2f} GB, "
                      f"新增: {current_count - last_count} 个文件")
                last_count = current_count
                last_size = current_size
            else:
                print(f"[{time.strftime('%H:%M:%S')}] 等待中... (当前: {current_count} 个文件, {current_size:.2f} GB)")
        
        time.sleep(10)  # 每10秒检查一次
        
except KeyboardInterrupt:
    print("\n监控停止")
    if target_dir.exists():
        files = list(target_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in files) / 1024 / 1024 / 1024
        print(f"\n最终状态: {len(files)} 个文件, {total_size:.2f} GB")

