#!/usr/bin/env python3
"""下载 FineVideo 数据集到 E 盘（改进版，显示详细进度）"""

import os
from pathlib import Path
import socket
import time

# 配置代理
def setup_proxy():
    proxy_ports = [7897, 7890, 1080, 8080, 10808, 8888]
    if os.environ.get('HTTP_PROXY'):
        return
    
    for port in proxy_ports:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(('127.0.0.1', port))
            sock.close()
            if result == 0:
                proxy_url = f"http://127.0.0.1:{port}"
                os.environ['HTTP_PROXY'] = proxy_url
                os.environ['HTTPS_PROXY'] = proxy_url
                os.environ['http_proxy'] = proxy_url
                os.environ['https_proxy'] = proxy_url
                return
        except:
            continue

setup_proxy()

try:
    from huggingface_hub import snapshot_download, HfApi
except ImportError:
    print("错误: 需要安装 huggingface_hub 库")
    exit(1)

target_dir = Path("/media/chelili/Elements/video-salmonn/finevideo")
data_dir = target_dir / 'data'

print("="*60)
print("FineVideo 数据集下载到 E 盘（改进版）")
print("="*60)

# 检查已下载文件
if data_dir.exists():
    downloaded = list(data_dir.glob("*.parquet"))
    total_size = sum(f.stat().st_size for f in downloaded) / 1024 / 1024 / 1024
    print(f"\n已下载: {len(downloaded)} 个文件, {total_size:.2f} GB")
else:
    data_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []

# 启动进度监控（在后台线程）
import threading
def monitor_progress():
    while True:
        if data_dir.exists():
            files = list(data_dir.glob("*.parquet"))
            size = sum(f.stat().st_size for f in files) / 1024 / 1024 / 1024
            print(f"\r[进度监控] {len(files)}/1357 文件 ({len(files)/1357*100:.1f}%), {size:.2f} GB", end='', flush=True)
        time.sleep(30)  # 每30秒更新一次

monitor_thread = threading.Thread(target=monitor_progress, daemon=True)
monitor_thread.start()

print("\n开始下载...")
print("注意: snapshot_download 会先检查所有文件，这可能需要几分钟")
print("进度监控每30秒更新一次\n")

try:
    # 使用 snapshot_download，它会自动跳过已存在的文件
    snapshot_download(
        repo_id="HuggingFaceFV/finevideo",
        repo_type="dataset",
        local_dir=str(target_dir),
        max_workers=4  # 限制并发数，避免过多连接
    )
    
    print("\n\n" + "="*60)
    print("✓ 下载完成！")
    print("="*60)
    
    # 最终统计
    if data_dir.exists():
        final_files = list(data_dir.glob("*.parquet"))
        final_size = sum(f.stat().st_size for f in final_files) / 1024 / 1024 / 1024
        print(f"\n最终统计:")
        print(f"  文件数: {len(final_files)}/1357")
        print(f"  总大小: {final_size:.2f} GB")
        
except KeyboardInterrupt:
    print("\n\n下载被用户中断")
    if data_dir.exists():
        files = list(data_dir.glob("*.parquet"))
        size = sum(f.stat().st_size for f in files) / 1024 / 1024 / 1024
        print(f"当前已下载: {len(files)} 个文件, {size:.2f} GB")
        print("可以再次运行此脚本继续下载")
        
except Exception as e:
    print(f"\n下载错误: {e}")
    import traceback
    traceback.print_exc()
    
    if data_dir.exists():
        files = list(data_dir.glob("*.parquet"))
        if files:
            size = sum(f.stat().st_size for f in files) / 1024 / 1024 / 1024
            print(f"\n当前已下载: {len(files)} 个文件, {size:.2f} GB")

print(f"\n数据位置: {target_dir}")

