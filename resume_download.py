#!/usr/bin/env python3
"""继续下载 FineVideo 数据集（断点续传）"""

import os
from pathlib import Path
import json
import socket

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
                print(f"✓ 已配置代理: {proxy_url}")
                return
        except:
            continue

setup_proxy()

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("错误: 需要安装 huggingface_hub 库")
    print("运行: pip install huggingface_hub")
    exit(1)

# 设置下载目录
script_dir = Path(__file__).parent
finevideo_dir = script_dir / 'data' / 'finevideo'

print("="*60)
print("FineVideo 数据集断点续传")
print("="*60)

# 检查已下载的文件
data_dir = finevideo_dir / 'data'
if data_dir.exists():
    downloaded = list(data_dir.glob("*.parquet"))
    total_size = sum(f.stat().st_size for f in downloaded)
    print(f"\n已下载: {len(downloaded)} 个文件")
    print(f"已下载大小: {total_size / 1024 / 1024 / 1024:.2f} GB")

# 检查磁盘空间
import shutil
stat = shutil.disk_usage(finevideo_dir)
print(f"\n磁盘空间:")
print(f"  可用: {stat.free / 1024 / 1024 / 1024:.2f} GB")

if stat.free < 10 * 1024 * 1024 * 1024:  # 小于 10GB
    print("\n⚠️  警告: 可用空间不足 10GB，可能无法完成下载")
    print("数据集总大小约 600GB，建议至少保留 650GB 空间")
    confirm = input("是否继续？(y/n): ").strip().lower()
    if confirm != 'y':
        exit(0)

print("\n开始继续下载...")
print("注意: snapshot_download 会自动跳过已下载的文件")

try:
    # 使用 resume_download=True 继续下载
    snapshot_download(
        repo_id="HuggingFaceFV/finevideo",
        repo_type="dataset",
        local_dir=str(finevideo_dir),
        local_dir_use_symlinks=False,
        resume_download=True  # 断点续传
    )
    print("\n✓ 下载完成！")
except Exception as e:
    print(f"\n下载过程中出现错误: {e}")
    print("\n这可能是正常的，因为:")
    print("1. 网络连接问题（会自动重试）")
    print("2. 磁盘空间不足（需要清理空间）")
    print("3. 可以再次运行此脚本继续下载")
    
    # 检查最终状态
    if data_dir.exists():
        downloaded = list(data_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in downloaded)
        print(f"\n当前已下载: {len(downloaded)} 个文件, {total_size / 1024 / 1024 / 1024:.2f} GB")

print(f"\n数据位置: {finevideo_dir}")

