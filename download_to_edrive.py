#!/usr/bin/env python3
"""下载 FineVideo 数据集到 E 盘（断点续传）"""

import os
from pathlib import Path
import socket

# 配置代理
def setup_proxy():
    proxy_ports = [7897, 7890, 1080, 8080, 10808, 8888]
    if os.environ.get('HTTP_PROXY'):
        print(f"使用已配置的代理: {os.environ.get('HTTP_PROXY')}")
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
    print("⚠️  未检测到代理")

setup_proxy()

try:
    from huggingface_hub import snapshot_download, HfApi
except ImportError:
    print("错误: 需要安装 huggingface_hub 库")
    print("运行: pip install huggingface_hub")
    exit(1)

# E 盘路径
target_dir = Path("/media/chelili/Elements/video-salmonn/finevideo")

print("="*60)
print("FineVideo 数据集下载到 E 盘")
print("="*60)
print(f"目标目录: {target_dir}")

# 检查目录是否存在
if not target_dir.exists():
    print(f"\n创建目标目录: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)

# 检查已下载的文件
data_dir = target_dir / 'data'
downloaded_files = set()
if data_dir.exists():
    downloaded = list(data_dir.glob("*.parquet"))
    if downloaded:
        total_size = sum(f.stat().st_size for f in downloaded)
        # 提取文件编号，用于后续比较
        import re
        for f in downloaded:
            match = re.search(r'(\d+)', f.name)
            if match:
                downloaded_files.add(int(match.group(1)))
        
        print(f"\n已下载文件: {len(downloaded)} 个")
        print(f"已下载大小: {total_size / 1024 / 1024 / 1024:.2f} GB")
        if downloaded_files:
            print(f"文件编号范围: {min(downloaded_files)} - {max(downloaded_files)}")
    else:
        print("\n未找到已下载的文件")
else:
    print("\n数据目录不存在，将创建")
    data_dir.mkdir(parents=True, exist_ok=True)

# 检查磁盘空间
import shutil
try:
    stat = shutil.disk_usage(target_dir)
    print(f"\nE 盘空间:")
    print(f"  总空间: {stat.total / 1024 / 1024 / 1024:.2f} GB")
    print(f"  已用: {stat.used / 1024 / 1024 / 1024:.2f} GB")
    print(f"  可用: {stat.free / 1024 / 1024 / 1024:.2f} GB")
    
    if stat.free < 400 * 1024 * 1024 * 1024:  # 小于 400GB
        print("\n⚠️  警告: 可用空间可能不足，数据集总大小约 600GB")
        print(f"   当前可用: {stat.free / 1024 / 1024 / 1024:.2f} GB")
        print(f"   预计需要: ~345 GB（剩余部分）")
except Exception as e:
    print(f"无法检查磁盘空间: {e}")

# 测试网络连接（增加重试和超时时间）
print("\n测试网络连接...")
import requests
proxies = {
    'http': os.environ.get('HTTP_PROXY'),
    'https': os.environ.get('HTTPS_PROXY')
} if os.environ.get('HTTP_PROXY') else None

max_retries = 3
connected = False
for i in range(max_retries):
    try:
        r = requests.get('https://huggingface.co', timeout=30, proxies=proxies)
        print(f"✓ 可以连接到 HuggingFace (状态码: {r.status_code})")
        connected = True
        break
    except Exception as e:
        if i < max_retries - 1:
            print(f"  连接失败，重试 {i+1}/{max_retries}... ({e})")
            import time
            time.sleep(2)
        else:
            print(f"⚠️  无法连接到 HuggingFace: {e}")
            print("  但将继续尝试下载（可能是临时网络问题）")
            # 不退出，让下载过程自己处理网络问题

# 检查登录状态
print("\n检查 HuggingFace 登录状态...")
try:
    from huggingface_hub import whoami
    try:
        user_info = whoami()
        print(f"✓ 已登录: {user_info.get('name', 'Unknown')}")
    except Exception as e:
        print(f"⚠️  未登录: {e}")
        print("运行: python login_huggingface.py")
        exit(1)
except ImportError:
    print("⚠️  huggingface_hub 未安装")

print("\n" + "="*60)
print("开始下载（断点续传）...")
print("="*60)

# 先获取远程文件列表，检查哪些文件需要下载
print("\n检查远程文件列表...")
parquet_files = None
total_files = None
max_retries = 3
for i in range(max_retries):
    try:
        api = HfApi()
        repo_files = api.list_repo_files(
            repo_id="HuggingFaceFV/finevideo",
            repo_type="dataset"
        )
        
        # 过滤出 parquet 文件
        parquet_files = [f for f in repo_files if f.endswith('.parquet')]
        total_files = len(parquet_files)
        
        print(f"远程总文件数: {total_files}")
        print(f"本地已下载: {len(downloaded_files)} 个")
        
        if downloaded_files:
            missing_count = total_files - len(downloaded_files)
            print(f"还需下载: {missing_count} 个文件")
            print(f"进度: {len(downloaded_files)}/{total_files} ({len(downloaded_files)/total_files*100:.1f}%)")
        else:
            print(f"需要下载全部 {total_files} 个文件")
        break
        
    except Exception as e:
        if i < max_retries - 1:
            print(f"  获取文件列表失败，重试 {i+1}/{max_retries}... ({e})")
            import time
            time.sleep(3)
        else:
            print(f"⚠️  无法获取远程文件列表: {e}")
            print("  将使用 snapshot_download 自动检测...")
            print(f"  根据文件名模式，预计总文件数: 1357")
            total_files = 1357  # 根据文件名 train-xxxxx-of-01357.parquet 推断

print("\n注意:")
if downloaded_files:
    print(f"  - 会自动跳过已下载的文件（{len(downloaded_files)} 个）")
    if total_files:
        print(f"  - 预计还需下载 ~{total_files - len(downloaded_files)} 个文件")
else:
    print("  - 将下载所有文件")
print("  - SSL 错误和重试是正常的，会自动处理")
print("  - 下载可能需要较长时间，请耐心等待")
print()

try:
    # 使用 snapshot_download 下载，会自动跳过已存在的文件
    # 添加 ignore_patterns 来避免下载不需要的文件（如果有）
    snapshot_download(
        repo_id="HuggingFaceFV/finevideo",
        repo_type="dataset",
        local_dir=str(target_dir),
        # 明确启用断点续传
        resume_download=True
    )
    print("\n" + "="*60)
    print("✓ 下载完成！")
    print("="*60)
    
    # 检查最终下载的文件
    if data_dir.exists():
        final_files = list(data_dir.glob("*.parquet"))
        final_size = sum(f.stat().st_size for f in final_files)
        
        # 提取文件编号
        import re
        final_file_nums = set()
        for f in final_files:
            match = re.search(r'(\d+)', f.name)
            if match:
                final_file_nums.add(int(match.group(1)))
        
        print(f"\n最终统计:")
        print(f"  文件数: {len(final_files)}")
        if total_files:
            print(f"  进度: {len(final_files)}/{total_files} ({len(final_files)/total_files*100:.1f}%)")
        print(f"  总大小: {final_size / 1024 / 1024 / 1024:.2f} GB")
        if final_file_nums:
            print(f"  文件编号范围: {min(final_file_nums)} - {max(final_file_nums)}")
        
except KeyboardInterrupt:
    print("\n\n下载被用户中断")
    if data_dir.exists():
        downloaded = list(data_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in downloaded)
        print(f"\n当前已下载: {len(downloaded)} 个文件, {total_size / 1024 / 1024 / 1024:.2f} GB")
        print("可以再次运行此脚本继续下载")
        
except Exception as e:
    print(f"\n下载过程中出现错误: {e}")
    import traceback
    traceback.print_exc()
    
    # 检查当前状态
    if data_dir.exists():
        downloaded = list(data_dir.glob("*.parquet"))
        if downloaded:
            total_size = sum(f.stat().st_size for f in downloaded)
            print(f"\n当前已下载: {len(downloaded)} 个文件, {total_size / 1024 / 1024 / 1024:.2f} GB")
            print("可以再次运行此脚本继续下载")

print(f"\n数据位置: {target_dir}")

