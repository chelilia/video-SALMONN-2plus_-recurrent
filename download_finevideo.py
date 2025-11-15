import os
from pathlib import Path
import json

# 配置代理（自动检测 Clash 代理）
def setup_proxy():
    """自动配置代理设置"""
    # 常见的代理端口
    proxy_ports = [7897, 7890, 1080, 8080, 10808, 8888]
    
    # 如果已经设置了代理环境变量，直接使用
    if os.environ.get('HTTP_PROXY') or os.environ.get('HTTPS_PROXY'):
        print(f"使用已配置的代理: HTTP_PROXY={os.environ.get('HTTP_PROXY')}, HTTPS_PROXY={os.environ.get('HTTPS_PROXY')}")
        return
    
    # 尝试检测可用的代理端口
    import socket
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
                print(f"✓ 自动检测到代理端口 {port}，已配置代理: {proxy_url}")
                return
        except:
            continue
    
    print("⚠️  未检测到代理，将尝试直接连接（可能失败）")

# 设置代理
setup_proxy()

try:
    from datasets import load_dataset
except ImportError:
    print("错误: 需要安装 datasets 库")
    print("运行: pip install datasets")
    exit(1)

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("警告: 需要安装 huggingface_hub 库（用于完整下载）")
    print("运行: pip install huggingface_hub")
    snapshot_download = None

# 设置下载目录到 data 目录下
script_dir = Path(__file__).parent
data_dir = script_dir / 'data'
finevideo_dir = data_dir / 'finevideo'

# 创建输出目录
finevideo_dir.mkdir(parents=True, exist_ok=True)
videos_dir = finevideo_dir / 'videos'
metadata_dir = finevideo_dir / 'metadata'
videos_dir.mkdir(exist_ok=True)
metadata_dir.mkdir(exist_ok=True)

print(f"FineVideo 数据集将下载到: {finevideo_dir}")
print(f"视频文件: {videos_dir}")
print(f"元数据文件: {metadata_dir}")

# 测试网络连接
print("\n测试网络连接...")
try:
    import requests
    proxies = {
        'http': os.environ.get('HTTP_PROXY'),
        'https': os.environ.get('HTTPS_PROXY')
    } if os.environ.get('HTTP_PROXY') else None
    
    # 测试连接到 HuggingFace
    r = requests.get('https://huggingface.co', timeout=10, proxies=proxies)
    print(f"✓ 可以连接到 HuggingFace (状态码: {r.status_code})")
except Exception as e:
    print(f"✗ 无法连接到 HuggingFace: {e}")
    print("\n请检查:")
    print("1. Clash 代理是否正常运行")
    print("2. 代理端口是否正确（当前检测到: 7897）")
    print("3. 是否需要手动设置代理: export HTTP_PROXY=http://127.0.0.1:7897")
    exit(1)

# 检查 HuggingFace 登录状态
print("\n检查 HuggingFace 登录状态...")
try:
    from huggingface_hub import whoami
    try:
        user_info = whoami()
        print(f"✓ 已登录 HuggingFace: {user_info.get('name', 'Unknown')}")
    except Exception as e:
        print(f"⚠️  未登录 HuggingFace: {e}")
        print("\n需要登录才能访问 FineVideo 数据集")
        print("运行登录脚本: python login_huggingface.py")
        print("或手动登录: hf auth login")
        
        # 询问是否现在登录
        login_now = input("\n是否现在登录？(y/n，默认n): ").strip().lower()
        if login_now == 'y':
            try:
                from huggingface_hub import login
                print("\n获取 Token:")
                print("1. 访问 https://huggingface.co/settings/tokens")
                print("2. 点击 'New token' 创建新 token")
                print("3. 选择 'Read' 权限")
                print("4. 复制生成的 token")
                token = input("\n请输入您的 Token: ").strip()
                if token:
                    login(token=token)
                    print("✓ 登录成功！")
                else:
                    print("未输入 Token，退出")
                    exit(1)
            except Exception as login_error:
                print(f"登录失败: {login_error}")
                print("请运行: python login_huggingface.py")
                exit(1)
        else:
            exit(1)
except ImportError:
    print("⚠️  huggingface_hub 未安装，跳过登录检查")

# 选择下载方式
download_mode = input("\n选择下载方式:\n1. 流式下载（按需下载，推荐）\n2. 完整下载（600GB，需要很长时间）\n3. 仅下载元数据（不下载视频）\n请输入选项 (1/2/3，默认1): ").strip() or "1"

if download_mode == "1":
    print("\n使用流式下载模式（按需下载）...")
    print("注意: 流式模式下，视频会在访问时自动下载")
    
    # 流式加载数据集
    dataset = load_dataset(
        "HuggingFaceFV/finevideo", 
        split="train", 
        streaming=True
    )
    
    # 询问下载数量
    max_samples = input("\n要下载多少个样本？(直接回车下载全部，或输入数字): ").strip()
    max_samples = int(max_samples) if max_samples.isdigit() else None
    
    print(f"\n开始下载...")
    for idx, sample in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break
        
        # 保存视频
        video_filename = videos_dir / f"sample_{idx:06d}.mp4"
        with open(video_filename, 'wb') as video_file:
            video_file.write(sample['mp4'])
        
        # 保存元数据
        json_filename = metadata_dir / f"sample_{idx:06d}.json"
        with open(json_filename, 'w', encoding='utf-8') as json_file:
            json.dump(sample['json'], json_file, ensure_ascii=False, indent=2)
        
        if (idx + 1) % 10 == 0:
            print(f"已下载 {idx + 1} 个样本...")
    
    print(f"\n✓ 下载完成！共下载 {idx + 1} 个样本")

elif download_mode == "2":
    if snapshot_download is None:
        print("错误: 需要安装 huggingface_hub 库")
        print("运行: pip install huggingface_hub")
        exit(1)
    
    print("\n使用完整下载模式（下载整个数据集，约600GB）...")
    print("警告: 这将下载所有 43,751 个视频，可能需要很长时间和大量存储空间")
    confirm = input("确认继续？(yes/no): ").strip().lower()
    
    if confirm == "yes":
        print("\n开始完整下载...")
        # 使用 huggingface_hub 下载整个数据集
        snapshot_download(
            repo_id="HuggingFaceFV/finevideo",
            repo_type="dataset",
            local_dir=str(finevideo_dir),
            local_dir_use_symlinks=False
        )
        print("\n✓ 完整下载完成！")
    else:
        print("已取消下载")

elif download_mode == "3":
    print("\n仅下载元数据（不下载视频文件）...")
    
    # 流式加载，只保存元数据
    dataset = load_dataset(
        "HuggingFaceFV/finevideo", 
        split="train", 
        streaming=True
    )
    
    max_samples = input("\n要下载多少个样本的元数据？(直接回车下载全部): ").strip()
    max_samples = int(max_samples) if max_samples.isdigit() else None
    
    print(f"\n开始下载元数据...")
    for idx, sample in enumerate(dataset):
        if max_samples and idx >= max_samples:
            break
        
        # 只保存元数据
        json_filename = metadata_dir / f"sample_{idx:06d}.json"
        with open(json_filename, 'w', encoding='utf-8') as json_file:
            json.dump(sample['json'], json_file, ensure_ascii=False, indent=2)
        
        if (idx + 1) % 100 == 0:
            print(f"已下载 {idx + 1} 个样本的元数据...")
    
    print(f"\n✓ 元数据下载完成！共下载 {idx + 1} 个样本的元数据")

else:
    print("无效的选项")

print(f"\n数据集位置: {finevideo_dir}")
print(f"视频文件: {videos_dir}")
print(f"元数据文件: {metadata_dir}")

