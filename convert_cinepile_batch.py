#!/usr/bin/env python3
"""
批量处理 CinePile 数据集并传输到服务器（基于 finevideo 逻辑）

CinePile 数据集特点：
- parquet 格式（无需解压）
- 包含 YouTube 视频链接（需要下载视频）
- 训练集：~300,000 条
- 测试集：~5,000 条

处理流程：
1. 从 HuggingFace 下载 parquet 文件（或使用本地已下载的）
2. 读取 parquet 文件，提取 YouTube 链接
3. 使用 yt-dlp 下载视频
4. 批量传输到服务器
5. 生成训练 JSON
"""

import json
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
import argparse
import subprocess
import tempfile
import shutil
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import re
import socket

# 设置代理（如果需要）
def setup_proxy():
    """设置代理"""
    if os.environ.get('HTTP_PROXY'):
        print(f"✓ 使用已设置的代理: {os.environ.get('HTTP_PROXY')}")
        return
    
    proxy_ports = [7897, 7890, 1080, 8080, 10808, 8888]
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
                print(f"✓ 检测到代理: {proxy_url}")
                return
        except:
            continue
    print("⚠️  未检测到代理，将尝试直接连接（可能需要代理）")

setup_proxy()

# 复用 finevideo 的传输函数（如果可用）
try:
    from convert_finevideo_batch import (
        build_ssh_base_cmd,
        batch_transfer_rsync,
        batch_transfer_scp,
        get_remote_files_list
    )
except ImportError:
    # 如果导入失败，定义基本函数
    def build_ssh_base_cmd(server_info: dict):
        """构建SSH基础命令"""
        base_cmd = []
        if 'password' in server_info and server_info['password']:
            import subprocess
            sshpass_check = subprocess.run(['which', 'sshpass'], capture_output=True)
            if sshpass_check.returncode == 0:
                base_cmd.extend(['sshpass', '-p', server_info['password']])
        return base_cmd
    
    def batch_transfer_rsync(local_dir: Path, remote_dir: str, server_info: dict, batch_size: int = 50):
        """使用rsync批量传输文件"""
        import subprocess
        remote = f"{server_info['user']}@{server_info['host']}:{remote_dir}"
        ssh_parts = []
        if 'password' in server_info and server_info['password']:
            ssh_parts.extend(['sshpass', '-p', server_info['password']])
        ssh_parts.extend(['ssh', '-o', 'StrictHostKeyChecking=no'])
        ssh_cmd = ' '.join(ssh_parts)
        cmd = ['rsync', '-avz', '--progress', '--partial', '--ignore-existing', f'--rsh={ssh_cmd}', f'{local_dir}/', remote]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        return result.returncode == 0
    
    def batch_transfer_scp(local_files: list, remote_dir: str, server_info: dict, existing_files: set = None):
        """使用scp批量传输文件"""
        import subprocess
        if not local_files:
            return True
        remote = f"{server_info['user']}@{server_info['host']}:{remote_dir}"
        cmd = ['scp', '-o', 'StrictHostKeyChecking=no'] + [str(f) for f in local_files] + [remote]
        if 'password' in server_info and server_info['password']:
            cmd.insert(0, 'sshpass')
            cmd.insert(1, '-p')
            cmd.insert(2, server_info['password'])
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return result.returncode == 0
    
    def get_remote_files_list(remote_dir: str, server_info: dict):
        """获取服务器上已存在的文件列表"""
        import subprocess
        ssh_parts = []
        if 'password' in server_info and server_info['password']:
            ssh_parts.extend(['sshpass', '-p', server_info['password']])
        ssh_parts.extend(['ssh', '-o', 'StrictHostKeyChecking=no'])
        remote_host = f"{server_info['user']}@{server_info['host']}"
        cmd = ssh_parts + [remote_host, f"ls -1 {remote_dir} 2>/dev/null || echo ''"]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                files = set(line.strip() for line in result.stdout.strip().split('\n') if line.strip())
                return files
        except:
            pass
        return set()


def download_youtube_video(url: str, output_path: Path, max_retries: int = 3):
    """使用 yt-dlp 下载 YouTube 视频"""
    if not url or not url.startswith('http'):
        return False
    
    # 检查 yt-dlp 是否安装
    ytdlp_check = subprocess.run(['which', 'yt-dlp'], capture_output=True)
    if ytdlp_check.returncode != 0:
        print("错误: 需要安装 yt-dlp")
        print("运行: pip install yt-dlp")
        return False
    
    for attempt in range(max_retries):
        try:
            cmd = [
                'yt-dlp',
                '-f', 'best[ext=mp4]/best',  # 优先下载 mp4 格式
                '-o', str(output_path),
                '--no-playlist',
                '--quiet',
                '--no-warnings',
                url
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600  # 10分钟超时
            )
            
            if result.returncode == 0 and output_path.exists():
                return True
            elif attempt < max_retries - 1:
                time.sleep(5)  # 重试前等待
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(5)
            else:
                print(f"下载失败: {url[:50]}... 错误: {e}")
    
    return False


def extract_video_id_from_url(url: str):
    """从 YouTube URL 提取视频 ID"""
    patterns = [
        r'youtube\.com/watch\?v=([^&]+)',
        r'youtu\.be/([^?]+)',
        r'youtube\.com/embed/([^?]+)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def get_video_info_from_parquet(parquet_file: Path, start_idx: int, end_idx: int):
    """从 parquet 文件中获取视频信息（只读取需要的列）"""
    try:
        table = pq.read_table(parquet_file, columns=['yt_clip_link', 'question', 'choices', 'answer_key', 'movie_scene'])
    except:
        # 如果列不存在，尝试读取所有列
        table = pq.read_table(parquet_file)
    
    video_info_list = []
    
    for idx in range(start_idx, min(end_idx, len(table))):
        try:
            yt_link = table['yt_clip_link'][idx].as_py() if 'yt_clip_link' in table.column_names else None
            question = table['question'][idx].as_py() if 'question' in table.column_names else ''
            choices = table['choices'][idx].as_py() if 'choices' in table.column_names else []
            answer_key = table['answer_key'][idx].as_py() if 'answer_key' in table.column_names else ''
            movie_scene = table['movie_scene'][idx].as_py() if 'movie_scene' in table.column_names else ''
            
            # 提取视频 ID 作为文件名
            video_id = extract_video_id_from_url(yt_link) if yt_link else None
            if not video_id:
                continue
            
            video_filename = f"{video_id}.mp4"
            
            # 获取所有字段（用于构建训练数据）
            row_data = {}
            for col in table.column_names:
                row_data[col] = table[col][idx].as_py()
            
            video_info_list.append((idx, video_filename, yt_link, row_data))
        except Exception as e:
            print(f"读取视频信息失败 (idx={idx}): {e}")
            continue
    
    return video_info_list


def download_videos_batch(video_info_list: list, temp_dir: Path, existing_files: set = None):
    """批量下载视频"""
    downloaded_files = []
    
    for idx, video_filename, yt_link, row_data in video_info_list:
        # 如果文件已存在，跳过
        if existing_files and video_filename in existing_files:
            downloaded_files.append((temp_dir / video_filename, row_data))
            continue
        
        output_path = temp_dir / video_filename
        
        # 如果本地已存在，跳过下载
        if output_path.exists():
            downloaded_files.append((output_path, row_data))
            continue
        
        # 下载视频
        if download_youtube_video(yt_link, output_path):
            downloaded_files.append((output_path, row_data))
        else:
            print(f"⚠️  下载失败: {video_filename}")
    
    return downloaded_files


def convert_cinepile_batch(
    parquet_dir: Path = None,
    dataset_split: str = "train",
    output_json: Path = None,
    server_info: dict = None,
    remote_video_dir: str = None,
    temp_dir: Path = None,
    max_samples: int = None,
    batch_size: int = 40,
    use_rsync: bool = True,
    parallel_download: int = 4,
    parallel_extract: int = 4,
    use_huggingface: bool = True,  # 是否从 HuggingFace 下载
    use_modelscope: bool = False  # 是否从 ModelScope 下载（精简版）
):
    """批量处理 CinePile 数据集
    
    Args:
        use_huggingface: 从 HuggingFace 下载（完整版，~305,000 个视频）
        use_modelscope: 从 ModelScope 下载（可能是精简版，需要确认）
    """
    
    # 创建临时目录
    if temp_dir is None:
        temp_dir = Path(tempfile.mkdtemp(prefix='cinepile_batch_'))
    else:
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("CinePile 数据集批量处理")
    print("="*60)
    print(f"数据源: {'ModelScope (精简版)' if use_modelscope else 'HuggingFace (完整版)'}")
    print(f"数据集分割: {dataset_split}")
    print(f"临时目录: {temp_dir}")
    if server_info:
        print(f"服务器: {server_info['user']}@{server_info['host']}")
        print(f"远程视频目录: {remote_video_dir}")
    print(f"批量大小: {batch_size} 个文件/批")
    print(f"并行下载线程: {parallel_download}")
    print(f"并行提取线程: {parallel_extract}")
    print("="*60)
    
    # 获取 parquet 文件
    parquet_files = []
    
    if use_modelscope:
        # 从 ModelScope 下载（可能是精简版）
        print("\n从 ModelScope 下载数据集（精简版）...")
        
        try:
            from modelscope.msdatasets import MsDataset
            
            print(f"\n加载 {dataset_split} 数据集...")
            print("提示: ModelScope 版本可能是精简版，包含更少的视频")
            
            dataset = MsDataset.load(
                'swift/cinepile',
                split=dataset_split,
                download_mode='reuse_cache_if_exists'
            )
            
            # 获取数据集大小
            dataset_size = len(dataset)
            print(f"✓ ModelScope 数据集大小: {dataset_size:,} 条")
            
            if dataset_size < 100000:
                print(f"⚠️  这是精简版本！包含 {dataset_size:,} 条数据")
                print(f"   完整版约 300,000 条，精简版减少了 {(1-dataset_size/300000)*100:.1f}%")
            
            # 保存为 parquet 文件
            parquet_file = temp_dir / f"cinepile_{dataset_split}_modelscope.parquet"
            print(f"\n保存为 parquet 文件...")
            
            # 转换为 HuggingFace datasets 格式再保存
            from datasets import Dataset
            hf_dataset = Dataset.from_dict({
                col: [dataset[i][col] for i in range(len(dataset))] 
                for col in dataset[0].keys()
            })
            hf_dataset.to_parquet(str(parquet_file))
            parquet_files = [parquet_file]
            
            print(f"✓ 数据集已保存为 parquet: {parquet_file}")
            
        except ImportError:
            print("✗ 需要安装 modelscope: pip install modelscope")
            print("   或使用 HuggingFace 版本: --use_huggingface")
            return []
        except Exception as e:
            print(f"✗ 从 ModelScope 下载失败: {e}")
            print("\n请检查:")
            print("1. 是否已安装 modelscope: pip install modelscope")
            print("2. 网络连接是否正常")
            print("3. 或尝试使用 HuggingFace 版本")
            return []
    
    elif use_huggingface:
        # 从 HuggingFace 下载
        print("\n从 HuggingFace 下载数据集...")
        
        # 检查 HuggingFace 登录状态
        try:
            from huggingface_hub import whoami
            try:
                user_info = whoami()
                print(f"✓ 已登录 HuggingFace: {user_info.get('name', 'Unknown')}")
            except Exception as e:
                print(f"⚠️  未登录 HuggingFace: {e}")
                print("\n需要登录才能访问 CinePile 数据集")
                print("请运行: hf auth login")
                print("或访问: https://huggingface.co/datasets/tomg-group-umd/cinepile 同意条件")
                return []
        except ImportError:
            print("⚠️  无法检查登录状态（需要 huggingface_hub）")
        
        # 测试网络连接
        print("测试网络连接...")
        try:
            import requests
            proxies = {
                'http': os.environ.get('HTTP_PROXY'),
                'https': os.environ.get('HTTPS_PROXY')
            } if os.environ.get('HTTP_PROXY') else None
            
            r = requests.get('https://huggingface.co', timeout=10, proxies=proxies)
            print(f"✓ 可以连接到 HuggingFace (状态码: {r.status_code})")
        except Exception as e:
            print(f"✗ 无法连接到 HuggingFace: {e}")
            print("\n请检查:")
            print("1. 代理是否正常运行")
            print("2. 是否需要手动设置代理: export HTTP_PROXY=http://127.0.0.1:7897")
            print("3. 网络连接是否正常")
            return []
        
        try:
            from datasets import load_dataset
            
            print(f"\n加载 {dataset_split} 数据集（这可能需要一些时间）...")
            print("提示: 如果卡住，请检查:")
            print("  1. 是否已登录: hf auth login")
            print("  2. 是否已同意条件: https://huggingface.co/datasets/tomg-group-umd/cinepile")
            print("  3. 代理是否正常工作")
            
            # 设置超时和重试
            dataset = load_dataset(
                "tomg-group-umd/cinepile",
                split=dataset_split,
                trust_remote_code=True
            )
            
            # 保存为 parquet 文件
            parquet_file = temp_dir / f"cinepile_{dataset_split}.parquet"
            print(f"\n保存为 parquet 文件...")
            dataset.to_parquet(str(parquet_file))
            parquet_files = [parquet_file]
            
            print(f"✓ 数据集已保存为 parquet: {parquet_file}")
            print(f"  总样本数: {len(dataset):,}")
            print(f"  文件大小: {parquet_file.stat().st_size / 1024 / 1024:.1f} MB")
        except KeyboardInterrupt:
            print("\n⚠️  用户中断下载")
            return []
        except Exception as e:
            print(f"\n❌ 从 HuggingFace 下载失败: {e}")
            print("\n可能的原因:")
            print("1. 未登录 HuggingFace: 运行 hf auth login")
            print("2. 未同意数据集使用条件:")
            print("   访问 https://huggingface.co/datasets/tomg-group-umd/cinepile")
            print("   点击 'Agree and access repository'")
            print("3. 网络连接问题: 检查代理设置")
            print("4. 数据集访问权限问题")
            print("\n建议:")
            print("- 先使用 download_cinepile.py 单独下载数据集")
            print("- 或使用本地 parquet 文件: --parquet_dir <本地目录> --use_huggingface=false")
            return []
    else:
        # 使用本地 parquet 文件
        if parquet_dir is None:
            print("错误: 需要指定 parquet_dir 或使用 use_huggingface=True")
            return []
        
        parquet_files = sorted(parquet_dir.glob('*.parquet'))
        if not parquet_files:
            print(f"错误: 在 {parquet_dir} 中未找到 parquet 文件")
            return []
    
    print(f"\n找到 {len(parquet_files)} 个 parquet 文件")
    
    # 检查服务器上已存在的文件（断点续传）
    existing_files = set()
    if server_info:
        existing_files = get_remote_files_list(remote_video_dir, server_info)
    
    # 如果已有 JSON 文件，加载已处理的数据
    training_data = []
    if output_json and output_json.exists():
        try:
            with open(output_json, 'r', encoding='utf-8') as f:
                training_data = json.load(f)
            print(f"✓ 加载已有 JSON: {len(training_data)} 个样本")
        except Exception as e:
            print(f"⚠️  无法加载已有 JSON: {e}")
    
    total_samples = len(training_data)
    failed_samples = 0
    
    try:
        current_batch_files = []
        current_batch_data = []
        
        for parquet_file in tqdm(parquet_files, desc="处理 parquet 文件"):
            if max_samples and total_samples >= max_samples:
                break
            
            # 获取文件行数
            parquet_file_obj = pq.ParquetFile(parquet_file)
            num_rows = parquet_file_obj.metadata.num_rows
            
            print(f"  处理文件: {parquet_file.name} ({num_rows:,} 行)")
            
            # 第一步：读取视频信息（并行）
            print(f"  读取视频信息...")
            all_video_info = []
            rows_per_thread = max(1, num_rows // parallel_extract)
            
            with ThreadPoolExecutor(max_workers=parallel_extract) as executor:
                futures = []
                for i in range(0, num_rows, rows_per_thread):
                    end_idx = min(i + rows_per_thread, num_rows)
                    future = executor.submit(get_video_info_from_parquet, parquet_file, i, end_idx)
                    futures.append(future)
                
                for future in as_completed(futures):
                    all_video_info.extend(future.result())
            
            print(f"  ✓ 找到 {len(all_video_info)} 个视频链接")
            
            # 过滤出需要下载的文件
            videos_to_download = []
            skipped_count = 0
            
            for idx, video_filename, yt_link, row_data in all_video_info:
                if existing_files and video_filename in existing_files:
                    skipped_count += 1
                    # 文件已存在，直接添加到训练数据
                    training_entry = build_training_entry(video_filename, row_data)
                    if training_entry:
                        current_batch_data.append(training_entry)
                        total_samples += 1
                else:
                    videos_to_download.append((idx, video_filename, yt_link, row_data))
            
            if skipped_count > 0:
                print(f"  ✓ 跳过 {skipped_count} 个已存在的文件")
            
            # 第二步：批量下载视频（并行）
            if videos_to_download:
                print(f"  下载 {len(videos_to_download)} 个视频...")
                downloaded = download_videos_batch(videos_to_download, temp_dir, existing_files)
                
                for video_path, row_data in downloaded:
                    if max_samples and total_samples >= max_samples:
                        break
                    
                    if video_path.exists():
                        current_batch_files.append(video_path)
                        training_entry = build_training_entry(video_path.name, row_data)
                        if training_entry:
                            current_batch_data.append(training_entry)
                            total_samples += 1
                    else:
                        failed_samples += 1
            
            # 当达到批量大小时，批量传输
            if len(current_batch_files) >= batch_size and server_info:
                print(f"\n批量传输 {len(current_batch_files)} 个文件...")
                start_time = time.time()
                
                if use_rsync:
                    success = batch_transfer_rsync(temp_dir, remote_video_dir, server_info, batch_size)
                else:
                    success = batch_transfer_scp(current_batch_files, remote_video_dir, server_info, existing_files)
                
                elapsed = time.time() - start_time
                
                if success:
                    print(f"✓ 批量传输成功！耗时: {elapsed:.1f}秒")
                    training_data.extend(current_batch_data)
                    # 删除已传输的文件
                    for f in current_batch_files:
                        if f.exists():
                            f.unlink()
                    current_batch_files = []
                    current_batch_data = []
                else:
                    print(f"⚠️  批量传输失败，将重试")
                    failed_samples += len(current_batch_files)
                    current_batch_files = []
                    current_batch_data = []
            
            if max_samples and total_samples >= max_samples:
                break
        
        # 传输剩余文件
        if current_batch_files and server_info:
            print(f"\n传输剩余 {len(current_batch_files)} 个文件...")
            if use_rsync:
                success = batch_transfer_rsync(temp_dir, remote_video_dir, server_info, batch_size)
            else:
                success = batch_transfer_scp(current_batch_files, remote_video_dir, server_info, existing_files)
            
            if success:
                training_data.extend(current_batch_data)
                for f in current_batch_files:
                    if f.exists():
                        f.unlink()
            else:
                failed_samples += len(current_batch_files)
        
        # 保存 JSON
        if output_json:
            print(f"\n保存训练数据...")
            output_json.parent.mkdir(parents=True, exist_ok=True)
            with open(output_json, 'w', encoding='utf-8') as f:
                json.dump(training_data, f, ensure_ascii=False, indent=2)
            print(f"✓ JSON 已保存到: {output_json}")
        
    finally:
        # 清理临时目录
        if temp_dir.exists() and temp_dir.name.startswith('cinepile_batch_'):
            shutil.rmtree(temp_dir)
            print(f"✓ 临时目录已清理")
    
    print(f"\n{'='*60}")
    print(f"处理完成！")
    print(f"{'='*60}")
    print(f"总样本数: {len(training_data):,}")
    print(f"成功: {total_samples - failed_samples:,}")
    print(f"失败: {failed_samples}")
    if output_json:
        print(f"JSON 文件: {output_json}")
    
    return training_data


def build_training_entry(video_filename: str, row_data: dict):
    """构建训练数据条目"""
    question = row_data.get('question', '')
    choices = row_data.get('choices', [])
    answer_key = row_data.get('answer_key', '')
    movie_scene = row_data.get('movie_scene', '')
    
    # 构建问题和答案
    if choices and answer_key:
        question_text = question + "\n选项:\n"
        for i, choice in enumerate(choices):
            question_text += f"{chr(65+i)}. {choice}\n"
        answer_text = answer_key
    else:
        question_text = question
        answer_text = answer_key if answer_key else movie_scene
    
    if not question_text or not answer_text:
        return None
    
    return {
        "video": f"/data/stage2/cinepile/{video_filename}",
        "use_audio": True,
        "conversations": [
            {"from": "human", "value": f"<video>\n{question_text}"},
            {"from": "gpt", "value": answer_text}
        ]
    }


def main():
    parser = argparse.ArgumentParser(description='批量处理 CinePile 数据集并传输到服务器')
    parser.add_argument('--parquet_dir', type=str, default=None, help='本地 parquet 文件目录（如果不从 HuggingFace/ModelScope 下载）')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'], help='数据集分割')
    parser.add_argument('--use_huggingface', action='store_true', help='从 HuggingFace 下载数据集（完整版）')
    parser.add_argument('--use_modelscope', action='store_true', help='从 ModelScope 下载数据集（精简版，推荐）')
    parser.add_argument('--server_host', type=str, default=None, help='服务器地址')
    parser.add_argument('--server_user', type=str, default=None, help='服务器用户名')
    parser.add_argument('--server_port', type=int, default=22, help='SSH 端口')
    parser.add_argument('--server_key', type=str, default=None, help='SSH 密钥文件路径')
    parser.add_argument('--server_password', type=str, default=None, help='SSH 密码')
    parser.add_argument('--remote_video_dir', type=str, default=None, help='服务器上的视频存储目录')
    parser.add_argument('--local_json_backup', type=str, required=True, help='本地 JSON 保存路径')
    parser.add_argument('--temp_dir', type=str, default=None, help='临时目录')
    parser.add_argument('--max_samples', type=int, default=None, help='最大样本数')
    parser.add_argument('--batch_size', type=int, default=40, help='批量大小')
    parser.add_argument('--use_rsync', action='store_true', help='使用 rsync')
    parser.add_argument('--parallel_download', type=int, default=4, help='并行下载线程数')
    parser.add_argument('--parallel_extract', type=int, default=4, help='并行提取线程数')
    
    args = parser.parse_args()
    
    # 构建服务器信息
    server_info = None
    if args.server_host:
        server_info = {
            'host': args.server_host,
            'user': args.server_user,
            'port': args.server_port
        }
        
        if args.server_key:
            server_info['key_file'] = args.server_key
        
        if args.server_password:
            server_info['password'] = args.server_password
    
    parquet_dir = Path(args.parquet_dir) if args.parquet_dir else None
    output_json = Path(args.local_json_backup)
    temp_dir = Path(args.temp_dir) if args.temp_dir else None
    
    # 确定数据源（优先 ModelScope，否则 HuggingFace，最后使用本地 parquet）
    use_huggingface = args.use_huggingface and not args.use_modelscope
    use_modelscope = args.use_modelscope
    
    if not use_huggingface and not use_modelscope and not args.parquet_dir:
        print("⚠️  未指定数据源，默认使用 HuggingFace")
        use_huggingface = True
    
    convert_cinepile_batch(
        parquet_dir=parquet_dir,
        dataset_split=args.split,
        output_json=output_json,
        server_info=server_info,
        remote_video_dir=args.remote_video_dir,
        temp_dir=temp_dir,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        use_rsync=args.use_rsync,
        parallel_download=args.parallel_download,
        parallel_extract=args.parallel_extract,
        use_huggingface=use_huggingface,
        use_modelscope=use_modelscope
    )


if __name__ == '__main__':
    main()

