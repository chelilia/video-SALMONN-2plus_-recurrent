#!/usr/bin/env python3
"""
批量提取 finevideo 数据集并批量传输到服务器（优化版）

优化策略：
1. 批量提取视频到本地临时目录
2. 批量传输（使用rsync或并行scp）
3. 并行处理（多线程）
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


def build_ssh_base_cmd(server_info: dict):
    """构建SSH基础命令"""
    base_cmd = []
    
    if 'password' in server_info and server_info['password']:
        sshpass_check = subprocess.run(['which', 'sshpass'], capture_output=True)
        if sshpass_check.returncode == 0:
            base_cmd.extend(['sshpass', '-p', server_info['password']])
        else:
            print("错误: 需要安装 sshpass")
            return None
    
    if 'port' in server_info:
        base_cmd.extend(['-p', str(server_info['port'])])
    
    if 'key_file' in server_info and server_info['key_file']:
        key_file_path = Path(server_info['key_file']).expanduser()
        if key_file_path.exists():
            base_cmd.extend(['-i', str(key_file_path)])
    
    return base_cmd


def batch_transfer_rsync(local_dir: Path, remote_dir: str, server_info: dict, batch_size: int = 50):
    """使用rsync批量传输文件（更高效，自动跳过已存在的文件）"""
    remote = f"{server_info['user']}@{server_info['host']}:{remote_dir}"
    
    # 构建SSH命令（用于rsync的--rsh选项）
    ssh_parts = []
    
    if 'password' in server_info and server_info['password']:
        sshpass_check = subprocess.run(['which', 'sshpass'], capture_output=True)
        if sshpass_check.returncode == 0:
            ssh_parts.extend(['sshpass', '-p', server_info['password']])
        else:
            print("错误: 需要安装 sshpass")
            return False
    
    ssh_parts.append('ssh')
    ssh_parts.append('-o')
    ssh_parts.append('StrictHostKeyChecking=no')
    
    if 'port' in server_info:
        ssh_parts.extend(['-p', str(server_info['port'])])
    
    if 'key_file' in server_info and server_info['key_file']:
        key_file_path = Path(server_info['key_file']).expanduser()
        if key_file_path.exists():
            ssh_parts.extend(['-i', str(key_file_path)])
    
    ssh_cmd = ' '.join(ssh_parts)
    
    cmd = [
        'rsync',
        '-avz',  # archive, verbose, compress
        '--progress',
        '--partial',  # 支持断点续传
        '--ignore-existing',  # 跳过已存在的文件（断点续传）
        f'--rsh={ssh_cmd}',
        f'{local_dir}/',
        remote
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode == 0:
            return True
        else:
            print(f"rsync传输失败: {result.stderr[:500]}")
            return False
    except Exception as e:
        print(f"rsync传输错误: {e}")
        return False


def batch_transfer_scp(local_files: list, remote_dir: str, server_info: dict, existing_files: set = None):
    """使用scp批量传输多个文件（跳过已存在的文件）"""
    if not local_files:
        return True
    
    # 过滤掉已存在的文件
    if existing_files:
        files_to_transfer = [f for f in local_files if f.name not in existing_files]
        skipped = len(local_files) - len(files_to_transfer)
        if skipped > 0:
            print(f"  跳过 {skipped} 个已存在的文件")
        if not files_to_transfer:
            return True
        local_files = files_to_transfer
    
    ssh_base = build_ssh_base_cmd(server_info)
    if ssh_base is None:
        return False
    
    remote = f"{server_info['user']}@{server_info['host']}:{remote_dir}"
    
    # scp可以一次传输多个文件
    cmd = ['scp', '-o', 'StrictHostKeyChecking=no'] + ssh_base[2:] if len(ssh_base) > 2 else []
    cmd.extend([str(f) for f in local_files])
    cmd.append(remote)
    
    # 如果有sshpass，添加到前面
    if 'password' in server_info and server_info['password']:
        sshpass_check = subprocess.run(['which', 'sshpass'], capture_output=True)
        if sshpass_check.returncode == 0:
            cmd.insert(0, 'sshpass')
            cmd.insert(1, '-p')
            cmd.insert(2, server_info['password'])
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            return True
        else:
            print(f"批量传输失败: {result.stderr[:200]}")
            return False
    except Exception as e:
        print(f"批量传输错误: {e}")
        return False


def get_remote_files_list(remote_dir: str, server_info: dict):
    """获取服务器上已存在的文件列表"""
    print("\n检查服务器上已存在的文件...")
    
    ssh_parts = []
    if 'password' in server_info and server_info['password']:
        sshpass_check = subprocess.run(['which', 'sshpass'], capture_output=True)
        if sshpass_check.returncode == 0:
            ssh_parts.extend(['sshpass', '-p', server_info['password']])
        else:
            print("警告: 未找到 sshpass，无法检查远程文件")
            return set()
    
    ssh_parts.append('ssh')
    ssh_parts.append('-o')
    ssh_parts.append('StrictHostKeyChecking=no')
    
    if 'port' in server_info:
        ssh_parts.extend(['-p', str(server_info['port'])])
    
    if 'key_file' in server_info and server_info['key_file']:
        key_file_path = Path(server_info['key_file']).expanduser()
        if key_file_path.exists():
            ssh_parts.extend(['-i', str(key_file_path)])
    
    remote_host = f"{server_info['user']}@{server_info['host']}"
    cmd = ssh_parts + [remote_host, f"ls -1 {remote_dir} 2>/dev/null || echo ''"]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            files = set(line.strip() for line in result.stdout.strip().split('\n') if line.strip())
            print(f"✓ 服务器上已有 {len(files)} 个文件")
            return files
        else:
            print(f"⚠ 无法获取远程文件列表: {result.stderr[:200]}")
            return set()
    except Exception as e:
        print(f"⚠ 检查远程文件时出错: {e}")
        return set()


def get_video_filenames_from_parquet(parquet_file: Path, start_idx: int, end_idx: int):
    """从parquet文件中获取视频文件名（不提取视频数据，只读取json列）"""
    table = pq.read_table(parquet_file, columns=['json'])  # 只读取json列，节省内存
    
    if 'json' not in table.column_names:
        return []
    
    filenames_with_data = []
    
    for idx in range(start_idx, min(end_idx, len(table))):
        try:
            json_data = table['json'][idx].as_py()
            if isinstance(json_data, str):
                json_data = json.loads(json_data)
            
            video_filename = json_data.get('original_video_filename', f'video_{idx:06d}.mp4')
            filenames_with_data.append((idx, video_filename, json_data))
        except Exception as e:
            print(f"读取文件名失败 (idx={idx}): {e}")
            continue
    
    return filenames_with_data


def extract_videos_batch(parquet_file: Path, temp_dir: Path, indices_to_extract: list, existing_files: set = None):
    """批量提取视频（只提取指定的索引）"""
    # 只读取需要的列
    table = pq.read_table(parquet_file, columns=['json', 'mp4'])
    
    if 'json' not in table.column_names or 'mp4' not in table.column_names:
        return []
    
    extracted_files = []
    
    for idx, video_filename, json_data in indices_to_extract:
        try:
            # 如果文件已存在，跳过（双重检查）
            if existing_files and video_filename in existing_files:
                continue
            
            video_data = table['mp4'][idx].as_py()
            if video_data is None:
                continue
            
            temp_video_path = temp_dir / video_filename
            
            with open(temp_video_path, 'wb') as f:
                f.write(video_data)
            
            extracted_files.append((temp_video_path, json_data))
        except Exception as e:
            print(f"提取视频失败 (idx={idx}): {e}")
            continue
    
    return extracted_files


def convert_finevideo_batch(
    parquet_dir: Path,
    output_json: Path,
    server_info: dict,
    remote_video_dir: str,
    temp_dir: Path = None,
    max_samples: int = None,
    batch_size: int = 50,  # 每批提取和传输的文件数
    use_rsync: bool = True,  # 使用rsync还是scp
    parallel_extract: int = 4  # 并行提取线程数
):
    """批量提取并传输 finevideo 数据（优化版）"""
    
    # 创建临时目录
    if temp_dir is None:
        temp_dir = Path(tempfile.mkdtemp(prefix='finevideo_batch_'))
    else:
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"临时目录: {temp_dir}")
    print(f"服务器: {server_info['user']}@{server_info['host']}")
    print(f"远程视频目录: {remote_video_dir}")
    print(f"视频路径格式: /data/stage2/finevideo/文件名")
    print(f"本地 JSON 保存: {output_json}")
    print(f"批量大小: {batch_size} 个文件/批")
    print(f"传输方式: {'rsync' if use_rsync else 'scp批量'}")
    print(f"并行提取线程: {parallel_extract}")
    
    parquet_files = sorted(parquet_dir.glob('*.parquet'))
    print(f"找到 {len(parquet_files)} 个 parquet 文件")
    
    # 检查服务器上已存在的文件（断点续传）
    existing_files = get_remote_files_list(remote_video_dir, server_info)
    
    # 如果已有JSON文件，加载已处理的数据
    training_data = []
    if output_json.exists():
        try:
            with open(output_json, 'r', encoding='utf-8') as f:
                training_data = json.load(f)
            print(f"✓ 加载已有 JSON: {len(training_data)} 个样本")
        except Exception as e:
            print(f"⚠ 无法加载已有 JSON: {e}")
    
    total_samples = len(training_data)
    failed_samples = 0
    
    try:
        # 分批处理
        current_batch_files = []
        current_batch_data = []
        
        for parquet_file in tqdm(parquet_files, desc="处理 parquet 文件"):
            if max_samples and total_samples >= max_samples:
                break
            
            # 先读取表结构获取行数（不读取数据，节省内存）
            parquet_file_obj = pq.ParquetFile(parquet_file)
            num_rows = parquet_file_obj.metadata.num_rows
            
            # 检查是否有json列
            schema = parquet_file_obj.schema_arrow
            if 'json' not in schema.names:
                continue
            
            # 第一步：先读取所有文件名，检查哪些需要提取（只读取json列，节省内存）
            print(f"  检查文件是否需要提取...")
            all_filenames_data = []
            rows_per_thread = max(1, num_rows // parallel_extract)
            
            with ThreadPoolExecutor(max_workers=parallel_extract) as executor:
                futures = []
                for i in range(0, num_rows, rows_per_thread):
                    end_idx = min(i + rows_per_thread, num_rows)
                    future = executor.submit(get_video_filenames_from_parquet, parquet_file, i, end_idx)
                    futures.append(future)
                
                for future in as_completed(futures):
                    all_filenames_data.extend(future.result())
            
            # 过滤出需要提取的文件（服务器上不存在的）
            files_to_extract = []
            skipped_count = 0
            for idx, video_filename, json_data in all_filenames_data:
                if existing_files and video_filename in existing_files:
                    skipped_count += 1
                    # 即使文件已存在，也需要添加到训练数据中
                    content_metadata = json_data.get('content_metadata', {})
                    q_and_a = content_metadata.get('qAndA', [])
                    if q_and_a:
                        for qa in q_and_a:
                            training_entry = {
                                "video": f"/data/stage2/finevideo/{video_filename}",
                                "use_audio": True,
                                "conversations": [
                                    {"from": "human", "value": f"<video>\n{qa.get('question', '')}"},
                                    {"from": "gpt", "value": qa.get('answer', '')}
                                ]
                            }
                            current_batch_data.append(training_entry)
                    else:
                        description = content_metadata.get('description', '')
                        if description:
                            training_entry = {
                                "video": f"/data/stage2/finevideo/{video_filename}",
                                "use_audio": True,
                                "conversations": [
                                    {"from": "human", "value": "<video>\n请描述这个视频的内容。"},
                                    {"from": "gpt", "value": description}
                                ]
                            }
                            current_batch_data.append(training_entry)
                    total_samples += 1
                else:
                    files_to_extract.append((idx, video_filename, json_data))
            
            if skipped_count > 0:
                print(f"  ✓ 跳过 {skipped_count} 个已存在的文件（无需提取）")
            
            # 第二步：只提取需要的文件
            if files_to_extract:
                print(f"  提取 {len(files_to_extract)} 个新文件...")
                extracted = extract_videos_batch(parquet_file, temp_dir, files_to_extract, existing_files)
                
                for temp_video_path, json_data in extracted:
                    if max_samples and total_samples >= max_samples:
                        break
                    
                    video_filename = temp_video_path.name
                    current_batch_files.append(temp_video_path)
                    
                    # 构建训练数据
                    content_metadata = json_data.get('content_metadata', {})
                    q_and_a = content_metadata.get('qAndA', [])
                    
                    if q_and_a:
                        for qa in q_and_a:
                            training_entry = {
                                "video": f"/data/stage2/finevideo/{video_filename}",
                                "use_audio": True,
                                "conversations": [
                                    {"from": "human", "value": f"<video>\n{qa.get('question', '')}"},
                                    {"from": "gpt", "value": qa.get('answer', '')}
                                ]
                            }
                            current_batch_data.append(training_entry)
                    else:
                        description = content_metadata.get('description', '')
                        if description:
                            training_entry = {
                                "video": f"/data/stage2/finevideo/{video_filename}",
                                "use_audio": True,
                                "conversations": [
                                    {"from": "human", "value": "<video>\n请描述这个视频的内容。"},
                                    {"from": "gpt", "value": description}
                                ]
                            }
                            current_batch_data.append(training_entry)
                    
                    total_samples += 1
            
            # 当达到批量大小时，批量传输
            if len(current_batch_files) >= batch_size:
                print(f"\n批量传输 {len(current_batch_files)} 个文件...")
                start_time = time.time()
                
                if use_rsync:
                    # 使用rsync批量传输整个目录（rsync会自动跳过已存在的文件）
                    success = batch_transfer_rsync(temp_dir, remote_video_dir, server_info, batch_size)
                else:
                    # 使用scp批量传输（跳过已存在的文件）
                    success = batch_transfer_scp(current_batch_files, remote_video_dir, server_info, existing_files)
                
                elapsed = time.time() - start_time
                
                if success:
                    print(f"✓ 批量传输成功！耗时: {elapsed:.1f}秒，平均: {elapsed/len(current_batch_files):.1f}秒/文件")
                    training_data.extend(current_batch_data)
                    # 删除已传输的文件
                    for f in current_batch_files:
                        if f.exists():
                            f.unlink()
                    current_batch_files = []
                    current_batch_data = []
                else:
                    print(f"⚠ 批量传输失败，将重试")
                    failed_samples += len(current_batch_files)
                    # 保留文件以便重试
                    current_batch_files = []
                    current_batch_data = []
            
            if max_samples and total_samples >= max_samples:
                break
        
        # 传输剩余文件
        if current_batch_files:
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
        print(f"\n保存训练数据到本地...")
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
        print(f"✓ JSON 已保存到: {output_json}")
        
    finally:
        # 清理临时目录
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            print(f"✓ 临时目录已清理: {temp_dir}")
    
    print(f"\n{'='*60}")
    print(f"处理完成！")
    print(f"{'='*60}")
    print(f"总样本数: {len(training_data):,}")
    print(f"成功传输: {total_samples - failed_samples:,}")
    print(f"失败样本: {failed_samples}")
    print(f"本地 JSON 文件: {output_json}")
    
    return training_data


def main():
    parser = argparse.ArgumentParser(description='批量提取 finevideo 并传输到服务器（优化版）')
    parser.add_argument('--parquet_dir', type=str, required=True, help='parquet 文件目录')
    parser.add_argument('--server_host', type=str, required=True, help='服务器地址')
    parser.add_argument('--server_user', type=str, required=True, help='服务器用户名')
    parser.add_argument('--server_port', type=int, default=22, help='SSH 端口（默认: 22）')
    parser.add_argument('--server_key', type=str, default=None, help='SSH 密钥文件路径')
    parser.add_argument('--server_password', type=str, default=None, help='SSH 密码')
    parser.add_argument('--remote_video_dir', type=str, required=True, help='服务器上的视频存储目录')
    parser.add_argument('--local_json_backup', type=str, required=True, help='本地 JSON 保存路径')
    parser.add_argument('--temp_dir', type=str, default=None, help='临时目录')
    parser.add_argument('--max_samples', type=int, default=None, help='最大样本数')
    parser.add_argument('--batch_size', type=int, default=50, help='批量大小（默认: 50）')
    parser.add_argument('--use_rsync', action='store_true', help='使用rsync代替scp（更高效，自动断点续传）')
    parser.add_argument('--parallel_extract', type=int, default=2, help='并行提取线程数（默认: 2，降低以减少内存压力）')
    parser.add_argument('--resume', action='store_true', default=True, help='断点续传：跳过已存在的文件（默认: True）')
    
    args = parser.parse_args()
    
    parquet_dir = Path(args.parquet_dir)
    if not parquet_dir.exists():
        print(f"错误: parquet 目录不存在: {parquet_dir}")
        return
    
    server_info = {
        'host': args.server_host,
        'user': args.server_user,
        'port': args.server_port
    }
    
    if args.server_key:
        server_info['key_file'] = args.server_key
    
    if args.server_password:
        server_info['password'] = args.server_password
    
    output_json = Path(args.local_json_backup)
    temp_dir = Path(args.temp_dir) if args.temp_dir else None
    
    print("="*60)
    print("finevideo 批量提取和传输工具（优化版）")
    print("="*60)
    print(f"Parquet 目录: {parquet_dir}")
    print(f"服务器: {args.server_user}@{args.server_host}:{args.server_port}")
    print(f"远程视频目录: {args.remote_video_dir}")
    print(f"批量大小: {args.batch_size}")
    print(f"传输方式: {'rsync' if args.use_rsync else 'scp批量'}")
    print("="*60)
    
    convert_finevideo_batch(
        parquet_dir=parquet_dir,
        output_json=output_json,
        server_info=server_info,
        remote_video_dir=args.remote_video_dir,
        temp_dir=temp_dir,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        use_rsync=args.use_rsync,
        parallel_extract=args.parallel_extract
    )


if __name__ == '__main__':
    main()

