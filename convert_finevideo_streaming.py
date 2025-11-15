#!/usr/bin/env python3
"""
流式提取 finevideo 数据集并实时传输到服务器

功能：
1. 从 parquet 逐个提取视频和 JSON
2. 实时传输到服务器
3. 本地不保存完整数据（节省磁盘空间）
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


def transfer_to_server(local_file: Path, remote_path: str, server_info: dict):
    """传输文件到服务器"""
    try:
        # 构建 scp 命令
        remote = f"{server_info['user']}@{server_info['host']}:{remote_path}"
        cmd = [
            'scp',
            '-o', 'StrictHostKeyChecking=no',
            str(local_file),
            remote
        ]
        
        # 如果指定了端口
        if 'port' in server_info:
            cmd.insert(1, '-P')
            cmd.insert(2, str(server_info['port']))
        
        # 如果指定了密钥文件
        if 'key_file' in server_info and server_info['key_file']:
            key_file_path = Path(server_info['key_file']).expanduser()
            if key_file_path.exists():
                cmd.insert(1, '-i')
                cmd.insert(2, str(key_file_path))
        
        # 如果使用密码认证
        if 'password' in server_info and server_info['password']:
            # 检查是否有 sshpass
            sshpass_check = subprocess.run(['which', 'sshpass'], capture_output=True)
            if sshpass_check.returncode == 0:
                # 使用 sshpass
                cmd.insert(0, 'sshpass')
                cmd.insert(1, '-p')
                cmd.insert(2, server_info['password'])
            else:
                print("错误: 需要安装 sshpass 来支持密码认证")
                print("安装方法: sudo apt-get install sshpass")
                return False
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5分钟超时
        )
        
        if result.returncode == 0:
            return True
        else:
            print(f"传输失败: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"传输超时: {local_file}")
        return False
    except Exception as e:
        print(f"传输错误: {e}")
        return False


def extract_and_transfer_video(
    parquet_file: Path,
    video_idx: int,
    json_data: dict,
    temp_dir: Path,
    server_info: dict,
    remote_video_dir: str
):
    """提取视频并传输到服务器"""
    table = pq.read_table(parquet_file)
    
    if 'mp4' not in table.column_names:
        return None
    
    video_data = table['mp4'][video_idx].as_py()
    if video_data is None:
        return None
    
    # 获取视频文件名
    video_filename = json_data.get('original_video_filename', f'video_{video_idx:06d}.mp4')
    
    # 临时保存视频
    temp_video_path = temp_dir / video_filename
    with open(temp_video_path, 'wb') as f:
        f.write(video_data)
    
    # 传输到服务器
    remote_video_path = f"{remote_video_dir}/{video_filename}"
    success = transfer_to_server(temp_video_path, remote_video_path, server_info)
    
    # 删除临时文件
    temp_video_path.unlink()
    
    if success:
        return remote_video_path
    else:
        return None


def convert_finevideo_streaming(
    parquet_dir: Path,
    output_json: Path,
    server_info: dict,
    remote_video_dir: str,
    temp_dir: Path = None,
    max_samples: int = None,
    batch_size: int = 100  # 每处理多少样本后保存一次 JSON
):
    """流式提取并传输 finevideo 数据"""
    
    # 创建临时目录
    if temp_dir is None:
        temp_dir = Path(tempfile.mkdtemp(prefix='finevideo_'))
    else:
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"临时目录: {temp_dir}")
    print(f"服务器: {server_info['user']}@{server_info['host']}")
    print(f"远程视频目录: {remote_video_dir}")
    print(f"视频路径格式: /data/stage2/finevideo/文件名")
    print(f"本地 JSON 保存: {output_json}")
    
    parquet_files = sorted(parquet_dir.glob('*.parquet'))
    print(f"找到 {len(parquet_files)} 个 parquet 文件")
    
    training_data = []
    total_samples = 0
    failed_samples = 0
    
    # 临时 JSON 文件（用于批量传输）
    temp_json_file = temp_dir / 'temp_training_data.json'
    
    try:
        for parquet_file in tqdm(parquet_files, desc="处理 parquet 文件"):
            table = pq.read_table(parquet_file)
            
            if 'json' not in table.column_names:
                continue
            
            num_rows = len(table)
            
            for idx in range(num_rows):
                if max_samples and total_samples >= max_samples:
                    break
                
                try:
                    json_data = table['json'][idx].as_py()
                    if isinstance(json_data, str):
                        json_data = json.loads(json_data)
                    
                    # 提取视频并传输
                    video_filename = json_data.get('original_video_filename', f'video_{total_samples:06d}.mp4')
                    remote_video_path = extract_and_transfer_video(
                        parquet_file,
                        idx,
                        json_data,
                        temp_dir,
                        server_info,
                        remote_video_dir
                    )
                    
                    if remote_video_path is None:
                        failed_samples += 1
                        continue
                    
                    # 统一使用服务器路径格式: /data/stage2/finevideo/文件名
                    server_video_path = f"/data/stage2/finevideo/{video_filename}"
                    
                    # 构建训练数据格式
                    content_metadata = json_data.get('content_metadata', {})
                    q_and_a = content_metadata.get('qAndA', [])
                    
                    # 如果有问答，创建多个训练样本
                    if q_and_a:
                        for qa in q_and_a:
                            training_entry = {
                                "video": server_video_path,  # 统一使用服务器路径格式
                                "use_audio": True,
                                "conversations": [
                                    {
                                        "from": "human",
                                        "value": f"<video>\n{qa.get('question', '')}"
                                    },
                                    {
                                        "from": "gpt",
                                        "value": qa.get('answer', '')
                                    }
                                ]
                            }
                            training_data.append(training_entry)
                    else:
                        # 如果没有问答，使用描述
                        description = content_metadata.get('description', '')
                        if description:
                            training_entry = {
                                "video": server_video_path,  # 统一使用服务器路径格式
                                "use_audio": True,
                                "conversations": [
                                    {
                                        "from": "human",
                                        "value": "<video>\n请描述这个视频的内容。"
                                    },
                                    {
                                        "from": "gpt",
                                        "value": description
                                    }
                                ]
                            }
                            training_data.append(training_entry)
                    
                    total_samples += 1
                
                except Exception as e:
                    print(f"\n处理样本失败: {e}")
                    failed_samples += 1
                    continue
            
            if max_samples and total_samples >= max_samples:
                break
        
        # 保存最终 JSON 到本地（不传输到服务器）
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
    print(f"成功传输视频: {total_samples:,}")
    print(f"失败样本: {failed_samples}")
    print(f"本地 JSON 文件: {output_json}")
    
    return training_data


def main():
    parser = argparse.ArgumentParser(description='流式提取 finevideo 并传输到服务器')
    parser.add_argument(
        '--parquet_dir',
        type=str,
        required=True,
        help='parquet 文件目录'
    )
    parser.add_argument(
        '--server_host',
        type=str,
        required=True,
        help='服务器地址'
    )
    parser.add_argument(
        '--server_user',
        type=str,
        required=True,
        help='服务器用户名'
    )
    parser.add_argument(
        '--server_port',
        type=int,
        default=22,
        help='SSH 端口（默认: 22）'
    )
    parser.add_argument(
        '--server_key',
        type=str,
        default=None,
        help='SSH 密钥文件路径'
    )
    parser.add_argument(
        '--server_password',
        type=str,
        default=None,
        help='SSH 密码（如果使用密码认证）'
    )
    parser.add_argument(
        '--remote_video_dir',
        type=str,
        required=True,
        help='服务器上的视频存储目录'
    )
    parser.add_argument(
        '--remote_json_path',
        type=str,
        required=False,
        default=None,
        help='服务器上的 JSON 文件路径（已废弃，JSON只保存在本地）'
    )
    parser.add_argument(
        '--local_json_backup',
        type=str,
        default=None,
        help='本地 JSON 保存路径（必填）'
    )
    parser.add_argument(
        '--temp_dir',
        type=str,
        default=None,
        help='临时目录（默认: 系统临时目录）'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='最大样本数（用于测试）'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=100,
        help='批量处理大小（默认: 100）'
    )
    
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
    
    temp_dir = Path(args.temp_dir) if args.temp_dir else None
    if not args.local_json_backup:
        print("错误: 必须指定 --local_json_backup 参数（本地 JSON 保存路径）")
        return
    output_json = Path(args.local_json_backup)
    
    print("="*60)
    print("finevideo 流式提取和传输工具")
    print("="*60)
    print(f"Parquet 目录: {parquet_dir}")
    print(f"服务器: {args.server_user}@{args.server_host}:{args.server_port}")
    print(f"远程视频目录: {args.remote_video_dir}")
    print(f"视频路径格式: /data/stage2/finevideo/文件名")
    print(f"本地 JSON 保存: {output_json}")
    print("="*60)
    
    # 测试服务器连接
    print("\n测试服务器连接...")
    test_cmd = ['ssh', '-o', 'StrictHostKeyChecking=no']
    if args.server_key:
        test_cmd.extend(['-i', args.server_key])
    if args.server_password:
        # 使用 sshpass 测试连接
        sshpass_check = subprocess.run(['which', 'sshpass'], capture_output=True)
        if sshpass_check.returncode == 0:
            test_cmd.insert(0, 'sshpass')
            test_cmd.insert(1, '-p')
            test_cmd.insert(2, args.server_password)
        else:
            print("⚠ 未找到 sshpass，跳过连接测试（建议安装: sudo apt-get install sshpass）")
    test_cmd.extend(['-p', str(args.server_port), f"{args.server_user}@{args.server_host}", 'echo "连接成功"'])
    
    try:
        result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("✓ 服务器连接成功")
        else:
            print(f"⚠ 服务器连接测试失败: {result.stderr}")
            print("继续执行，但可能遇到传输问题...")
    except Exception as e:
        print(f"⚠ 连接测试异常: {e}")
        print("继续执行...")
    
    convert_finevideo_streaming(
        parquet_dir=parquet_dir,
        output_json=output_json,
        server_info=server_info,
        remote_video_dir=args.remote_video_dir,
        temp_dir=temp_dir,
        max_samples=args.max_samples,
        batch_size=args.batch_size
    )


if __name__ == '__main__':
    main()

