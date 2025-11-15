#!/usr/bin/env python3
"""
将 finevideo 数据集的 parquet 格式转换为训练所需的 JSON 格式

finevideo 数据集结构：
- parquet 文件包含 mp4（视频二进制）和 json（元数据）列
- json 字段包含视频信息、问答、场景等

训练所需格式（example_av.json）：
{
    "video": "path_to_video",
    "use_audio": true,
    "conversations": [
        {"from": "human", "value": "<video>\nPrompt"},
        {"from": "gpt", "value": "Response"}
    ]
}
"""

import json
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
import argparse


def extract_video_from_parquet(parquet_file: Path, output_video_dir: Path, video_idx: int):
    """从 parquet 文件中提取视频并保存"""
    table = pq.read_table(parquet_file)
    
    if 'mp4' not in table.column_names:
        return None
    
    video_data = table['mp4'][video_idx].as_py()
    if video_data is None:
        return None
    
    # 从json中获取视频文件名
    json_data = table['json'][video_idx].as_py()
    if isinstance(json_data, str):
        json_data = json.loads(json_data)
    
    video_filename = json_data.get('original_video_filename', f'video_{video_idx:06d}.mp4')
    video_path = output_video_dir / video_filename
    
    # 保存视频
    output_video_dir.mkdir(parents=True, exist_ok=True)
    with open(video_path, 'wb') as f:
        f.write(video_data)
    
    return video_path


def convert_finevideo_to_training_json(
    parquet_dir: Path,
    output_json: Path,
    output_video_dir: Path = None,
    extract_videos: bool = False,
    max_samples: int = None
):
    """将 finevideo parquet 数据转换为训练 JSON 格式"""
    
    parquet_files = sorted(parquet_dir.glob('*.parquet'))
    print(f"找到 {len(parquet_files)} 个 parquet 文件")
    
    training_data = []
    total_samples = 0
    
    for parquet_file in tqdm(parquet_files, desc="处理 parquet 文件"):
        table = pq.read_table(parquet_file)
        
        if 'json' not in table.column_names:
            continue
        
        num_rows = len(table)
        
        for idx in range(num_rows):
            if max_samples and total_samples >= max_samples:
                break
            
            json_data = table['json'][idx].as_py()
            if isinstance(json_data, str):
                json_data = json.loads(json_data)
            
            # 获取视频路径
            if extract_videos and output_video_dir:
                # 从 parquet 中提取视频
                video_path = extract_video_from_parquet(parquet_file, output_video_dir, idx)
                if video_path is None:
                    continue
                video_path_str = str(video_path)
            else:
                # 使用原始视频文件名（假设视频已经在某个目录中）
                video_filename = json_data.get('original_video_filename', f'video_{total_samples:06d}.mp4')
                video_path_str = video_filename
            
            # 构建训练数据格式
            # 使用 content_metadata 中的 qAndA 作为对话
            content_metadata = json_data.get('content_metadata', {})
            q_and_a = content_metadata.get('qAndA', [])
            
            # 如果有问答，创建多个训练样本
            if q_and_a:
                for qa in q_and_a:
                    training_entry = {
                        "video": video_path_str,
                        "use_audio": True,  # finevideo 包含音频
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
                # 如果没有问答，使用描述作为回答
                description = content_metadata.get('description', '')
                if description:
                    training_entry = {
                        "video": video_path_str,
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
        
        if max_samples and total_samples >= max_samples:
            break
    
    # 保存 JSON 文件
    print(f"\n保存训练数据到: {output_json}")
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 转换完成！")
    print(f"  总样本数: {len(training_data):,}")
    print(f"  JSON 文件: {output_json}")
    if extract_videos:
        print(f"  视频目录: {output_video_dir}")
    
    return training_data


def main():
    parser = argparse.ArgumentParser(description='将 finevideo parquet 数据转换为训练 JSON 格式')
    parser.add_argument(
        '--parquet_dir',
        type=str,
        default='/media/chelili/Elements/video-salmonn/finevideo/data',
        help='parquet 文件目录'
    )
    parser.add_argument(
        '--output_json',
        type=str,
        default='./data/finevideo/train.json',
        help='输出 JSON 文件路径'
    )
    parser.add_argument(
        '--output_video_dir',
        type=str,
        default=None,
        help='视频输出目录（如果要从 parquet 提取视频）'
    )
    parser.add_argument(
        '--extract_videos',
        action='store_true',
        help='是否从 parquet 文件中提取视频（默认：否，只生成 JSON）'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='最大样本数（用于测试）'
    )
    
    args = parser.parse_args()
    
    parquet_dir = Path(args.parquet_dir)
    if not parquet_dir.exists():
        print(f"错误: parquet 目录不存在: {parquet_dir}")
        return
    
    output_json = Path(args.output_json)
    output_video_dir = Path(args.output_video_dir) if args.output_video_dir else None
    
    print("="*60)
    print("finevideo 数据集转换工具")
    print("="*60)
    print(f"Parquet 目录: {parquet_dir}")
    print(f"输出 JSON: {output_json}")
    print(f"提取视频: {args.extract_videos}")
    if args.max_samples:
        print(f"最大样本数: {args.max_samples}")
    print("="*60)
    
    convert_finevideo_to_training_json(
        parquet_dir=parquet_dir,
        output_json=output_json,
        output_video_dir=output_video_dir,
        extract_videos=args.extract_videos,
        max_samples=args.max_samples
    )


if __name__ == '__main__':
    main()

