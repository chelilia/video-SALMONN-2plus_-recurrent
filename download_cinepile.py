#!/usr/bin/env python3
"""
下载 CinePile 数据集

CinePile 数据集信息：
- 训练集：~300,000 条
- 测试集：~5,000 条
- 格式：parquet（无需解压）
- 视频：YouTube 链接（需要单独下载）
- 需要同意条件才能访问：https://huggingface.co/datasets/tomg-group-umd/cinepile
"""

import os
import json
from pathlib import Path
from tqdm import tqdm
import argparse

# 设置代理（如果需要）
def setup_proxy():
    """设置代理"""
    proxy_ports = [7897, 7890, 1080, 8080]
    for port in proxy_ports:
        proxy_url = f"http://127.0.0.1:{port}"
        try:
            import requests
            r = requests.get('http://www.google.com', proxies={'http': proxy_url, 'https': proxy_url}, timeout=3)
            if r.status_code == 200:
                os.environ['HTTP_PROXY'] = proxy_url
                os.environ['HTTPS_PROXY'] = proxy_url
                print(f"✓ 检测到代理: {proxy_url}")
                return
        except:
            continue
    print("⚠️  未检测到代理，将尝试直接连接")

setup_proxy()

try:
    from datasets import load_dataset
except ImportError:
    print("错误: 需要安装 datasets 库")
    print("运行: pip install datasets")
    exit(1)

try:
    from huggingface_hub import login, whoami
except ImportError:
    print("警告: 需要安装 huggingface_hub 库")
    print("运行: pip install huggingface_hub")
    login = None
    whoami = None


def check_huggingface_login():
    """检查 HuggingFace 登录状态"""
    if whoami is None:
        return False
    
    try:
        user_info = whoami()
        print(f"✓ 已登录 HuggingFace: {user_info.get('name', 'Unknown')}")
        return True
    except Exception as e:
        print(f"⚠️  未登录 HuggingFace: {e}")
        return False


def download_cinepile(
    output_dir: Path,
    split: str = "train",
    max_samples: int = None,
    save_format: str = "json",  # "json" 或 "parquet"
    token: str = None
):
    """下载 CinePile 数据集"""
    
    print("="*60)
    print("CinePile 数据集下载")
    print("="*60)
    print(f"输出目录: {output_dir}")
    print(f"数据集分割: {split}")
    print(f"保存格式: {save_format}")
    if max_samples:
        print(f"最大样本数: {max_samples}")
    print("="*60)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 检查登录状态
    if not check_huggingface_login():
        print("\n需要登录 HuggingFace 才能访问 CinePile 数据集")
        print("请先访问 https://huggingface.co/datasets/tomg-group-umd/cinepile")
        print("同意条件后，使用以下命令登录：")
        print("  hf auth login")
        print("或运行: python login_huggingface.py")
        
        if token:
            try:
                login(token=token)
                print("✓ 使用提供的 token 登录成功")
            except Exception as e:
                print(f"登录失败: {e}")
                return False
        else:
            print("\n是否现在登录？(需要 token)")
            print("获取 token: https://huggingface.co/settings/tokens")
            user_input = input("请输入 token (直接回车跳过): ").strip()
            if user_input:
                try:
                    login(token=user_input)
                    print("✓ 登录成功")
                except Exception as e:
                    print(f"登录失败: {e}")
                    return False
            else:
                print("未登录，尝试继续下载（可能会失败）")
    
    # 加载数据集
    print(f"\n正在加载 {split} 数据集...")
    try:
        # 尝试加载数据集
        if token:
            dataset = load_dataset(
                "tomg-group-umd/cinepile",
                split=split,
                token=token
            )
        else:
            dataset = load_dataset(
                "tomg-group-umd/cinepile",
                split=split
            )
        
        print(f"✓ 数据集加载成功")
        print(f"  总样本数: {len(dataset):,}")
        print(f"  字段: {list(dataset.features.keys())}")
        
        # 显示第一个样本的结构
        if len(dataset) > 0:
            print("\n第一个样本结构:")
            sample = dataset[0]
            for key, value in sample.items():
                if isinstance(value, str) and len(value) > 100:
                    print(f"  {key}: {value[:100]}...")
                elif isinstance(value, list):
                    print(f"  {key}: {type(value).__name__} (长度: {len(value)})")
                else:
                    print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"❌ 加载数据集失败: {e}")
        print("\n可能的原因:")
        print("1. 需要登录 HuggingFace 并同意数据集使用条件")
        print("2. 访问 https://huggingface.co/datasets/tomg-group-umd/cinepile 同意条件")
        print("3. 使用 hf auth login 登录")
        return False
    
    # 限制样本数
    if max_samples and max_samples < len(dataset):
        dataset = dataset.select(range(max_samples))
        print(f"\n限制样本数为: {max_samples:,}")
    
    # 保存数据
    print(f"\n正在保存数据...")
    
    if save_format == "parquet":
        # 保存为 parquet 格式（原始格式）
        output_file = output_dir / f"cinepile_{split}.parquet"
        dataset.to_parquet(str(output_file))
        print(f"✓ 已保存为 parquet: {output_file}")
        print(f"  文件大小: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
    
    elif save_format == "json":
        # 保存为 JSON 格式
        output_file = output_dir / f"cinepile_{split}.json"
        
        # 转换为列表
        data_list = []
        for item in tqdm(dataset, desc="转换数据"):
            data_list.append(item)
        
        # 保存 JSON
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data_list, f, ensure_ascii=False, indent=2)
        
        print(f"✓ 已保存为 JSON: {output_file}")
        print(f"  文件大小: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
        print(f"  记录数: {len(data_list):,}")
    
    # 保存统计信息
    stats_file = output_dir / f"cinepile_{split}_stats.json"
    stats = {
        "split": split,
        "total_samples": len(dataset),
        "features": list(dataset.features.keys()),
        "file_format": save_format,
        "output_file": str(output_file)
    }
    
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 统计信息已保存: {stats_file}")
    
    return True


def convert_to_training_format(input_json: Path, output_json: Path):
    """将 CinePile 格式转换为训练所需的格式"""
    print("="*60)
    print("转换 CinePile 格式为训练格式")
    print("="*60)
    
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    training_data = []
    
    for item in tqdm(data, desc="转换数据"):
        # CinePile 格式字段
        question = item.get('question', '')
        choices = item.get('choices', [])
        answer_key = item.get('answer_key', '')
        yt_clip_link = item.get('yt_clip_link', '')
        movie_scene = item.get('movie_scene', '')
        
        # 构建训练格式
        # 注意：CinePile 的视频是 YouTube 链接，需要单独下载
        # 这里先保存链接，后续需要下载视频
        
        # 构建问题和答案
        # 如果是选择题，将问题和选项组合
        if choices and answer_key:
            # 构建完整的问题（包含选项）
            question_text = question + "\n选项:\n"
            for i, choice in enumerate(choices):
                question_text += f"{chr(65+i)}. {choice}\n"
            
            answer_text = answer_key
        else:
            question_text = question
            answer_text = answer_key if answer_key else movie_scene
        
        training_entry = {
            "video": yt_clip_link,  # YouTube 链接，需要后续下载
            "use_audio": True,
            "conversations": [
                {"from": "human", "value": f"<video>\n{question_text}"},
                {"from": "gpt", "value": answer_text}
            ],
            # 保留原始字段
            "cinepile_metadata": {
                "movie_name": item.get('movie_name', ''),
                "year": item.get('year', ''),
                "genre": item.get('genre', ''),
                "yt_clip_title": item.get('yt_clip_title', ''),
                "question_category": item.get('question_category', ''),
                "hard_split": item.get('hard_split', 'N/A'),
                "visual_reliance": item.get('visual_reliance', 'N/A')
            }
        }
        
        training_data.append(training_entry)
    
    # 保存转换后的数据
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 转换完成")
    print(f"  输入: {len(data):,} 条")
    print(f"  输出: {len(training_data):,} 条")
    print(f"  保存到: {output_json}")
    
    return training_data


def main():
    parser = argparse.ArgumentParser(description='下载 CinePile 数据集')
    parser.add_argument('--output_dir', type=str, default='./data/cinepile', help='输出目录')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'], help='数据集分割')
    parser.add_argument('--max_samples', type=int, default=None, help='最大样本数（用于测试）')
    parser.add_argument('--save_format', type=str, default='json', choices=['json', 'parquet'], help='保存格式')
    parser.add_argument('--token', type=str, default=None, help='HuggingFace token（可选）')
    parser.add_argument('--convert', action='store_true', help='转换为训练格式')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    
    # 下载数据集
    success = download_cinepile(
        output_dir=output_dir,
        split=args.split,
        max_samples=args.max_samples,
        save_format=args.save_format,
        token=args.token
    )
    
    if success and args.convert:
        # 转换为训练格式
        input_json = output_dir / f"cinepile_{args.split}.json"
        output_json = output_dir / f"cinepile_{args.split}_training.json"
        
        if input_json.exists():
            convert_to_training_format(input_json, output_json)
        else:
            print(f"⚠️  JSON 文件不存在: {input_json}")
            print("   请先使用 --save_format json 下载数据")


if __name__ == '__main__':
    main()

