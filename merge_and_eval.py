#!/usr/bin/env python3
"""
合并多个rank的结果文件并运行GPT评估
"""
import json
import glob
import os
import sys

def merge_results(result_dir):
    """合并多个rank的结果文件"""
    result_files = sorted(glob.glob(os.path.join(result_dir, "test_results_rank*.json")))
    if not result_files:
        print(f"错误: 在 {result_dir} 中未找到 test_results_rank*.json 文件")
        return None
    
    print(f"找到 {len(result_files)} 个结果文件:")
    for f in result_files:
        print(f"  - {f}")
    
    all_results = []
    for f in result_files:
        with open(f, 'r', encoding='utf-8') as fin:
            data = json.load(fin)
            all_results.extend(data)
            print(f"  从 {os.path.basename(f)} 加载了 {len(data)} 条结果")
    
    # 保存合并后的结果
    merged_file = os.path.join(result_dir, "all_results.json")
    with open(merged_file, 'w', encoding='utf-8') as fout:
        json.dump(all_results, fout, indent=2, ensure_ascii=False)
    
    print(f"\n合并完成！共 {len(all_results)} 条结果")
    print(f"保存至: {merged_file}")
    return merged_file

def prepare_results_for_eval(merged_file, dataset_file, output_file):
    """准备结果文件用于评估：将video字段映射为id字段"""
    # 读取合并后的结果
    with open(merged_file, 'r', encoding='utf-8') as fp:
        res_data = json.load(fp)
    
    # 读取数据集文件获取events
    dataset_path = os.path.join(
        os.path.dirname(__file__), 
        "data/video-SALMONN_2_testset", 
        dataset_file
    )
    if not os.path.exists(dataset_path):
        print(f"错误: 数据集文件不存在: {dataset_path}")
        return None
    
    with open(dataset_path, 'r', encoding='utf-8') as fp:
        events_data = json.load(fp)
    
    # 创建video到events的映射
    events_map = {}
    for item in events_data:
        events_map[item["video"]] = item.get("events", [])
    
    # 为结果添加events字段，并将video转换为id格式
    prepared_data = []
    matched_count = 0
    for item in res_data:
        video = item.get("video")
        if video in events_map:
            # 创建新格式：将video转换为id格式（eval.py期望的格式）
            new_item = item.copy()
            # eval.py期望id是一个列表，第一个元素是video路径
            new_item["id"] = [video]
            new_item["events"] = events_map[video]
            prepared_data.append(new_item)
            matched_count += 1
        else:
            print(f"警告: 未找到视频 {video} 的事件数据")
    
    print(f"\n匹配到 {matched_count}/{len(res_data)} 条结果有对应的事件数据")
    
    # 保存准备后的结果
    prepared_file = os.path.join(os.path.dirname(merged_file), output_file)
    with open(prepared_file, 'w', encoding='utf-8') as fp:
        json.dump(prepared_data, fp, indent=2, ensure_ascii=False)
    
    print(f"准备后的结果保存至: {prepared_file}")
    return prepared_file

if __name__ == "__main__":
    # 设置路径
    result_dir = "/home/chelili/桌面/video-SALMOMN-2/result/2"
    dataset_file = "video_salmonn2_test.json"
    output_file = "prepared_results.json"
    
    print("=" * 60)
    print("步骤1: 合并结果文件")
    print("=" * 60)
    merged_file = merge_results(result_dir)
    
    if not merged_file:
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("步骤2: 准备评估数据")
    print("=" * 60)
    prepared_file = prepare_results_for_eval(merged_file, dataset_file, output_file)
    
    if prepared_file:
        print("\n" + "=" * 60)
        print("准备完成！")
        print("=" * 60)
        print(f"\n下一步: 运行评估脚本")
        print(f"修改 data/video-SALMONN_2_testset/eval.py 中的路径:")
        print(f"  res_file = \"{prepared_file}\"")
        print(f"  output_json = \"{os.path.join(result_dir, 'evaluation_results.json')}\"")
        print(f"  events_file = \"video_salmonn2_test.json\"")
        print("\n然后运行:")
        print(f"  cd data/video-SALMONN_2_testset")
        print(f"  export OPENAI_API_KEY='your-api-key'")
        print(f"  python3 eval.py")

