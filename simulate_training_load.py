#!/usr/bin/env python3
"""模拟训练脚本的数据加载过程，检查实际加载了多少数据"""
import json
import sys

def simulate_training_load(json_path: str):
    """模拟训练脚本的数据加载方式"""
    print(f"模拟训练脚本加载 JSON 文件: {json_path}")
    print("="*60)
    
    try:
        # 模拟 dataset.py 中的加载方式
        dataset_list = [json_path]  # 假设只有一个文件
        
        print(f"Loading datasets: {dataset_list}")
        
        list_data_dict = []
        
        for data in dataset_list:
            file_format = data.split(".")[-1]
            if file_format == "jsonl":
                # 这里应该用 read_jsonl，但为了简化，我们直接用 json.load
                print(f"  警告: JSONL 格式，但使用 JSON 加载方式")
                with open(data, "r") as f:
                    annotations = [json.loads(line) for line in f]
            else:
                print(f"  正在加载 JSON 文件...")
                with open(data, "r", encoding="utf-8") as f:
                    annotations = json.load(f)
            
            print(f"  从 {data} 加载了 {len(annotations):,} 个样本")
            list_data_dict += annotations
        
        print(f"\nTotal training samples: {len(list_data_dict):,}")
        
        # 统计数据集分布
        datasets = {}
        for entry in list_data_dict:
            ds = entry.get('dataset', 'unknown')
            datasets[ds] = datasets.get(ds, 0) + 1
        
        print(f"\n数据集分布:")
        for ds, count in sorted(datasets.items()):
            print(f"  {ds}: {count:,} 个样本 ({count/len(list_data_dict)*100:.1f}%)")
        
        # 检查是否有数据被截断
        if len(list_data_dict) < 300000:
            print(f"\n⚠️  警告: 样本数量异常少！")
            print(f"  预期: ~312,731 个样本")
            print(f"  实际: {len(list_data_dict):,} 个样本")
            print(f"  缺失: {312731 - len(list_data_dict):,} 个样本")
        
        return len(list_data_dict)
        
    except json.JSONDecodeError as e:
        print(f"✗ JSON 解析错误:")
        print(f"  行号: {e.lineno}")
        print(f"  列号: {e.colno}")
        print(f"  错误信息: {e.msg}")
        # 尝试找到错误位置附近的内容
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if e.lineno <= len(lines):
                    start = max(0, e.lineno - 3)
                    end = min(len(lines), e.lineno + 3)
                    print(f"\n错误位置附近的内容:")
                    for i in range(start, end):
                        marker = ">>> " if i == e.lineno - 1 else "    "
                        print(f"{marker}{i+1}: {lines[i].rstrip()}")
        except:
            pass
        return None
        
    except MemoryError:
        print(f"✗ 内存不足，无法加载 JSON 文件")
        return None
        
    except Exception as e:
        print(f"✗ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    json_path = sys.argv[1] if len(sys.argv) > 1 else "/data/audio_alignment/train.json"
    
    count = simulate_training_load(json_path)
    
    print("\n" + "="*60)
    if count is not None:
        if count == 312731:
            print("✓ 检查完成！数据加载正常")
        else:
            print(f"⚠️  警告: 数据加载不完整！只加载了 {count:,} 个样本")
    else:
        print("✗ 检查失败！数据加载出错")
    
    sys.exit(0 if count == 312731 else 1)

