#!/usr/bin/env python3
"""
Stage1 音频对齐训练结果评估脚本
用于评估测试结果的准确率和质量
"""
import json
import os
import sys
from pathlib import Path

def evaluate_stage1_results(result_file):
    """评估 Stage1 音频对齐结果"""
    if not os.path.exists(result_file):
        print(f"错误: 结果文件不存在: {result_file}")
        return None
    
    with open(result_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print("=" * 80)
    print("Stage1 音频对齐训练结果评估")
    print("=" * 80)
    print(f"结果文件: {result_file}")
    print(f"总样本数: {len(results)}")
    
    # 统计使用音频的样本
    audio_samples = [r for r in results if r.get('use_audio', False)]
    print(f"使用音频的样本: {len(audio_samples)} ({len(audio_samples)/len(results)*100:.1f}%)")
    
    # 统计有效样本
    valid_samples = [r for r in results if r.get('should_use', True)]
    print(f"有效样本: {len(valid_samples)}")
    
    if len(valid_samples) == 0:
        print("警告: 没有有效样本可评估")
        return results
    
    # 简单匹配统计
    exact_match = sum(1 for r in valid_samples 
                     if r.get('pred', '').strip().lower() == r.get('ref', '').strip().lower())
    exact_match_rate = exact_match / len(valid_samples) * 100
    
    # 部分匹配（包含关系）
    contains_match = sum(1 for r in valid_samples 
                        if r.get('ref', '').strip().lower() in r.get('pred', '').strip().lower() 
                        or r.get('pred', '').strip().lower() in r.get('ref', '').strip().lower())
    contains_match_rate = contains_match / len(valid_samples) * 100
    
    print(f"\n匹配统计:")
    print(f"  完全匹配: {exact_match}/{len(valid_samples)} ({exact_match_rate:.2f}%)")
    print(f"  部分匹配: {contains_match}/{len(valid_samples)} ({contains_match_rate:.2f}%)")
    
    # 统计有参考答案的样本
    has_ref = [r for r in valid_samples if r.get('ref')]
    print(f"\n有参考答案的样本: {len(has_ref)}/{len(valid_samples)}")
    
    # 统计生成文本长度
    pred_lengths = [len(r.get('pred', '')) for r in valid_samples if r.get('pred')]
    if pred_lengths:
        avg_length = sum(pred_lengths) / len(pred_lengths)
        print(f"平均生成文本长度: {avg_length:.1f} 字符")
        print(f"最短: {min(pred_lengths)}, 最长: {max(pred_lengths)}")
    
    # 显示一些示例
    print("\n" + "=" * 80)
    print("示例结果（前 5 个）:")
    print("=" * 80)
    for i, item in enumerate(valid_samples[:5], 1):
        print(f"\n示例 {i}:")
        audio_path = item.get('audio', 'N/A')
        if audio_path:
            audio_name = os.path.basename(audio_path) if isinstance(audio_path, str) else 'N/A'
        else:
            audio_name = 'N/A'
        print(f"  音频: {audio_name}")
        
        prompt = item.get('prompt', 'N/A')
        if len(prompt) > 100:
            prompt = prompt[:100] + "..."
        print(f"  问题: {prompt}")
        
        ref = item.get('ref', 'N/A')
        if len(ref) > 200:
            ref = ref[:200] + "..."
        print(f"  参考答案: {ref}")
        
        pred = item.get('pred', 'N/A')
        if len(pred) > 200:
            pred = pred[:200] + "..."
        print(f"  模型回答: {pred}")
        
        # 显示匹配状态
        if pred.strip().lower() == ref.strip().lower():
            print(f"  状态: ✓ 完全匹配")
        elif ref.strip().lower() in pred.strip().lower() or pred.strip().lower() in ref.strip().lower():
            print(f"  状态: ~ 部分匹配")
        else:
            print(f"  状态: ✗ 不匹配")
    
    print("\n" + "=" * 80)
    print("评估完成！")
    print("=" * 80)
    
    return results

def main():
    if len(sys.argv) < 2:
        print("使用方法: python3 evaluate_stage1.py <result_file.json>")
        print("\n示例:")
        print("  python3 evaluate_stage1.py /output/test/audio_alignment_test/all_results.json")
        sys.exit(1)
    
    result_file = sys.argv[1]
    evaluate_stage1_results(result_file)

if __name__ == "__main__":
    main()

