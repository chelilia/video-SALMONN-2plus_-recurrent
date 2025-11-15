#!/usr/bin/env python3
"""评估测试结果"""

import json
from pathlib import Path
from collections import Counter
import re

def normalize_text(text):
    """标准化文本：转大写、去除多余空格"""
    if not text:
        return ""
    # 转大写
    text = text.upper()
    # 去除多余空格
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def word_error_rate(ref, pred):
    """计算词错误率 (Word Error Rate, WER)"""
    ref_words = normalize_text(ref).split()
    pred_words = normalize_text(pred).split()
    
    if len(ref_words) == 0:
        return 1.0 if len(pred_words) > 0 else 0.0
    
    # 使用动态规划计算编辑距离
    n, m = len(ref_words), len(pred_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    
    # 初始化
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    
    # 填充DP表
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_words[i-1] == pred_words[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(
                    dp[i-1][j] + 1,      # 删除
                    dp[i][j-1] + 1,      # 插入
                    dp[i-1][j-1] + 1     # 替换
                )
    
    return dp[n][m] / len(ref_words)

def character_error_rate(ref, pred):
    """计算字符错误率 (Character Error Rate, CER)"""
    ref_chars = list(normalize_text(ref).replace(' ', ''))
    pred_chars = list(normalize_text(pred).replace(' ', ''))
    
    if len(ref_chars) == 0:
        return 1.0 if len(pred_chars) > 0 else 0.0
    
    # 使用动态规划计算编辑距离
    n, m = len(ref_chars), len(pred_chars)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    
    # 初始化
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    
    # 填充DP表
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_chars[i-1] == pred_chars[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(
                    dp[i-1][j] + 1,
                    dp[i][j-1] + 1,
                    dp[i-1][j-1] + 1
                )
    
    return dp[n][m] / len(ref_chars)

def evaluate_results(results_file):
    """评估测试结果"""
    print("="*60)
    print("测试结果评估")
    print("="*60)
    
    # 读取结果文件
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    print(f"\n总样本数: {len(results)}")
    
    # 过滤有效样本（should_use=True）
    valid_results = [r for r in results if r.get('should_use', True)]
    print(f"有效样本数: {len(valid_results)}")
    
    if len(valid_results) == 0:
        print("没有有效样本！")
        return
    
    # 计算各项指标
    exact_matches = 0
    total_wer = 0.0
    total_cer = 0.0
    total_ref_words = 0
    total_ref_chars = 0
    
    # 统计不同任务类型
    task_types = Counter()
    
    for item in valid_results:
        ref = item.get('ref', '')
        pred = item.get('pred', '')
        
        # 判断任务类型
        prompt_value = item.get('prompt', {}).get('value', '')
        if '<audio>' in prompt_value:
            task_types['audio_transcription'] += 1
        elif '<video>' in prompt_value:
            task_types['video'] += 1
        elif '<image>' in prompt_value:
            task_types['image'] += 1
        else:
            task_types['other'] += 1
        
        # 完全匹配
        if normalize_text(ref) == normalize_text(pred):
            exact_matches += 1
        
        # WER
        wer = word_error_rate(ref, pred)
        total_wer += wer * len(normalize_text(ref).split())
        total_ref_words += len(normalize_text(ref).split())
        
        # CER
        cer = character_error_rate(ref, pred)
        total_cer += cer * len(normalize_text(ref).replace(' ', ''))
        total_ref_chars += len(normalize_text(ref).replace(' ', ''))
    
    # 计算平均指标
    exact_match_rate = exact_matches / len(valid_results) * 100
    avg_wer = (total_wer / total_ref_words * 100) if total_ref_words > 0 else 0
    avg_cer = (total_cer / total_ref_chars * 100) if total_ref_chars > 0 else 0
    
    # 打印结果
    print("\n" + "="*60)
    print("评估指标")
    print("="*60)
    print(f"\n1. 完全匹配率 (Exact Match Rate):")
    print(f"   {exact_matches}/{len(valid_results)} = {exact_match_rate:.2f}%")
    
    print(f"\n2. 词错误率 (Word Error Rate, WER):")
    print(f"   {avg_wer:.2f}%")
    print(f"   (越低越好，0%表示完美)")
    
    print(f"\n3. 字符错误率 (Character Error Rate, CER):")
    print(f"   {avg_cer:.2f}%")
    print(f"   (越低越好，0%表示完美)")
    
    print(f"\n4. 任务类型分布:")
    for task_type, count in task_types.most_common():
        print(f"   {task_type}: {count} ({count/len(valid_results)*100:.1f}%)")
    
    # 分析错误样本
    print(f"\n" + "="*60)
    print("错误分析")
    print("="*60)
    
    # 找出WER最高的10个样本
    error_samples = []
    for item in valid_results:
        ref = item.get('ref', '')
        pred = item.get('pred', '')
        wer = word_error_rate(ref, pred)
        if wer > 0:
            error_samples.append((wer, ref, pred, item.get('audio', '')))
    
    error_samples.sort(reverse=True, key=lambda x: x[0])
    
    print(f"\nWER最高的10个样本:")
    for i, (wer, ref, pred, audio) in enumerate(error_samples[:10], 1):
        print(f"\n{i}. WER: {wer*100:.1f}%")
        print(f"   参考: {ref[:100]}{'...' if len(ref) > 100 else ''}")
        print(f"   预测: {pred[:100]}{'...' if len(pred) > 100 else ''}")
        if audio:
            print(f"   音频: {Path(audio).name}")
    
    # 统计不同WER区间的样本数
    print(f"\n" + "="*60)
    print("WER分布统计")
    print("="*60)
    
    wer_ranges = {
        "0% (完美)": 0,
        "0-10%": 0,
        "10-20%": 0,
        "20-30%": 0,
        "30-50%": 0,
        "50-100%": 0,
        ">100%": 0
    }
    
    for item in valid_results:
        ref = item.get('ref', '')
        pred = item.get('pred', '')
        wer = word_error_rate(ref, pred) * 100
        
        if wer == 0:
            wer_ranges["0% (完美)"] += 1
        elif wer < 10:
            wer_ranges["0-10%"] += 1
        elif wer < 20:
            wer_ranges["10-20%"] += 1
        elif wer < 30:
            wer_ranges["20-30%"] += 1
        elif wer < 50:
            wer_ranges["30-50%"] += 1
        elif wer <= 100:
            wer_ranges["50-100%"] += 1
        else:
            wer_ranges[">100%"] += 1
    
    for range_name, count in wer_ranges.items():
        percentage = count / len(valid_results) * 100
        print(f"   {range_name}: {count} ({percentage:.1f}%)")
    
    print("\n" + "="*60)
    print("评估完成")
    print("="*60)
    
    return {
        'total_samples': len(results),
        'valid_samples': len(valid_results),
        'exact_match_rate': exact_match_rate,
        'wer': avg_wer,
        'cer': avg_cer,
        'task_types': dict(task_types)
    }

if __name__ == "__main__":
    import sys
    
    # 默认评估 rank0 的结果
    if len(sys.argv) > 1:
        results_file = sys.argv[1]
    else:
        results_file = "result/stage1/test_results_rank0.json"
    
    if not Path(results_file).exists():
        print(f"错误: 文件不存在: {results_file}")
        print("用法: python evaluate_test_results.py [结果文件路径]")
        exit(1)
    
    evaluate_results(results_file)

