# Stage1 音频对齐训练结果评估指南

## 一、测试结果文件结构

测试完成后，会生成以下文件：
```
/output/test/{RUN_NAME}/
├── test_results_rank0.json  # GPU 0 的结果
├── test_results_rank1.json  # GPU 1 的结果
└── all_results.json         # 自动合并后的所有结果
```

每个结果文件包含：
```json
[
  {
    "video": "视频路径",
    "image": null,
    "prompt": "问题/提示",
    "ref": "参考答案",
    "audio": "音频路径",
    "use_audio": true,
    "should_use": true,
    "pred": "模型生成的回答"
  },
  ...
]
```

## 二、评估方法

### 方法1：使用标准 Benchmark 评估脚本（推荐）

如果你的测试数据集是标准的 audio-visual QA benchmark（如 Video-MME, AVUT, Video-Holmes 等），可以使用项目自带的评估脚本：

```bash
# 1. 进入项目目录
cd /code/video_SALMONN2_plus

# 2. 运行评估脚本
bash scripts/evaluate.sh /output/test/{RUN_NAME}/all_results.json
```

**注意**：需要设置 `OPENAI_API_KEY` 环境变量（用于 GPT 评估）

### 方法2：手动评估（自定义数据集）

#### 2.1 简单对比评估

创建一个简单的评估脚本：

```python
import json

# 读取结果文件
with open('/output/test/{RUN_NAME}/all_results.json', 'r') as f:
    results = json.load(f)

# 统计指标
total = len(results)
exact_match = 0
contains_ref = 0

for item in results:
    pred = item.get('pred', '').strip().lower()
    ref = item.get('ref', '').strip().lower()
    
    if pred == ref:
        exact_match += 1
    if ref in pred or pred in ref:
        contains_ref += 1

print(f"总样本数: {total}")
print(f"完全匹配: {exact_match} ({exact_match/total*100:.2f}%)")
print(f"部分匹配: {contains_ref} ({contains_ref/total*100:.2f}%)")
```

#### 2.2 使用 BLEU/ROUGE 指标

```python
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

bleu_scores = []
rouge_scores = []

for item in results:
    pred = item.get('pred', '')
    ref = item.get('ref', '')
    
    # BLEU
    bleu = sentence_bleu([ref.split()], pred.split())
    bleu_scores.append(bleu)
    
    # ROUGE
    rouge = scorer.score(ref, pred)
    rouge_scores.append(rouge)

print(f"平均 BLEU: {sum(bleu_scores)/len(bleu_scores):.4f}")
print(f"平均 ROUGE-1: {sum(r['rouge1'].fmeasure for r in rouge_scores)/len(rouge_scores):.4f}")
print(f"平均 ROUGE-2: {sum(r['rouge2'].fmeasure for r in rouge_scores)/len(rouge_scores):.4f}")
print(f"平均 ROUGE-L: {sum(r['rougeL'].fmeasure for r in rouge_scores)/len(rouge_scores):.4f}")
```

#### 2.3 人工评估音频对齐质量

对于音频对齐任务，重点评估：

1. **音频理解准确性**：模型是否正确理解了音频内容？
2. **文本生成质量**：生成的文本是否流畅、准确？
3. **对齐质量**：音频特征是否与文本描述对齐？

可以抽样检查：
```python
import random

# 随机抽样 10 个样本进行人工评估
sample_size = min(10, len(results))
samples = random.sample(results, sample_size)

for i, item in enumerate(samples, 1):
    print(f"\n样本 {i}/{sample_size}")
    print(f"音频: {item.get('audio', 'N/A')}")
    print(f"问题: {item.get('prompt', 'N/A')}")
    print(f"参考答案: {item.get('ref', 'N/A')}")
    print(f"模型回答: {item.get('pred', 'N/A')}")
    print("-" * 80)
```

### 方法3：使用 GPT 评估（需要 API Key）

如果数据集有标准格式，可以使用项目自带的 GPT 评估：

```bash
# 设置 API Key
export OPENAI_API_KEY='your-api-key'

# 运行评估
bash scripts/evaluate.sh /output/test/{RUN_NAME}/all_results.json evaluation_results.json
```

## 三、针对 Stage1 音频对齐的特殊评估

### 3.1 音频-文本对齐质量

Stage1 主要训练了：
- **Audio Encoder**：音频特征提取
- **Q-Former**：音频到文本的对齐

评估重点：
1. **音频理解**：模型能否正确理解音频内容？
2. **文本生成**：生成的文本是否准确描述音频？
3. **对齐效果**：音频特征是否与文本语义对齐？

### 3.2 建议的评估流程

```python
#!/usr/bin/env python3
"""
Stage1 音频对齐评估脚本
"""
import json
import os

def evaluate_stage1_results(result_file):
    """评估 Stage1 音频对齐结果"""
    with open(result_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print("=" * 80)
    print("Stage1 音频对齐训练结果评估")
    print("=" * 80)
    print(f"总样本数: {len(results)}")
    
    # 统计使用音频的样本
    audio_samples = [r for r in results if r.get('use_audio', False)]
    print(f"使用音频的样本: {len(audio_samples)} ({len(audio_samples)/len(results)*100:.1f}%)")
    
    # 统计有效样本
    valid_samples = [r for r in results if r.get('should_use', True)]
    print(f"有效样本: {len(valid_samples)}")
    
    # 简单匹配统计
    exact_match = sum(1 for r in valid_samples 
                     if r.get('pred', '').strip().lower() == r.get('ref', '').strip().lower())
    print(f"完全匹配: {exact_match}/{len(valid_samples)} ({exact_match/len(valid_samples)*100:.2f}%)")
    
    # 显示一些示例
    print("\n" + "=" * 80)
    print("示例结果（前 5 个）:")
    print("=" * 80)
    for i, item in enumerate(valid_samples[:5], 1):
        print(f"\n示例 {i}:")
        print(f"  音频: {os.path.basename(item.get('audio', 'N/A'))}")
        print(f"  问题: {item.get('prompt', 'N/A')[:100]}...")
        print(f"  参考答案: {item.get('ref', 'N/A')}")
        print(f"  模型回答: {item.get('pred', 'N/A')}")
    
    return results

if __name__ == "__main__":
    result_file = "/output/test/{RUN_NAME}/all_results.json"  # 请修改为实际路径
    evaluate_stage1_results(result_file)
```

## 四、评估指标说明

### 4.1 对于音频对齐任务

- **准确率（Accuracy）**：完全匹配的比例
- **BLEU 分数**：文本生成质量
- **ROUGE 分数**：文本召回率
- **人工评估**：音频理解和对齐质量

### 4.2 对于标准 Benchmark

- **Video-MME**：多模态理解准确率
- **AVUT**：音频-视觉理解任务准确率
- **Video-Holmes**：视频推理任务准确率

## 五、快速评估命令

```bash
# 1. 合并结果（如果还没合并）
cd /output/test/{RUN_NAME}
python3 -c "
import json, glob
files = sorted(glob.glob('test_results_rank*.json'))
all_results = []
for f in files:
    with open(f) as fp:
        all_results.extend(json.load(fp))
with open('all_results.json', 'w') as fp:
    json.dump(all_results, fp, indent=2, ensure_ascii=False)
print(f'合并完成，共 {len(all_results)} 条结果')
"

# 2. 简单统计
python3 -c "
import json
with open('all_results.json') as f:
    results = json.load(f)
total = len(results)
exact = sum(1 for r in results if r.get('pred','').strip().lower() == r.get('ref','').strip().lower())
print(f'总样本: {total}, 完全匹配: {exact} ({exact/total*100:.2f}%)')
"
```

## 六、注意事项

1. **测试参数**：确保测试时使用的 `--max_frames` 和 `--max_pixels` 与训练时一致（推荐 768 和 61250）
2. **数据格式**：确保测试数据集格式正确，包含 `prompt`、`ref`、`audio` 等字段
3. **音频处理**：确保音频文件路径正确且可访问
4. **结果保存**：测试结果会自动保存，记得备份重要结果

