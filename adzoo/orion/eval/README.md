# VQA 评估模块

## 概述

本模块提供了基于文本相似度的 VQA（Visual Question Answering）评估功能，无需使用大型语言模型进行打分。

## 评估指标

### 1. BLEU (Bilingual Evaluation Understudy)
- 基于 n-gram 精度
- 值域：0-1，越高越好
- 适合评估短语和句子的相似度

### 2. ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation)
- 基于最长公共子序列 (LCS)
- 综合考虑精确率和召回率
- 值域：0-1，越高越好

### 3. 编辑距离相似度 (Edit Distance Similarity)
- 基于 Levenshtein 距离
- 计算将一个字符串转换为另一个字符串所需的最少编辑操作
- 值域：0-1，越高越好

### 4. 包含度分数 (Containment Score)
- 衡量预测答案包含多少参考答案的关键词
- 值域：0-1，越高越好

### 5. 精确匹配 (Exact Match)
- 完全匹配时得 1 分，否则得 0 分
- 最严格的评估指标

### 综合分数 (Combined Score)
- 以上所有指标的加权平均
- 默认权重：BLEU(0.25), ROUGE-L(0.25), 编辑距离 (0.20), 包含度 (0.15), 精确匹配 (0.15)

## 使用方法

### 方法 1：直接评估已有的 VQA 结果文件

```bash
cd /mnt/shared-nvme/xingao/code/Orion

# 基本用法
python adzoo/orion/eval/evaluate_vqa.py --results_path path/to/vqa_results.json

# 保存评估结果
python adzoo/orion/eval/evaluate_vqa.py --results_path path/to/vqa_results.json --save_path eval_results.json

# 显示详细信息
python adzoo/orion/eval/evaluate_vqa.py --results_path path/to/vqa_results.json --verbose
```

### 方法 2：在测试脚本中自动评估

在 `test.py` 中，评估会自动调用：

```python
# test.py 中已有代码
if args.eval:
    # ... 其他评估 ...
    
    # VQA 评估
    vqa_outputs = [item['text_out'] for item in outputs['bbox_results']]
    vqa_results = dataset.evaluate_vqa(vqa_outputs)
```

### 方法 3：在代码中直接调用

```python
from orion.eval.vqa_evaluator import evaluate_vqa_results

# 准备数据
vqa_results = [
    [  # Sample 1
        {
            'Q': 'What can you observe from the images?',
            'A': ['The scene shows a nighttime street.'],
            'gt': 'The scene depicts a nighttime urban street illuminated by streetlights.'
        },
        {
            'Q': 'Where are the critical objects?',
            'A': ['Car 24 meters ahead.'],
            'gt': 'Car at <2.78, 24.39> is 24.39 meters ahead.'
        }
    ],
    [  # Sample 2
        ...
    ]
]

# 运行评估
results = evaluate_vqa_results(vqa_results, verbose=True)

# 查看结果
print(f"Combined Score: {results['overall']['combined']:.4f}")
print(f"BLEU: {results['overall']['bleu']:.4f}")
print(f"ROUGE-L: {results['overall']['rouge_l']:.4f}")
```

## 输出格式

### 输入格式要求

```json
[
  [
    {
      "Q": "问题文本",
      "A": ["模型预测答案"],
      "gt": "真实答案"
    },
    ...
  ],
  ...
]
```

每个样本包含 3 个问题（或其他数量），每个问题是一个字典，包含：
- `Q`: 问题文本
- `A`: 模型预测的答案（可以是字符串或字符串列表）
- `gt`: 真实答案（ground truth）

### 输出格式

```json
{
  "total_samples": 100,
  "total_questions": 300,
  "overall": {
    "bleu": 0.1234,
    "rouge_l": 0.5678,
    "edit_distance": 0.4321,
    "containment": 0.6543,
    "exact_match": 0.0123,
    "combined": 0.3456
  },
  "by_question_type": {
    "scene_description": {
      "count": 100,
      "combined_score": 0.3789,
      "bleu": 0.1456,
      "rouge_l": 0.5890
    },
    "critical_objects": {
      "count": 100,
      "combined_score": 0.3234,
      "bleu": 0.1123,
      "rouge_l": 0.5567
    },
    "reasoning": {
      "count": 100,
      "combined_score": 0.3345,
      "bleu": 0.1123,
      "rouge_l": 0.5456
    }
  }
}
```

## 问题类型分类

评估模块会自动将问题分为以下类型：

1. **scene_description**: 场景描述类问题
   - 包含关键词：describe, summary, overview, conditions

2. **critical_objects**: 关键物体类问题
   - 包含关键词：critical, object, impact, influence

3. **reasoning**: 推理类问题
   - 包含关键词：behavior, reason, why, decision

4. **planning**: 规划类问题
   - 包含关键词：planning, trajectory, plan

5. **other**: 其他类型问题

## 自定义权重

可以通过修改 `compute_vqa_score` 函数的 `weights` 参数来自定义各指标的权重：

```python
from orion.eval.vqa_evaluator import compute_vqa_score

custom_weights = {
    'bleu': 0.3,
    'rouge_l': 0.3,
    'edit_distance': 0.2,
    'containment': 0.1,
    'exact_match': 0.1,
}

scores = compute_vqa_score(prediction, reference, weights=custom_weights)
```

## 注意事项

1. **文本预处理**: 所有文本在比较前会进行标准化处理（转小写、去除标点、去除多余空格）

2. **空答案处理**: 如果预测或参考答案为空，相关指标会返回 0

3. **评估速度**: 基于文本相似度的评估非常快，适合大规模评估

4. **评估局限性**: 
   - 文本相似度无法完全捕捉语义层面的准确性
   - 对于同义词、不同表达方式但意思相同的情况可能评分较低
   - 建议结合人工评估使用

## 文件结构

```
adzoo/orion/eval/
├── __init__.py              # 模块初始化
├── vqa_evaluator.py         # 核心评估逻辑
├── evaluate_vqa.py          # 命令行评估脚本
└── convert_and_evaluate.py  # 格式转换和评估示例
```

## 参考

- BLEU: [Papineni et al., 2002](https://aclanthology.org/P02-1040/)
- ROUGE: [Lin, 2004](https://aclanthology.org/W04-1013/)
- Levenshtein Distance: [Levenshtein, 1966](https://en.wikipedia.org/wiki/Levenshtein_distance)
