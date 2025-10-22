# LLM Classification Finetuning - Kaggle Competition

## 项目简介

本项目针对 Kaggle 的 [LLM Classification Finetuning](https://kaggle.com/competitions/llm-classification-finetuning) 竞赛，目标是预测用户在两个 LLM 聊天机器人对话中的偏好选择。

## 竞赛任务

基于 Chatbot Arena 的对话数据，预测用户在头对头对战中更偏好哪个 LLM 的回答：
- `winner_model_a`: 偏好模型 A 的回答
- `winner_model_b`: 偏好模型 B 的回答
- `winner_tie`: 两个回答同样好

**评估指标**: Log Loss

## 技术方案

本项目使用 **Qwen3-Embedding-0.6B** 模型提取对话文本的语义向量表示：

1. 将用户提示词(prompt)与模型回答(response)拼接
2. 使用 Qwen3-Embedding 模型生成 embedding 向量
3. 基于 embedding 特征训练分类模型预测用户偏好

## 项目结构

```
.
├── dataset/
│   ├── train.csv              # 训练数据集
│   └── train_embeddings.csv   # 生成的 embedding 特征
├── models/
│   └── Qwen3-Embedding-0.6B/  # 本地 embedding 模型
├── mlp_ranker/
│   ├── train_mlp_ranker.py    # 三分类轻交互排序器训练脚本
│   ├── light_ranker.pt        # 训练好的模型（生成于训练过程）
│   └── README.md              # 模型使用说明
├── process_embeddings.py      # embedding 生成脚本
└── test_model.py              # 模型测试脚本
```

## 使用方法

### 1. 测试模型加载

```bash
python test_model.py
```

### 2. 生成训练集 embeddings

```bash
# 完整处理
python process_embeddings.py --input dataset/train.csv --output dataset/train_embeddings.csv

# 测试模式（处理前3行）
python process_embeddings.py --test

# 自定义批次大小
python process_embeddings.py --batch-size 200
```

## MLP排序器架构演进

本项目实现了三种排序器架构方案，从三分类逐步演进到两阶段判别：

### 方案1：双头输出排序器（默认推荐）

**核心思想**：将"判定平局"和"判定胜负"解耦为两个独立任务
- **Tie头**：二分类判定是否为平局（tie vs non-tie）
- **Winner头**：二分类判定A/B谁赢（A wins vs B wins）
- **推理逻辑**：先判断tie头概率，若≥阈值则输出平局，否则使用winner头的argmax

**优势**：
- 任务解耦清晰，训练稳定
- 平局特征与胜负特征可分别优化
- 支持阈值调优和温度校准

**训练命令**：
```bash
python mlp_ranker/train_mlp_ranker.py \
  --input dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --lr 5e-4 --normalize \
  --use-topk-features --top-k 512
```

### 方案2：两阶段排序器（高级优化）

**核心思想**：独立训练Tie头和Winner头，联合推理
- **TieNet**：仅使用相似度特征（cos, L2, 白化差分）
- **WinnerNet**：使用完整差分特征（delta, abs_delta, hadamard）
- **训练策略**：分阶段训练（先预热TieNet，再训练WinnerNet）

**增强特性**：
- PCGrad多损失梯度冲突抑制
- Focal Loss处理困难样本
- 近边界优先采样
- 温度校准 + 占比对齐阈值自动调优

**训练命令**：
```bash
python mlp_ranker/train_two_stage_ranker.py \
  --input dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --lr 5e-4 --normalize \
  --use-pcgrad --calibrate-tie \
  --auto-tie-threshold acc
```

### 方案3：二分类+不确定性建模（实验性）

**核心思想**：只训练P(A wins)二分类器，利用模型不确定性推断平局
- 训练：仅在非平局样本上训练BCE
- 推理：若P ∈ (0.40, 0.60)则判定为平局

**特点**：
- 不强制学习平局特征
- 依赖模型自然的概率校准
- 适合平局样本稀疏的场景

**训练命令**：
```bash
python mlp_ranker/train_binary_with_uncertainty.py \
  --input dataset/train_embeddings.csv \
  --epochs 15 --tie-threshold-low 0.40 --tie-threshold-high 0.60
```

### 架构对比

| 方案 | 稳定性 | 平局召回 | 训练复杂度 | 推荐场景 |
|------|--------|---------|-----------|---------|
| 双头输出 | ⭐⭐⭐⭐ | ⭐⭐⭐ | 中等 | **默认首选** |
| 两阶段 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 高 | 追求极致性能 |
| 二分类+不确定性 | ⭐⭐⭐ | ⭐⭐ | 低 | 快速实验 |

详细文档见 `mlp_ranker/README.md`

## 环境要求

```
Python 3.8+
pandas
torch
transformers
tqdm
numpy
```

## 相关链接

- [竞赛主页](https://kaggle.com/competitions/llm-classification-finetuning)
- [Qwen3-Embedding 模型](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
