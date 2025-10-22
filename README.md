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

### 3. 训练轻交互三分类模型

```bash
# 可先在 toy 模式验证流程
python mlp_ranker/train_mlp_ranker.py --toy-samples 64 --epochs 1 --batch-size 32

# 使用全部嵌入训练，并保存最优模型
python mlp_ranker/train_mlp_ranker.py --input dataset/train_embeddings.csv --epochs 5 --batch-size 256
```

**train_mlp_ranker.py 常用参数说明**:
- `--input`: 输入嵌入 CSV 文件路径（默认 `dataset/train_embeddings.csv`）
- `--output`: 输出模型保存路径（默认 `mlp_ranker/light_ranker.pt`）
- `--epochs`: 训练轮数（默认 5）
- `--batch-size`: 批大小（默认 256）
- `--lr`: 学习率（默认 1e-3）
- `--weight-decay`: 权重衰减（默认 1e-4）
- `--low-rank`: 双线性交互的低秩维度（默认 128）
- `--mlp-hidden`: 差分特征 MLP 的隐层宽度（默认 512）
- `--test-ratio`: 训练/验证划分比例（默认 0.2 即 8:2）
- `--toy-samples`: toy 模式样本数，设为正数时仅加载指定条数（默认 0）
- `--log-interval`: 训练日志打印间隔（默认 10）
- `--device`: 指定训练设备如 `cuda:0`（默认自动选择）
- `--class-weighted`: 是否启用类别反频次权重，缓解类别不平衡
- `--grad-clip`: 梯度裁剪阈值，默认 1.0，可设为 0 关闭
- `--lr-scheduler`: 学习率调度器，可选 `none`/`cosine`/`plateau`
- `--scheduler-patience`: `plateau` 调度器触发前的耐心轮数（默认 1）
- `--tie-hidden`: tie 分支 MLP 隐层宽度（默认 256）
 - `--normalize`: 对输入嵌入做 L2 归一化（推荐开启）
 - `--dropout`: MLP 与 tie head 的 dropout 比例（默认 0.1）
 - `--random-swap-p`: 训练阶段 A/B 随机对调概率（默认 0.5）
 - `--label-smoothing`: 交叉熵 Label Smoothing（默认 0.05）
 - `--aux-weight`: 辅助对比损失权重（默认 0.2，0 表示关闭）
 - `--tie-mse-weight`: 平局样本分数接近 0 的约束权重（默认 0.5）

推荐命令（更稳健的默认）：

```
python mlp_ranker/train_mlp_ranker.py \
  --input dataset/train_embeddings.csv \
  --epochs 8 --batch-size 256 \
  --lr 1e-3 --weight-decay 1e-4 \
  --lr-scheduler cosine --class-weighted \
  --normalize --dropout 0.1 --random-swap-p 0.5 \
  --label-smoothing 0.05 --aux-weight 0.2 --tie-mse-weight 0.5
```

**process_embeddings.py 常用参数说明**:
- `--input`: 输入的原始数据 CSV 文件路径
- `--output`: 输出的 embedding CSV 文件路径
- `--batch-size`: 批次保存大小（默认100）
- `--test`: 测试模式，仅处理少量数据
- `--test-rows`: 测试模式处理的行数（默认3）

## 特性

- 支持断点续传：意外中断后可从上次位置继续处理
- 批量保存：定期保存进度，防止数据丢失
- GPU 加速：自动检测并使用 CUDA 设备
- 进度可视化：使用 tqdm 显示处理进度

## 三分类轻交互排序器设计思路

- **特征构造**: 对每对嵌入 `(v_a, v_b)` 构造差分 `v_a - v_b`、绝对差分 `|v_a - v_b|` 与 Hadamard 积 `v_a * v_b`，拼接得到 `x ∈ R^{3d}`。  
- **双线性交互头**: 通过低秩线性层 `U, V` 映射到 `r` 维空间，计算元素乘与求和得到主评分 `s_bilin`，捕捉两个向量的协调性。  
- **差分特征 MLP**: 使用两层 GELU MLP 处理 `x` 得到 `s_feat`，补充更丰富的非线性差异建模。  
- **自适应融合**: 引入可学习系数 `α, β` 与偏置 `b`，组合 `s = α·s_bilin + β·s_feat + b`。  
- **三分类输出**: 在主评分基础上额外预测平局 logit `t`，组合 logits `[s, -s, t]`，通过 `softmax` 输出 “A 赢 / B 赢 / 平局” 概率。  
- **训练流程**: 使用 `cross_entropy` 损失；默认 8:2 划分训练与验证集，训练过程中打印每个 epoch 的损失、准确率、均值评分，以及连续批次的概率样例与验证混淆矩阵；当验证准确率提升时保存权重。  
- **推理与调试**: 训练完成后展示若干验证样本的概率，便于快速审查模型行为；用户可根据日志调节 `low_rank`、`mlp_hidden`、`batch_size` 等超参。
- **稳健性增强**: 训练阶段支持层归一化+双线性缩放、梯度裁剪、类别加权和可选学习率调度，并在验证阶段输出三类召回率，方便诊断类别偏差。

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
