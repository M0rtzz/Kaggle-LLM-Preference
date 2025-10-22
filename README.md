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

### 参数说明

- `--input`: 输入的训练数据 CSV 文件路径
- `--output`: 输出的 embedding CSV 文件路径
- `--batch-size`: 批次保存大小（默认100）
- `--test`: 测试模式，仅处理少量数据
- `--test-rows`: 测试模式处理的行数（默认3）

## 特性

- 支持断点续传：意外中断后可从上次位置继续处理
- 批量保存：定期保存进度，防止数据丢失
- GPU 加速：自动检测并使用 CUDA 设备
- 进度可视化：使用 tqdm 显示处理进度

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
