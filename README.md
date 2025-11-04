# LLM Classification Finetuning - Kaggle Competition

## 项目简介

本项目针对 Kaggle 的 [LLM Classification Finetuning](https://kaggle.com/competitions/llm-classification-finetuning) 竞赛，目标是预测用户在两个 LLM 聊天机器人对话中的偏好选择。

## 竞赛任务

基于 Chatbot Arena 的对话数据，预测用户在头对头对战中更偏好哪个 LLM 的回答：
- `winner_model_a`: 偏好模型 A 的回答
- `winner_model_b`: 偏好模型 B 的回答
- `winner_tie`: 两个回答同样好

**评估指标**: Log Loss

## 项目演进历程

本项目经历了从简单到复杂、从单一模型到多方案融合的完整探索过程：

### 第一阶段：基础架构搭建（提交 #02d8f29 - #4214d14）
- ✅ 搭建 Qwen3-Embedding-0.6B 嵌入生成管道
- ✅ 实现批量 embedding 提取脚本（`process_embeddings.py`）
- ✅ 数据词嵌入处理模块上线

### 第二阶段：MLP分类器初探（提交 #dd16fd2 - #432751c）
- ✅ 初步 MLP 训练流程设计（三分类方案）
- ✅ 优化训练流程：引入验证集、学习率调度
- 💡 **发现问题**：三分类混淆平局与胜负特征，平局召回率不稳定

### 第三阶段：架构重构与多方案探索（提交 #a2e6e25 - #a149fc2）
- 🔄 **重大重构**：从三分类改为二分类+置信度建模
- ✅ 探索双头输出架构（Tie头 + Winner头）
- ✅ 探索两阶段训练（TieNet + WinnerNet 独立训练）
- ✅ 探索二分类+不确定性建模（仅训练 P(A wins)）
- ✅ 数据处理优化：引入统计分析、特征工程增强
- 💡 **核心洞察**：平局判定应与胜负判定解耦，避免梯度冲突

### 第四阶段：多种训练方式尝试（提交 #cee6847 - #a8d17cf）
- ✅ PCGrad 多损失梯度冲突抑制
- ✅ Focal Loss 处理困难样本
- ✅ 近边界优先采样策略
- ✅ 温度校准与阈值自动调优
- 📁 整理代码：将探索方案迁移至 `mlp_ranker/explore/` 目录

### 第五阶段：SAE稀疏自编码器引入（提交 #5f63e9c - #64f2a62）
- 🚀 **创新尝试**：使用 Batch Top-K 稀疏自编码器（SAE）进行平局判别
- ✅ 实现 SAE 平局/非平局特征分离（`sae_tie_split.py`）
- ✅ 实现 SAE 线性分类器（`sae_linear_classifier.py`）
- ✅ SAE 分类器优化：特征选择策略（effect/L1/manual）
- 💡 **发现**：SAE 能自动发现平局判别的稀疏特征组合

### 第六阶段：联合训练与集成（提交 #b2dccba - #289da5e）
- ✅ 文件夹格式整理：明确区分 `explore/` 与 `sae_classify/`
- 🎯 **终极方案**：联合训练 SAE 线性平局头与 BinaryRanker 胜负头（`train_three_class_joint.py`）
- ✅ 调整联合模型的 logit 尺度，平衡平局/胜负预测
- ✅ 合并 PR #1：investigate-joint-training-impact-on-model-performance
- 💡 **核心理念**：SAE 负责平局判别（稀疏特征），BinaryRanker 负责胜负判别（密集差分特征）

## 项目结构

```
.
├── dataset/
│   ├── train.csv              # 训练数据集
│   └── train_embeddings.csv   # 生成的 embedding 特征
├── models/
│   └── Qwen3-Embedding-0.6B/  # 本地 embedding 模型
├── mlp_ranker/                # MLP排序器模块
│   ├── explore/               # 探索性方案（历史记录）
│   │   ├── train_three_class_classify.py      # 方案A：经典三分类
│   │   ├── train_two_header_classify.py       # 方案B：双头输出（Tie头+Winner头）
│   │   ├── train_two_stage_ranker.py          # 方案C：两阶段训练（TieNet+WinnerNet）
│   │   ├── train_binary_with_uncertainty.py   # 方案D：二分类+不确定性建模
│   │   └── train_binary_no_tie.py             # 方案E：纯二分类（忽略平局）
│   ├── sae_classify/          # SAE稀疏自编码器方案
│   │   ├── sae_tie_split.py                   # SAE平局/非平局特征分离训练
│   │   └── sae_linear_classifier.py           # SAE线性分类器训练
│   ├── train_three_class_joint.py  # ⭐ 当前主力：联合训练SAE+BinaryRanker
│   ├── diagnose_embeddings.py      # 嵌入质量诊断工具
│   └── README.md                   # 详细技术文档
├── process_embeddings.py      # embedding 生成脚本
└── test_model.py              # 模型加载测试脚本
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

## 方案总览

本项目演进过程中探索了多种架构，当前推荐方案：

### 🏆 当前主力方案：联合训练SAE+BinaryRanker

**文件**：`mlp_ranker/train_three_class_joint.py`

**核心架构**：
```
输入特征 → SAE编码 → 线性平局头 → tie_logit
       ↘ BinaryRanker → winner_logits

推理逻辑：
  tie_prob = sigmoid(tie_logit)
  if tie_prob >= threshold:
      预测 = 平局
  else:
      预测 = argmax(softmax(winner_logits))
```

**设计理念**：
1. **SAE（稀疏自编码器）**负责平局判别
   - 使用 Top-K 稀疏门控，自动发现平局判别的关键特征组合
   - 仅使用高维稀疏激活中的 Top-16 特征
   - 可选特征选择：effect size / L1 logistic / manual

2. **BinaryRanker**负责胜负判别
   - 使用密集差分特征：[v1-v2, |v1-v2|, v1⊙v2]
   - 二分类头：P(A wins) vs P(B wins)
   - 结合双线性相似度增强判别能力

**训练命令**：
```bash
# 完整训练
python mlp_ranker/train_three_class_joint.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --epochs 15 --batch-size 512 \
  --lr 1e-4 --normalize \
  --selection effect --topk 16

# 快速测试
python mlp_ranker/train_three_class_joint.py \
  --input dataset/train_embeddings.csv \
  --epochs 5 --test-size 0.3
```

**关键参数**：
- `--checkpoint`：预训练的SAE检查点路径
- `--selection`：SAE特征选择策略（effect/l1/manual/all）
- `--topk`：保留的Top-K SAE隐层特征数
- `--normalize`：输入embedding L2归一化（强烈推荐）
- `--tie-loss-weight`：平局损失权重（默认1.0）
- `--winner-loss-weight`：胜负损失权重（默认1.0）
- `--tie-logit-scale`：平局logit缩放因子（默认1.0）
- `--winner-logit-scale`：胜负logit缩放因子（默认1.0）

---

### 📚 历史探索方案（存放于 `mlp_ranker/explore/`）

**方案A：经典三分类** (`train_three_class_classify.py`)
- 直接输出 3-way softmax
- ❌ 问题：平局与胜负特征混淆，梯度冲突

**方案B：双头输出** (`train_two_header_classify.py`)
- Tie头（二分类）+ Winner头（二分类）
- ✅ 任务解耦，训练稳定
- 详见 `mlp_ranker/README.md`

**方案C：两阶段训练** (`train_two_stage_ranker.py`)
- TieNet + WinnerNet 独立训练
- ✅ PCGrad、Focal Loss、近边界采样
- 详见 `mlp_ranker/README.md`

**方案D：二分类+不确定性** (`train_binary_with_uncertainty.py`)
- 仅训练 P(A wins)，不确定区间判定平局
- ⚠️ 平局召回依赖概率校准质量

**方案E：纯二分类** (`train_binary_no_tie.py`)
- 完全忽略平局，仅判别胜负
- ❌ 不适用于本竞赛（需预测平局）

---

### 🧪 Transformer 联合训练（实验）

**文件**：`mlp_ranker/train_three_class_transformer.py`

**默认超参（已内置，直接运行即可）**：
- `--epochs 12`，`--lr 3e-4`，`--weight-decay 1e-2`
- `--label-smoothing 0.05`，`--val-metric macro_f1`
- `--transformer-layers 1`，`--transformer-dim 128`，`--transformer-ffn-dim 256`，`--transformer-dropout 0.3`
- 学习率调度：Warmup(2 epoch) + Cosine

**运行**：
```bash
python mlp_ranker/train_three_class_transformer.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt
```

说明：该脚本联合训练 Transformer 胜负头 + SAE 线性平局头。为抑制过拟合，默认降低模型容量并增强正则；引入 Warmup+Cosine 调度与标签平滑。

可选增强（默认关闭）：
- 层级后处理阈值：`--tie-margin 0.15`（示例）
  - 规则：若 `max(PA,PB) - PTie < margin` 判为平局；可显著提升 Tie 召回。
- Focal Loss：`--loss focal --focal-gamma 1.5`（建议与 `--label-smoothing 0.0` 搭配）
- Tie 头专用 Dropout：`--tie-dropout 0.2`（不设则与 Transformer dropout 一致）

平局优先的参考命令：
```bash
python mlp_ranker/train_three_class_transformer.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --class-weight manual --manual-class-weights 0.95,0.95,1.6 \
  --label-smoothing 0.0 --val-metric tie_f1 --tie-margin 0.15
```

### 🔬 SAE稀疏自编码器方案（存放于 `mlp_ranker/sae_classify/`）

**SAE平局/非平局特征分离** (`sae_tie_split.py`)
- 训练 Batch Top-K SAE 自编码器
- 分析平局/非平局样本的隐层激活模式
- 统计差异最明显的 Top-K 特征

**训练命令**：
```bash
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input dataset/train_embeddings.csv \
  --hidden-dim 512 --topk 16 \
  --epochs 20 --batch-size 512
```

**SAE线性分类器** (`sae_linear_classifier.py`)
- 加载预训练SAE，冻结编码器
- 在SAE隐层激活上训练线性分类器
- 支持特征选择：effect size / L1 regularization / manual

**训练命令**：
```bash
python mlp_ranker/sae_classify/sae_linear_classifier.py \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --selection effect --topk 16
```

---

### 方案对比

| 方案 | 平局建模 | 胜负建模 | 稳定性 | 平局召回 | 推荐场景 |
|------|---------|---------|--------|---------|---------|
| **联合训练SAE+BR** | SAE稀疏特征 | BinaryRanker密集差分 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | **生产推荐** |
| 双头输出（explore） | Tie头MLP | Winner头MLP | ⭐⭐⭐⭐ | ⭐⭐⭐ | 探索基线 |
| 两阶段（explore） | TieNet独立 | WinnerNet独立 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 性能对比 |
| 二分类+不确定性 | 隐式（不确定区间） | 显式二分类 | ⭐⭐⭐ | ⭐⭐ | 快速实验 |

详细文档见 `mlp_ranker/README.md`

## 关键洞察与设计原则

### 💡 核心洞察

1. **平局≠不确定性**
   - ❌ 错误理解：平局是模型不确定时的"兜底"选择
   - ✅ 正确理解：平局是用户主动判定"两个回答同样好"的显式标签
   - 📊 数据证明：平局样本具有独特的特征模式（SAE发现稀疏激活组合）

2. **解耦平局与胜负判定**
   - 传统三分类假设 P(A赢)、P(B赢)、P(平局) 相互独立 → ❌ 不成立
   - 平局判定本质：评估"难以区分A和B"的程度
   - 胜负判定本质：在非平局前提下，评估"A相对B的优势"

3. **稀疏特征 vs 密集特征**
   - **平局判别**：需要少量关键特征组合（相似度、一致性指标）→ SAE稀疏编码
   - **胜负判别**：需要全局差分信息（方向性、幅度）→ 密集差分特征

4. **logit尺度校准的重要性**
   - SAE线性头输出：logit尺度受稀疏特征范围影响
   - BinaryRanker输出：logit尺度受MLP深度和激活函数影响
   - 需要独立调整 `--tie-logit-scale` 和 `--winner-logit-scale` 平衡两者

### 🛠️ 嵌入质量诊断工具

**文件**：`mlp_ranker/diagnose_embeddings.py`

在训练分类器前，建议先诊断embedding的判别能力：

```bash
python mlp_ranker/diagnose_embeddings.py \
  --input dataset/train_embeddings.csv \
  --test-size 0.2
```

**输出指标**：
- 余弦相似度分布（按类别）
- L2距离分布（按类别）
- 简单基线分类器准确率
- 特征空间可视化（t-SNE降维）

**诊断准则**：
- ✅ 如果余弦相似度能区分A赢/B赢 → embedding质量良好
- ⚠️ 如果平局样本与非平局样本重叠严重 → 需要更强的embedding模型
- ❌ 如果简单基线准确率 < 40% → embedding完全不适用，需重新提取

---

## 快速开始

### 第一步：生成 embeddings

```bash
# 完整处理
python process_embeddings.py \
  --input dataset/train.csv \
  --output dataset/train_embeddings.csv

# 测试模式（处理前3行）
python process_embeddings.py --test
```

### 第二步：诊断 embedding 质量（推荐）

```bash
python mlp_ranker/diagnose_embeddings.py \
  --input dataset/train_embeddings.csv
```

### 第三步：选择训练方案

#### 方案1：联合训练 SAE+BinaryRanker（推荐）

**步骤1：训练SAE自编码器**
```bash
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input dataset/train_embeddings.csv \
  --hidden-dim 512 --topk 16 \
  --epochs 20 --batch-size 512
```

**步骤2：联合训练三分类模型**
```bash
python mlp_ranker/train_three_class_joint.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --epochs 15 --batch-size 512 \
  --selection effect --topk 16
```

#### 方案2：探索历史方案（对比实验）

```bash
# 双头输出
python mlp_ranker/explore/train_two_header_classify.py \
  --input dataset/train_embeddings.csv \
  --epochs 15 --normalize

# 两阶段训练
python mlp_ranker/explore/train_two_stage_ranker.py \
  --input dataset/train_embeddings.csv \
  --epochs 15 --normalize --use-pcgrad
```

---

## 环境要求

```
Python 3.8+
pandas>=1.3.0
torch>=1.10.0
transformers>=4.20.0
tqdm
numpy
scikit-learn>=1.0.0
```

**安装依赖**：
```bash
pip install pandas torch transformers tqdm numpy scikit-learn
```

## 常见问题

### Q1: 训练时loss突然暴涨？
**A**: 梯度爆炸，解决方案：
```bash
--lr 1e-4          # 降低学习率
--grad-clip 0.3    # 加强梯度裁剪
--normalize        # 强制输入归一化
```

### Q2: 平局召回率为0？
**A**: 阈值设置问题：
- 联合训练方案：降低 `--tie-threshold`（默认0.5 → 0.4）
- 检查训练日志中的平局样本统计

### Q3: 如何选择SAE隐层特征数？
**A**:
- 默认 `--topk 16` 适用于大多数场景
- 数据量大（>10k）：可增至 32
- 平局样本稀疏：减至 8-12

### Q4: 联合训练时SAE和BR的损失权重如何调整？
**A**:
- 默认都是1.0，平衡训练
- 若平局召回率低：增大 `--tie-loss-weight`（1.0 → 1.5）
- 若胜负准确率低：增大 `--winner-loss-weight`（1.0 → 1.5）

---

## 相关链接

- [竞赛主页](https://kaggle.com/competitions/llm-classification-finetuning)
- [Qwen3-Embedding 模型](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [稀疏自编码器（SAE）原理](https://transformer-circuits.pub/2023/monosemantic-features)
