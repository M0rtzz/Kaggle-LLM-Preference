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
- ✅ 联合训练方案：SAE 线性平局头与 BinaryRanker 胜负头（`train_three_class_joint.py`）
- ✅ Transformer 联合训练方案（`train_three_class_transformer.py`）
- ✅ 调整联合模型的 logit 尺度，平衡平局/胜负预测
- ✅ 合并 PR #1：investigate-joint-training-impact-on-model-performance
- 💡 **核心理念**：SAE 负责平局判别（稀疏特征），BinaryRanker 负责胜负判别（密集差分特征）

### 第七阶段：级联推理方案（当前最佳）
- 🏆 **终极方案**：级联三分类推理（`eval_three_class_cascade.py`）
- ✅ 完全解耦平局判定与胜负判定的推理流程
- ✅ 第一步：SAE 线性分类器判定平局/非平局
- ✅ 第二步：无平局二分类模型判定 A 赢/B 赢
- 💡 **核心优势**：彻底避免梯度冲突，各模型专注单一任务，性能最优

### 第八阶段：实验分析工具与可视化（提交 #65bb94c - #9d70c47）
- 📊 准确率计算方式修改：引入更精细的评估指标
- 🔬 实验输出格式优化：统一训练日志与评估报告格式
- 📈 **新增全面实验套件**（`eval_three_class_cascade.py --run-experiments`）：
  - ✅ 阈值扫描分析：测试不同平局阈值对整体准确率的影响
  - ✅ ROC 曲线分析：绘制三类 ROC 曲线与 AUC 分数
  - ✅ 精确率-召回率曲线：分析类别不平衡下的性能权衡
  - ✅ 级联阶段性能分解：量化各阶段错误传播影响
  - ✅ 置信度校准分析：使用 ECE 指标评估概率校准质量
  - ✅ 混淆矩阵热力图：可视化分类混淆模式
  - ✅ 置信度分段错误分析：分析不同置信度区间的错误率分布
- 🎨 可视化输出：所有实验图表保存至 `mlp_ranker/experiment_results/`
- 💡 **核心价值**：全方位诊断级联分类器性能，定位瓶颈环节，指导超参数调优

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
│   │   └── train_binary_no_tie.py             # 方案E：无平局二分类（级联方案依赖）
│   ├── sae_classify/          # SAE稀疏自编码器方案
│   │   ├── sae_tie_split.py                   # SAE平局/非平局特征分离训练
│   │   └── sae_linear_classifier.py           # SAE线性分类器训练
│   ├── experiment_results/    # 📊 实验可视化结果（使用 --run-experiments 生成）
│   │   ├── threshold_sweep_metrics.png        # 阈值扫描性能曲线
│   │   ├── roc_curves.png                     # ROC曲线与AUC分数
│   │   ├── precision_recall_curves.png        # 精确率-召回率曲线
│   │   ├── cascade_stage_performance.png      # 级联阶段性能分解
│   │   ├── confidence_calibration.png         # 置信度校准图
│   │   ├── confusion_matrix_heatmap.png       # 混淆矩阵热力图
│   │   └── error_analysis_by_confidence.png   # 置信度分段错误分析
│   ├── eval_three_class_cascade.py  # 🏆 当前最佳：级联三分类推理（含实验套件）
│   ├── train_three_class_joint.py   # 联合训练SAE+BinaryRanker（备选方案）
│   ├── train_three_class_transformer.py  # Transformer联合训练（实验方案）
│   ├── diagnose_embeddings.py       # 嵌入质量诊断工具
│   └── README.md                    # 详细技术文档
├── process_embedings.py      # embedding 生成脚本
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

### 🏆 当前最佳方案：级联三分类推理

**文件**：`mlp_ranker/eval_three_class_cascade.py`

**核心架构**：
```
第一步：平局判定
  输入特征 → SAE编码 → 线性分类器 → P(tie)
  if P(tie) >= threshold: 预测 = 平局

第二步：胜负判定（仅对非平局样本）
  输入特征 → 无平局二分类模型 → P(A wins)
  预测 = A赢 或 B赢

最终输出：三分类标签（0=A赢，1=B赢，2=平局）
```

**设计理念**：
1. **完全解耦**：平局判定与胜负判定在推理时完全分离，无梯度冲突
2. **专注单一任务**：
   - SAE 线性分类器专注平局判别（二分类：tie vs non-tie）
   - 无平局二分类模型专注胜负判别（二分类：A wins vs B wins）
3. **级联推理**：先判定是否平局，非平局样本再进行胜负判定
4. **最优性能**：各模型专注单一任务，避免多任务学习的权衡

**完整训练流程（三步）**：

#### 步骤1：训练 SAE 稀疏自编码器

```bash
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input dataset/train_embeddings.csv \
  --hidden-dim 512 \
  --topk 16 \
  --epochs 20 \
  --batch-size 512 \
  --normalize \
  --output mlp_ranker/artifacts/sae_tie_split.pt
```

**说明**：训练 Batch Top-K 稀疏自编码器，用于提取平局判别的稀疏特征

#### 步骤2：训练 SAE 线性分类器（平局判定）

```bash
python mlp_ranker/sae_classify/sae_linear_classifier.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --selection effect \
  --topk 16 \
  --epochs 10 \
  --batch-size 512 \
  --linear-output mlp_ranker/artifacts/sae_linear_classifier_latest.npz
```

**说明**：在 SAE 隐层激活上训练线性分类器，专门用于平局/非平局二分类

#### 步骤3：训练无平局二分类模型（胜负判定）

```bash
python mlp_ranker/explore/train_binary_no_tie.py \
  --input dataset/train_embeddings.csv \
  --epochs 20 \
  --batch-size 256 \
  --lr 5e-4 \
  --artifacts-dir mlp_ranker/artifacts
```

**说明**：仅使用非平局样本训练二分类模型，专门用于 A 赢/B 赢判定

#### 推理阶段：级联三分类评估

```bash
# 基础评估：计算准确率与混淆矩阵
python mlp_ranker/eval_three_class_cascade.py \
  --input dataset/train_embeddings.csv \
  --sae-checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --tie-linear mlp_ranker/artifacts/sae_linear_classifier_latest.npz \
  --winner-model mlp_ranker/artifacts/binary_no_tie_model.pt

# 全面实验分析：生成7张诊断图表
python mlp_ranker/eval_three_class_cascade.py \
  --input dataset/train_embeddings.csv \
  --sae-checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --tie-linear mlp_ranker/artifacts/sae_linear_classifier_latest.npz \
  --winner-model mlp_ranker/artifacts/binary_no_tie_model.pt \
  --run-experiments
```

**可选参数**：
- `--override-tie-threshold 0.5`：覆盖线性分类器的默认阈值
- `--device cuda`：指定计算设备
- `--run-experiments`：运行完整实验套件并生成可视化图表

**实验套件说明**（使用 `--run-experiments` 启用）：
1. **阈值扫描分析**：测试 0.1-0.9 范围内不同平局阈值对整体准确率、平局召回率的影响
2. **ROC 曲线分析**：绘制三类 ROC 曲线与 AUC 分数，评估分类器判别能力
3. **精确率-召回率曲线**：分析类别不平衡下的性能权衡
4. **级联阶段性能分解**：量化平局判定阶段、胜负判定阶段的准确率与错误传播
5. **置信度校准分析**：使用 Expected Calibration Error (ECE) 指标评估概率校准质量
6. **混淆矩阵热力图**：可视化三类之间的混淆模式（支持原始计数与归一化视图）
7. **置信度分段错误分析**：分析不同置信度区间（低/中/高）的错误率分布

所有图表保存至 `mlp_ranker/experiment_results/` 目录，文件名见项目结构部分

**优势总结**：
- ✅ 完全解耦平局判定与胜负判定，无梯度冲突
- ✅ 各模型专注单一任务，训练稳定
- ✅ 推理流程清晰，易于调优
- ✅ 平局召回率和胜负准确率均优于联合训练方案

---

### 📚 其他训练方案

#### 方案1：联合训练 SAE+BinaryRanker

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

**训练命令**：
```bash
# 步骤1：训练SAE自编码器（同级联方案步骤1）
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input dataset/train_embeddings.csv \
  --hidden-dim 512 --topk 16 \
  --epochs 20 --batch-size 512

# 步骤2：联合训练三分类模型
python mlp_ranker/train_three_class_joint.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --epochs 15 --batch-size 512 \
  --lr 1e-4 --normalize \
  --selection effect --topk 16
```

**关键参数**：
- `--checkpoint`：预训练的SAE检查点路径
- `--selection`：SAE特征选择策略（effect/l1/manual/all）
- `--topk`：保留的Top-K SAE隐层特征数
- `--normalize`：输入embedding L2归一化（强烈推荐）
- `--tie-loss-weight 1.0`：平局损失权重
- `--winner-loss-weight 1.0`：胜负损失权重
- `--tie-logit-scale 1.0`：平局logit缩放因子
- `--winner-logit-scale 1.0`：胜负logit缩放因子

**特点**：
- ✅ SAE稀疏特征负责平局判别
- ✅ BinaryRanker密集差分特征负责胜负判别
- ⚠️ 存在多任务学习的梯度权衡问题

---

#### 方案2：Transformer 联合训练（实验）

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

**说明**：该脚本联合训练 Transformer 胜负头 + SAE 线性平局头。为抑制过拟合，默认降低模型容量并增强正则；引入 Warmup+Cosine 调度与标签平滑。

**可选增强**（默认关闭）：
- 层级后处理阈值：`--tie-margin 0.15`（示例）
  - 规则：若 `max(PA,PB) - PTie < margin` 判为平局；可显著提升 Tie 召回。
- Focal Loss：`--loss focal --focal-gamma 1.5`（建议与 `--label-smoothing 0.0` 搭配）
- Tie 头专用 Dropout：`--tie-dropout 0.2`（不设则与 Transformer dropout 一致）

**平局优先的参考命令**：
```bash
python mlp_ranker/train_three_class_transformer.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --class-weight manual --manual-class-weights 0.95,0.95,1.6 \
  --label-smoothing 0.0 --val-metric tie_f1 --tie-margin 0.15
```

---

#### 方案3：历史探索方案（存放于 `mlp_ranker/explore/`）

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
- ✅ 作为级联方案的第二步使用

---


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

3. **级联推理 vs 联合训练**
   - **级联推理**：完全解耦，各模型专注单一任务 → ✅ 性能最优
   - **联合训练**：共享部分特征，存在梯度权衡 → ⚠️ 需要精细调参

4. **稀疏特征 vs 密集特征**
   - **平局判别**：需要少量关键特征组合（相似度、一致性指标）→ SAE稀疏编码
   - **胜负判别**：需要全局差分信息（方向性、幅度）→ 密集差分特征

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

### 第三步：训练级联推理方案（推荐）

#### 步骤1：训练 SAE 自编码器

```bash
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input dataset/train_embeddings.csv \
  --hidden-dim 512 --topk 16 \
  --epochs 20 --batch-size 512 \
  --output mlp_ranker/artifacts/sae_tie_split.pt
```

#### 步骤2：训练 SAE 线性分类器

```bash
python mlp_ranker/sae_classify/sae_linear_classifier.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --selection effect --topk 16 \
  --linear-output mlp_ranker/artifacts/sae_linear_classifier_latest.npz
```

#### 步骤3：训练无平局二分类模型

```bash
python mlp_ranker/explore/train_binary_no_tie.py \
  --input dataset/train_embeddings.csv \
  --epochs 20 --batch-size 256
```

#### 步骤4：级联推理评估与实验分析

```bash
# 基础评估
python mlp_ranker/eval_three_class_cascade.py \
  --input dataset/train_embeddings.csv \
  --sae-checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --tie-linear mlp_ranker/artifacts/sae_linear_classifier_latest.npz \
  --winner-model mlp_ranker/artifacts/binary_no_tie_model.pt

# 全面实验分析（推荐：生成7张诊断图表）
python mlp_ranker/eval_three_class_cascade.py \
  --input dataset/train_embeddings.csv \
  --sae-checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --tie-linear mlp_ranker/artifacts/sae_linear_classifier_latest.npz \
  --winner-model mlp_ranker/artifacts/binary_no_tie_model.pt \
  --run-experiments
```

**实验分析输出**：运行 `--run-experiments` 后会在 `mlp_ranker/experiment_results/` 目录生成7张图表，涵盖阈值扫描、ROC曲线、精确率-召回率、级联性能分解、置信度校准、混淆矩阵、错误分析等维度

### 备选方案：联合训练 SAE+BinaryRanker

#### 步骤1：训练SAE自编码器（同上）

#### 步骤2：联合训练三分类模型

```bash
python mlp_ranker/train_three_class_joint.py \
  --input dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --epochs 15 --batch-size 512 \
  --selection effect --topk 16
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
- 级联方案：调整 `--override-tie-threshold`（0.5 → 0.4）
- 联合训练方案：降低 `--tie-threshold`（默认0.5 → 0.4）
- 检查训练日志中的平局样本统计

### Q3: 如何选择SAE隐层特征数？
**A**:
- 默认 `--topk 16` 适用于大多数场景
- 数据量大（>10k）：可增至 32
- 平局样本稀疏：减至 8-12

### Q4: 级联方案 vs 联合训练，如何选择？
**A**:
- **级联方案**（推荐）：性能最优，各模型专注单一任务，调优简单
- **联合训练**：训练更快（只需2步），但需要精细调整损失权重和logit缩放

### Q5: 如何导出预测结果用于提交？
**A**: `eval_three_class_cascade.py` 目前仅做评估。需要修改代码保存预测概率：
```python
# 在 main() 函数中添加
import pandas as pd
probs = np.column_stack([
    (1-tie_prob)*win_pred_probs[:, 0],  # P(A wins)
    (1-tie_prob)*win_pred_probs[:, 1],  # P(B wins)
    tie_prob                             # P(tie)
])
df = pd.DataFrame(probs, columns=['winner_model_a', 'winner_model_b', 'winner_tie'])
df.to_csv('submission.csv', index=False)
```

### Q6: 实验套件生成的图表如何解读？
**A**:
- **threshold_sweep_metrics.png**：找到最优平局阈值（准确率峰值对应的阈值）
- **roc_curves.png**：AUC越接近1.0，该类判别能力越强
- **cascade_stage_performance.png**：识别性能瓶颈（平局判定 vs 胜负判定哪个阶段错误率更高）
- **confidence_calibration.png**：理想情况下点应落在对角线上（预测概率 = 实际概率）
- **confusion_matrix_heatmap.png**：识别最容易混淆的类别对
- **error_analysis_by_confidence.png**：高置信度区间错误率应显著低于低置信度区间

### Q7: 如何使用实验结果指导调优？
**A**:
1. **阈值扫描图显示最优阈值与当前阈值差异大** → 使用 `--override-tie-threshold` 调整
2. **级联性能图显示平局判定阶段错误率高** → 重新训练SAE，增加 `--hidden-dim` 或 `--topk`
3. **级联性能图显示胜负判定阶段错误率高** → 重新训练二分类模型，增加 `--epochs` 或降低 `--lr`
4. **置信度校准图偏离对角线严重** → 添加温度缩放（需修改代码实现）
5. **混淆矩阵显示特定类别对混淆严重** → 考虑类别加权或数据增强

---

## 相关链接

- [竞赛主页](https://kaggle.com/competitions/llm-classification-finetuning)
- [Qwen3-Embedding 模型](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [稀疏自编码器（SAE）原理](https://transformer-circuits.pub/2023/monosemantic-features)
