# MLP Ranker：多方案排序器架构库

轻量级LLM响应排序器，提供**三种渐进式架构方案**，从经典三分类演进到现代两阶段判别。

---

## 架构方案总览

本项目实现了三种排序器架构，记录了从问题发现到解决的完整探索过程：

### 方案对比表

| 方案 | 文件 | 核心思想 | 稳定性 | 平局召回 | 推荐场景 |
|------|------|---------|--------|---------|---------|
| 双头输出 | `train_mlp_ranker.py` | Tie头+Winner头解耦 | ⭐⭐⭐⭐ | ⭐⭐⭐ | **默认推荐** |
| 两阶段 | `train_two_stage_ranker.py` | TieNet+WinnerNet分离训练 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | 追求极致性能 |
| 二分类+不确定性 | `train_binary_with_uncertainty.py` | 利用模型不确定性 | ⭐⭐⭐ | ⭐⭐ | 快速实验 |

---

## 方案1：双头输出排序器（默认推荐）

**文件**：`train_mlp_ranker.py`

### 核心思想

将三分类问题解耦为两个独立的二分类任务：
- **Tie头**：判定是否为平局（tie vs non-tie）
- **Winner头**：判定A/B谁赢（A wins vs B wins）

**推理逻辑**：
```python
tie_prob = sigmoid(tie_logit)
if tie_prob >= threshold:
    预测 = 平局
else:
    预测 = argmax(winner_logits)  # 0=A赢, 1=B赢
```

### 优势
- ✅ 任务解耦清晰，训练稳定
- ✅ 平局特征与胜负特征可分别优化
- ✅ 支持Top-K特征选择和方向先验
- ✅ 阈值可调优，支持温度校准

### 架构详解

#### Tie头特征（相似度+统计）
```
输入: [cos, L2, L2², L1, L∞, 范数比率, 偏度, 峰度, 稀疏度, ...]
输出: tie_logit ∈ ℝ
```

#### Winner头特征（差分）
```
输入: [v1-v2, |v1-v2|, v1⊙v2]
输出: winner_logits ∈ ℝ²
```

### 训练命令

```bash
# 快速测试
python mlp_ranker/train_mlp_ranker.py --toy-samples 512 --epochs 5 --normalize

# 完整训练
python mlp_ranker/train_mlp_ranker.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --lr 5e-4 --normalize \
  --use-topk-features --top-k 512 \
  --tie-threshold 0.6
```

---

## 方案2：两阶段排序器（高级优化）

**文件**：`train_two_stage_ranker.py`

### 核心思想

**独立训练**两个专用网络，联合推理：
- **TieNet**：专注平局判定，仅使用相似度特征
- **WinnerNet**：专注胜负判定，使用完整差分特征
- **训练策略**：先预热TieNet，再训练WinnerNet

### 增强特性

1. **PCGrad梯度冲突抑制**：处理多损失项梯度冲突
2. **Focal Loss**：自动关注困难样本
3. **近边界优先采样**：重点训练判别困难的样本
4. **温度校准**：后验概率校准，提升可靠性
5. **占比对齐阈值**：自动调优平局判定阈值

### TieNet特征（极简相似度）

```python
features = [
    cos_sim,           # 余弦相似度
    l2_norm,           # L2距离
    l2_squared,        # L2²
    # 白化差分增强特征
    whitened_l2,       # 白化后L2
    whitened_l1,       # 白化后L1
    whitened_linf,     # 白化后L∞
    frac_small,        # 小差分比例
]
```

### WinnerNet特征（标准差分）

```python
features = [v1-v2, |v1-v2|, v1⊙v2]  # 3d维度
```

### 训练命令

```bash
# 完整训练（推荐配置）
python mlp_ranker/train_two_stage_ranker.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --lr 5e-4 --normalize \
  --use-pcgrad \
  --calibrate-tie \
  --auto-tie-threshold acc \
  --near-boundary-sampling

# 激进优化（需更强GPU）
python mlp_ranker/train_two_stage_ranker.py \
  --epochs 20 --mlp-hidden 512 \
  --tie-focal-gamma 2.0 \
  --lambda-auc 1.0 \
  --lambda-consistency 0.8
```

### 关键参数

**损失函数**：
- `--tie-focal-gamma 1.8`：Focal Loss聚焦参数
- `--lambda-auc 0.7`：pairwise AUC损失权重
- `--lambda-consistency 0.5`：margin一致性正则权重
- `--use-pcgrad`：启用PCGrad（默认开启）

**采样策略**：
- `--near-boundary-sampling`：近边界优先采样（默认开启）
- `--near-frac 0.3`：近边界样本比例
- `--near-ratio 2.0`：近边界过采样倍数

**阈值调优**：
- `--auto-tie-threshold acc`：自动采用验证集最佳阈值
- `--calibrate-tie`：温度校准（默认开启）
- `--tie-rate-tolerance 0.08`：占比偏差容忍度

---

## 方案3：二分类+不确定性建模（实验性）

**文件**：`train_binary_with_uncertainty.py`

### 核心思想

**只训练二分类器** P(A wins)，利用模型的自然不确定性推断平局：
- 训练：仅在非平局样本上训练BCE
- 推理：若 P ∈ (threshold_low, threshold_high) 则判定为平局

**推理逻辑**：
```python
prob_a_wins = sigmoid(logit)
if threshold_low < prob_a_wins < threshold_high:
    预测 = 平局  # 不确定区间
elif prob_a_wins >= threshold_high:
    预测 = A赢
else:
    预测 = B赢
```

### 优势与局限

**优势**：
- ✅ 不强制学习平局特征，避免过拟合
- ✅ 训练简单，收敛快
- ✅ 适合平局样本稀疏的场景

**局限**：
- ❌ 平局召回率依赖模型校准质量
- ❌ 阈值敏感度高，需要仔细调优
- ❌ 无法显式建模平局的判别特征

### 训练命令

```bash
# 玩具测试
python mlp_ranker/train_binary_with_uncertainty.py \
  --toy-samples 512 --epochs 5

# 完整训练
python mlp_ranker/train_binary_with_uncertainty.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --lr 1e-4 \
  --tie-threshold-low 0.45 \
  --tie-threshold-high 0.55 \
  --calibrate-temp
```

### 关键参数

- `--tie-threshold-low 0.45`：平局下界（P < low → B赢）
- `--tie-threshold-high 0.55`：平局上界（P > high → A赢）
- `--label-smoothing 0.2`：标签平滑，防止过拟合
- `--tie-loss-weight 0.1`：平局样本MSE损失权重
- `--calibrate-temp`：温度校准（默认开启）

---

---

## 通用组件说明

以下组件在所有三个方案中复用：

### 数据处理（`train_*.py`）

**CSV格式要求**：
```csv
id,embedding_a,embedding_b,winner_model_a,winner_model_b,winner_tie
1,"0.1 0.2 ...","0.3 0.4 ...",1,0,0
```

**特征增强**：
- L2归一化（`--normalize`，强烈推荐）
- Top-K特征选择（`--use-topk-features --top-k 512`）
- 方向先验（`--use-direction-prior`）

### 共享超参数

**训练**：
- `--epochs 15`：训练轮数
- `--batch-size 256`：批次大小
- `--lr 5e-4`：学习率
- `--weight-decay 1e-3`：权重衰减
- `--grad-clip 0.5`：梯度裁剪
- `--random-swap-p 0.5`：A/B随机对调概率

**模型**：
- `--mlp-hidden 256`：MLP隐层宽度
- `--dropout 0.2`：Dropout比例
- `--normalize`：L2归一化（必须开启）

**评估**：
- `--test-ratio 0.2`：验证集占比（80/20分割）
- `--symmetrize-eval`：验证时A/B对调集成

---

## 快速开始指南

### 1. 选择方案

**首次使用**：推荐方案1（双头输出）
```bash
python mlp_ranker/train_mlp_ranker.py --toy-samples 512 --epochs 5 --normalize
```

**追求性能**：尝试方案2（两阶段）
```bash
python mlp_ranker/train_two_stage_ranker.py --toy-samples 512 --epochs 5
```

**快速实验**：方案3（二分类+不确定性）
```bash
python mlp_ranker/train_binary_with_uncertainty.py --toy-samples 512 --epochs 5
```

### 2. 完整训练

确认Toy测试通过后，使用完整数据：
```bash
# 方案1
python mlp_ranker/train_mlp_ranker.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 --normalize

# 方案2
python mlp_ranker/train_two_stage_ranker.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 --normalize

# 方案3
python mlp_ranker/train_binary_with_uncertainty.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256
```

### 3. 性能对比

训练完所有方案后，比较验证集指标：
- **三分类准确率**
- **平局召回率**
- **训练稳定性**（loss曲线）

---

## 故障排查（通用）

### 问题1：训练loss暴涨

**症状**：loss从0.x突然跳到10+或NaN

**原因**：梯度爆炸

**解决方案**：
```bash
--lr 1e-4          # 降低学习率
--grad-clip 0.3    # 加强梯度裁剪
--normalize        # 强制输入归一化
```

### 问题2：平局召回率为0

**症状**：混淆矩阵第3行全是0

**原因**：
1. 阈值过高（方案1/2）
2. 阈值区间过窄（方案3）
3. 模型未学到平局特征

**解决方案**：
- 方案1/2：降低`--tie-threshold`（0.6 → 0.5）
- 方案3：扩大阈值区间（0.45-0.55 → 0.40-0.60）
- 检查训练日志中的平局样本统计

### 问题3：精度 < 40%

**症状**：三个方案精度都很低

**原因**：嵌入质量不足

**诊断**：
```python
# 计算余弦相似度baseline
import torch.nn.functional as F
cos_sim = F.cosine_similarity(emb_a, emb_b, dim=1)
# 如果cos_sim无法区分A/B赢，说明嵌入问题
```

**解决方案**：
1. 换更强的Embedding模型（BGE-M3、GTE-Large）
2. Fine-tune Qwen3-Embedding
3. 尝试不同的prompt拼接方式

---

## 理论基础与设计哲学

### 为什么解耦平局判定？

**三分类的问题**：
```
P(A赢), P(B赢), P(平局) 相互独立
```
这个假设**不成立**！因为：
```
平局 ⟺ 难以区分A和B
     ⟺ P(A赢) ≈ P(B赢)
     ⟺ 不确定性高
```

**正确的建模**：
```
步骤1：判定是否为平局（不确定性高？）
步骤2（如果非平局）：判定A还是B赢
```

### 三种方案的演进逻辑

1. **方案1（双头输出）**：最小改动，单模型双任务
2. **方案2（两阶段）**：完全解耦，独立训练优化
3. **方案3（不确定性）**：极简方案，隐式平局建模

---

## 参考文献

1. Lin et al. (2017) - Focal Loss for Dense Object Detection
2. Burges et al. (2005) - Learning to Rank using Gradient Descent
3. Yu et al. (2020) - Gradient Surgery for Multi-Task Learning (PCGrad)
4. Guo et al. (2017) - On Calibration of Modern Neural Networks

---

## 项目文件结构

```
mlp_ranker/
├── models.py                          # 模型定义（所有方案）
├── losses.py                          # 损失函数（所有方案）
├── train_mlp_ranker.py               # 方案1：双头输出
├── train_two_stage_ranker.py         # 方案2：两阶段
├── train_binary_with_uncertainty.py   # 方案3：二分类+不确定性
├── diagnose_embeddings.py            # 嵌入质量诊断工具
├── README.md                         # 本文档
└── binary_ranker.pt                  # 训练好的模型（示例）
```
