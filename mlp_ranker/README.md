# MLP Ranker：LLM响应排序器技术文档

轻量级LLM响应排序器，记录了从经典三分类到级联推理的**完整探索过程**。

---

## 📋 目录

1. [当前最佳方案：级联三分类推理](#当前最佳方案级联三分类推理)
2. [其他训练方案](#其他训练方案)
3. [历史探索方案（explore/）](#历史探索方案)
4. [SAE稀疏自编码器方案（sae_classify/）](#sae稀疏自编码器方案)
5. [通用组件说明](#通用组件说明)
6. [故障排查](#故障排查)
7. [理论基础与设计哲学](#理论基础与设计哲学)

---

## 🏆 当前最佳方案：级联三分类推理

**文件**：`eval_three_class_cascade.py`

### 核心架构

```
第一步：平局判定（二分类）
  输入 embedding_a, embedding_b
    ↓
  构造综合特征向量: [v1-v2, |v1-v2|, v1⊙v2, cos_sim]
    ↓
  SAE 编码器（冻结）→ 稀疏激活 [512维]
    ↓
  特征选择 → Top-K 特征 [16维]
    ↓
  线性分类器 → P(tie)
    ↓
  if P(tie) >= threshold: 预测 = 平局，结束

第二步：胜负判定（二分类，仅对非平局样本）
  输入 embedding_a, embedding_b（已L2归一化）
    ↓
  BinaryRanker（无平局二分类模型）
    ├─ Bilinear 低秩交互: v1^T (U @ V^T) v2
    ├─ 差分特征: [v1-v2, |v1-v2|, v1⊙v2]
    └─ MLP → sigmoid → P(B wins)
    ↓
  if P(B wins) >= 0.5: 预测 = B赢
  else: 预测 = A赢

最终输出：三分类标签（0=A赢，1=B赢，2=平局）
```

### 设计理念

#### 为什么采用级联推理？

1. **完全解耦平局与胜负判定**
   - 平局判定与胜负判定在推理时完全独立，无梯度冲突
   - 各模型专注单一二分类任务，训练稳定
   - 避免多任务学习的权衡问题

2. **分治策略的优势**
   - **第一步**：将三分类问题分解为"平局 vs 非平局"二分类
   - **第二步**：将非平局样本进一步分解为"A赢 vs B赢"二分类
   - 每个二分类任务都简单明确，模型容易学习

3. **性能最优**
   - SAE 线性分类器专注平局判别，达到最优平局召回率
   - 无平局二分类模型专注胜负判别，不受平局样本干扰
   - 实验证明：级联推理的整体准确率和平局召回率均优于联合训练方案

#### 为什么使用 SAE 进行平局判别？

1. **平局特征的稀疏性**
   - 平局判定依赖少量关键特征组合（余弦相似度、L2距离、一致性指标）
   - SAE 的 Top-K 稀疏门控能自动发现这些关键特征
   - 实验发现：仅 16 个稀疏特征就能达到 52% 的平局召回率

2. **可解释性**
   - SAE 隐层特征对应人类可理解的判别模式
   - 可通过特征选择（effect size / L1 logistic）分析关键特征

#### 为什么使用 BinaryRanker 进行胜负判别？

1. **密集差分特征**
   - 胜负判定需要全局差分信息：[v1-v2, |v1-v2|, v1⊙v2]
   - MLP 能学习复杂非线性组合
   - 双线性相似度增强判别能力

2. **二分类建模清晰**
   - 仅输出 P(A wins) vs P(B wins)
   - 不受平局样本干扰，专注胜负判别
   - 训练时仅使用非平局样本，避免类别不平衡

---

### 完整训练流程

#### 步骤1：训练 SAE 稀疏自编码器

```bash
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input ../dataset/train_embeddings.csv \
  --hidden-dim 512 \
  --topk 16 \
  --epochs 20 \
  --batch-size 512 \
  --normalize \
  --output mlp_ranker/artifacts/sae_tie_split.pt
```

**关键参数**：
- `--hidden-dim 512`：SAE 隐层维度（建议 4-8 倍输入维度）
- `--topk 16`：Top-K 稀疏门控阈值（每个样本仅保留最强的 K 个激活）
- `--sparsity-loss-weight 0.1`：稀疏正则化权重
- `--output mlp_ranker/artifacts/sae_tie_split.pt`：保存检查点路径

**输出文件**：
- `mlp_ranker/artifacts/sae_tie_split.pt`：SAE 检查点
- 训练日志包含：重构损失、稀疏度统计、平局/非平局特征分析

**训练时长**：约 5-10 分钟（取决于数据量和设备）

---

#### 步骤2：训练 SAE 线性分类器（平局判定）

```bash
python mlp_ranker/sae_classify/sae_linear_classifier.py \
  --input ../dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --selection effect \
  --topk 16 \
  --epochs 10 \
  --batch-size 512 \
  --linear-output mlp_ranker/artifacts/sae_linear_classifier_latest.npz
```

**关键参数**：
- `--checkpoint`：预训练 SAE 检查点路径（必需）
- `--selection`：SAE 特征选择策略（详见下文）
  - `effect`：按效应量（Cohen's d）选择 Top-K 特征
  - `l1`：按 L1 逻辑回归系数选择 Top-K 特征
  - `manual`：手动指定特征索引（逗号分隔）
  - `all`：使用所有 SAE 隐层特征
- `--topk 16`：保留的 Top-K 特征数（仅 effect/l1 模式）
- `--linear-output`：导出线性分类器参数的 .npz 路径（必需）

**输出文件**：
- `mlp_ranker/artifacts/sae_linear_classifier_latest.npz`：线性分类器参数
  - 包含：权重、偏置、特征索引、阈值、标准化统计量

**性能指标**：
- 平局二分类准确率：~70%（仅判别 tie vs non-tie）
- 平局召回率：~52%
- 平局精确率：~48%

**训练时长**：约 2-5 分钟

---

#### 步骤3：训练无平局二分类模型（胜负判定）

```bash
python mlp_ranker/explore/train_binary_no_tie.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 20 \
  --batch-size 256 \
  --lr 5e-4 \
  --weight-decay 1e-3 \
  --grad-clip 1.0 \
  --artifacts-dir mlp_ranker/artifacts
```

**关键参数**：
- `--epochs 20`：训练轮次
- `--batch-size 256`：批次大小
- `--lr 5e-4`：学习率
- `--weight-decay 1e-3`：AdamW 权重衰减
- `--grad-clip 1.0`：梯度裁剪阈值
- `--artifacts-dir`：模型保存目录

**输出文件**：
- `mlp_ranker/artifacts/binary_no_tie_model.pt`：无平局二分类模型权重

**性能指标**（仅在非平局样本上）：
- 二分类准确率：~75%（判别 A 赢 vs B 赢）
- AUC：~0.82

**训练时长**：约 5-10 分钟

**模型架构**：
```python
class BinaryRanker(nn.Module):
    - Bilinear 低秩交互 (rank=64)
    - 差分特征 MLP (hidden_dim=256, dropout=0.3)
    - 输出: sigmoid(logit) → P(B wins)
```

---

#### 推理阶段：级联三分类评估

```bash
python mlp_ranker/eval_three_class_cascade.py \
  --input ../dataset/train_embeddings.csv \
  --sae-checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --tie-linear mlp_ranker/artifacts/sae_linear_classifier_latest.npz \
  --winner-model mlp_ranker/artifacts/binary_no_tie_model.pt \
  --device auto
```

**关键参数**：
- `--sae-checkpoint`：SAE 检查点路径
- `--tie-linear`：SAE 线性分类器 .npz 路径
- `--winner-model`：无平局二分类模型 .pt 路径
- `--override-tie-threshold 0.5`：可选，覆盖线性分类器的默认阈值
- `--device`：计算设备（auto/cpu/cuda/mps）

**输出**：
- 三分类准确率
- 混淆矩阵（行=真实，列=预测）
- 平局统计：precision、recall、F1、AUC

**推理时长**：约 1-2 分钟

---

### 特征选择策略详解

#### 策略1：effect（推荐）

**原理**：计算平局/非平局样本在每个 SAE 隐层特征上的效应量（Cohen's d）

```python
effect_size = (mean_tie - mean_non_tie) / pooled_std
```

**优势**：
- ✅ 考虑均值差异和方差，更稳健
- ✅ 标准化指标，跨特征可比
- ✅ 适合特征分布差异显著的场景

**使用场景**：默认推荐，适用于大多数情况

#### 策略2：l1

**原理**：在 SAE 隐层激活上训练 L1 正则化逻辑回归，按系数绝对值选择 Top-K

```python
LogisticRegression(penalty='l1', C=0.1).fit(sae_codes, binary_labels)
```

**优势**：
- ✅ 考虑特征间相关性（联合选择）
- ✅ L1 自动做特征选择
- ✅ 适合高维稀疏场景

**使用场景**：SAE 隐层维度很高（>512）且特征冗余时

#### 策略3：manual

**原理**：手动指定 SAE 隐层特征索引

```bash
--selection manual --feature-indices "0,5,12,23,45,67"
```

**使用场景**：
- 已知关键特征索引（通过 sae_tie_split.py 分析）
- 需要精确控制特征组合

#### 策略4：all

**原理**：使用所有 SAE 隐层特征（无筛选）

**使用场景**：
- SAE 隐层维度较小（<256）
- 探索阶段，评估完整特征的性能上界

---

### 性能评估与调优

#### 关键指标

1. **三分类准确率**：整体分类正确率
2. **平局召回率**：正确识别平局的比例（最重要）
3. **平局精确率**：预测为平局中的正确比例
4. **混淆矩阵**：详细的类别混淆情况
5. **Log Loss**：Kaggle 竞赛评估指标

#### 调优流程

**问题1：平局召回率过低（<30%）**

解决方案：
```bash
# 方法1：降低平局判定阈值
--override-tie-threshold 0.4  # 默认 0.5

# 方法2：增加 SAE 特征数
--topk 32  # 默认 16

# 方法3：换用 l1 特征选择策略
--selection l1
```

**问题2：平局精确率过低（<40%）**

解决方案：
```bash
# 方法1：提高平局判定阈值
--override-tie-threshold 0.6  # 默认 0.5

# 方法2：减少 SAE 特征数
--topk 8  # 默认 16

# 方法3：使用 effect 特征选择（更稳健）
--selection effect
```

**问题3：非平局样本的胜负判别准确率低（<70%）**

解决方案：
- 重新训练无平局二分类模型，增加训练轮次
- 调整学习率和权重衰减
- 检查 embedding 质量（使用 `diagnose_embeddings.py`）

---

### 优势总结

| 维度 | 级联推理 | 联合训练 |
|------|---------|---------|
| **平局召回率** | ⭐⭐⭐⭐⭐（~52%） | ⭐⭐⭐⭐（~45%） |
| **胜负准确率** | ⭐⭐⭐⭐⭐（~75%） | ⭐⭐⭐⭐（~70%） |
| **训练稳定性** | ⭐⭐⭐⭐⭐（无梯度冲突） | ⭐⭐⭐⭐（需调参） |
| **调优难度** | ⭐⭐⭐（简单） | ⭐⭐⭐⭐（复杂） |
| **训练时间** | ⭐⭐⭐（3步，15-25分钟） | ⭐⭐⭐⭐（2步，10-15分钟） |
| **推理速度** | ⭐⭐⭐⭐（快） | ⭐⭐⭐⭐（快） |

**推荐场景**：
- ✅ 追求最优性能 → **级联推理**
- ⚠️ 快速实验验证 → 联合训练

---

## 其他训练方案

### 方案1：联合训练 SAE+BinaryRanker

**文件**：`train_three_class_joint.py`

**核心架构**：
```
输入特征 [v1-v2, |v1-v2|, v1⊙v2, cos_sim]
    │
    ├─→ SAE编码器（冻结）→ Top-K稀疏激活 → 线性分类器 → tie_logit
    │
    └─→ BinaryRanker MLP → winner_logits [2]

推理逻辑：
  tie_prob = sigmoid(tie_logit * tie_scale)
  winner_probs = softmax(winner_logits * winner_scale)

  if tie_prob >= threshold:
      final = [0, 0, 1]  # 平局
  else:
      final = [winner_probs[0]*(1-tie_prob), winner_probs[1]*(1-tie_prob), 0]
```

**训练流程**：

#### 步骤1：训练 SAE 自编码器（同级联方案）

#### 步骤2：联合训练三分类模型

```bash
python mlp_ranker/train_three_class_joint.py \
  --input ../dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --epochs 15 \
  --batch-size 512 \
  --lr 1e-4 \
  --normalize \
  --selection effect \
  --topk 16
```

**关键参数**：
- `--checkpoint`：预训练 SAE 检查点路径（必需）
- `--selection`：SAE 特征选择策略（effect/l1/manual/all）
- `--topk 16`：保留的 Top-K 特征数（仅 effect/l1 模式）
- `--tie-loss-weight 1.0`：平局损失权重
- `--winner-loss-weight 1.0`：胜负损失权重
- `--tie-logit-scale 1.0`：平局 logit 缩放因子（调整平局预测灵敏度）
- `--winner-logit-scale 1.0`：胜负 logit 缩放因子

**损失权重调优建议**：
- 默认 `1.0:1.0` 平衡训练
- 平局召回率低 → 增大 `--tie-loss-weight`（1.0 → 1.5）
- 胜负准确率低 → 增大 `--winner-loss-weight`（1.0 → 1.5）

**Logit 缩放调优建议**：
- SAE 线性头输出 logit 过小（tie_prob 总是 <0.3）→ 增大 `--tie-logit-scale`（1.0 → 1.5）
- SAE 线性头输出 logit 过大（tie_prob 总是 >0.7）→ 减小 `--tie-logit-scale`（1.0 → 0.7）
- 观察验证集混淆矩阵动态调整

**优势**：
- ✅ SAE 稀疏特征负责平局判别
- ✅ BinaryRanker 密集差分特征负责胜负判别
- ✅ 训练更快（只需 2 步）

**劣势**：
- ⚠️ 存在多任务学习的梯度权衡问题
- ⚠️ 需要精细调整损失权重和 logit 缩放
- ⚠️ 性能略低于级联推理

---

### 方案2：Transformer 联合训练（实验）

**文件**：`train_three_class_transformer.py`

**核心架构**：
```
输入特征 [v1-v2, |v1-v2|, v1⊙v2, s_bilin]
    │
    ├─→ SAE编码器（冻结）→ 线性平局头 → tie_logit
    │
    └─→ Transformer Encoder → 输出头 → binary_logit
         │
         ├─ 特征投影到 Transformer 维度
         ├─ Transformer Layer × N
         └─ 输出: P(A wins) vs P(B wins)

最终输出：[A_logit, B_logit, Tie_logit] → softmax → 三分类概率
```

**默认超参（已内置，直接运行即可）**：
- `--epochs 12`，`--lr 3e-4`，`--weight-decay 1e-2`
- `--label-smoothing 0.05`，`--val-metric macro_f1`
- `--transformer-layers 1`，`--transformer-dim 128`，`--transformer-ffn-dim 256`，`--transformer-dropout 0.3`
- 学习率调度：Warmup(2 epoch) + Cosine

**运行**：
```bash
python mlp_ranker/train_three_class_transformer.py \
  --input ../dataset/train_embeddings.csv \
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
  --input ../dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --class-weight manual --manual-class-weights 0.95,0.95,1.6 \
  --label-smoothing 0.0 --val-metric tie_f1 --tie-margin 0.15
```

**优势**：
- ✅ Transformer 能更好地建模特征间的交互关系
- ✅ Pre-LN 架构训练稳定

**劣势**：
- ⚠️ 容易过拟合（需要强正则化）
- ⚠️ 训练时间较长
- ⚠️ 性能不如级联推理和联合训练 MLP 方案

---

## 历史探索方案

以下方案存放于 `explore/` 目录，记录了项目的完整探索过程。

### 方案A：经典三分类（已废弃）

**文件**：`explore/train_three_class_classify.py`

**核心思想**：
- 直接输出 3-way softmax：P(A wins), P(B wins), P(tie)
- 使用标准交叉熵损失

**问题**：
- ❌ 平局与胜负特征混淆
- ❌ 梯度冲突严重（平局样本既拉低 P(A wins) 又拉低 P(B wins)）
- ❌ 平局召回率不稳定（~15%）

**历史意义**：证明了三分类的根本缺陷，促使架构重构

---

### 方案B：双头输出排序器

**文件**：`explore/train_two_header_classify.py`

**核心思想**：
将三分类问题解耦为两个独立的二分类任务：
- **Tie 头**：判定是否为平局（tie vs non-tie）
- **Winner 头**：判定 A/B 谁赢（A wins vs B wins）

**推理逻辑**：
```python
tie_prob = sigmoid(tie_logit)
if tie_prob >= threshold:
    预测 = 平局
else:
    预测 = argmax(winner_logits)  # 0=A赢, 1=B赢
```

**优势**：
- ✅ 任务解耦清晰，训练稳定
- ✅ 平局特征与胜负特征可分别优化
- ✅ 支持 Top-K 特征选择和方向先验
- ✅ 阈值可调优，支持温度校准

**架构特点**：
- Tie 头特征：相似度+统计特征（cos, L2, L2², L1, L∞, 范数比率等）
- Winner 头特征：差分特征（v1-v2, |v1-v2|, v1⊙v2）

**性能**：
- 验证集准确率：~52%
- 平局召回率：~38%

**训练命令**：
```bash
python mlp_ranker/explore/train_two_header_classify.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --lr 5e-4 --normalize \
  --use-topk-features --top-k 512
```

---

### 方案C：两阶段排序器（高级优化）

**文件**：`explore/train_two_stage_ranker.py`

**核心思想**：
- **独立训练**两个专用网络：TieNet（平局判定）+ WinnerNet（胜负判定）
- TieNet 仅使用相似度特征（cos, L2, 白化差分等）
- WinnerNet 使用完整差分特征（v1-v2, |v1-v2|, v1⊙v2）

**增强特性**：
- ✅ PCGrad 梯度冲突抑制
- ✅ Focal Loss 处理困难样本
- ✅ 近边界优先采样
- ✅ 温度校准 + 占比对齐阈值自动调优

**性能**：
- 验证集准确率：~55%
- 平局召回率：~45%

**训练命令**：
```bash
python mlp_ranker/explore/train_two_stage_ranker.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --lr 5e-4 --normalize \
  --use-pcgrad --calibrate-tie \
  --auto-tie-threshold acc
```

**关键参数**：
- `--use-pcgrad`：启用 PCGrad 梯度冲突抑制
- `--tie-focal-gamma 1.8`：Focal Loss 聚焦参数
- `--near-boundary-sampling`：近边界优先采样
- `--calibrate-tie`：温度校准

---

### 方案D：二分类+不确定性建模

**文件**：`explore/train_binary_with_uncertainty.py`

**核心思想**：
- **只训练二分类器** P(A wins)，利用模型的自然不确定性推断平局
- 训练：仅在非平局样本上训练 BCE
- 推理：若 P ∈ (threshold_low, threshold_high) 则判定为平局（不确定区间）

**优势**：
- ✅ 训练简单，收敛快
- ✅ 不强制学习平局特征

**局限**：
- ❌ 平局召回率依赖模型校准质量
- ❌ 阈值敏感度高，需要仔细调优
- ❌ 无法显式建模平局的判别特征

**性能**：
- 验证集准确率：~48%
- 平局召回率：~25%（依赖阈值选择）

**训练命令**：
```bash
python mlp_ranker/explore/train_binary_with_uncertainty.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 15 --batch-size 256 \
  --tie-threshold-low 0.45 \
  --tie-threshold-high 0.55
```

---

### 方案E：纯二分类（无平局）

**文件**：`explore/train_binary_no_tie.py`

**核心思想**：
- 完全忽略平局，仅训练 P(A wins) 二分类器
- 仅在非平局样本上训练

**结论**：
- ✅ 作为级联方案的第二步使用（胜负判定）
- ❌ 单独使用不适用于本竞赛（需要预测平局）
- 仅作为胜负判别的上界参考

**训练命令**：
```bash
python mlp_ranker/explore/train_binary_no_tie.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 20 --batch-size 256
```

---

## SAE稀疏自编码器方案

存放于 `sae_classify/` 目录，是级联推理和联合训练方案的基础。

### SAE-1：平局/非平局特征分离

**文件**：`sae_classify/sae_tie_split.py`

**核心原理**：
- 训练 Batch Top-K 稀疏自编码器（SAE）
- 每个样本仅激活 Top-K 个隐层单元（K=16），其余置零
- 无监督重构学习：最小化 ||x - decoder(encoder(x))||² + λ·稀疏度正则

**架构**：
```
输入: [v1-v2, |v1-v2|, v1⊙v2, cos_sim]  # 3D+1维
  ↓
编码器: Linear(3D+1 → hidden_dim=512)
  ↓
Top-K稀疏门控: 保留最强的K=16个激活，其余置零
  ↓
解码器: Linear(512 → 3D+1)
  ↓
重构: ||原始输入 - 重构输出||²
```

**训练目标**：
```python
loss = reconstruction_loss + λ·sparsity_loss
     = MSE(x, x_recon) + λ·L1(z)  # z为稀疏激活
```

**特征分析**：
- 收集平局/非平局样本的 SAE 隐层激活
- 计算每个隐层单元在两类样本上的均值差异（效应量）
- 输出 Top-K 判别特征索引

**训练命令**：
```bash
# 完整训练
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input ../dataset/train_embeddings.csv \
  --hidden-dim 512 --topk 16 \
  --epochs 20 --batch-size 512 \
  --sparsity-loss-weight 0.1 \
  --output mlp_ranker/artifacts/sae_tie_split.pt

# 快速测试
python mlp_ranker/sae_classify/sae_tie_split.py \
  --test --test-rows 512
```

**关键参数**：
- `--hidden-dim 512`：SAE 隐层维度（建议输入维度的 4-8 倍）
- `--topk 16`：Top-K 稀疏阈值
- `--sparsity-loss-weight 0.1`：稀疏正则化权重
- `--lr 1e-3`：学习率
- `--normalize`：输入 L2 归一化（必须开启）

**输出**：
- 检查点文件：包含 SAE 编码器/解码器权重
- 训练日志：重构损失、稀疏度统计
- 特征分析：平局判别的 Top-16 关键特征索引

---

### SAE-2：SAE 线性分类器

**文件**：`sae_classify/sae_linear_classifier.py`

**核心原理**：
- 加载预训练 SAE，冻结编码器权重
- 在 SAE 隐层激活上训练线性分类器（平局 vs 非平局）
- 支持特征选择：仅使用 Top-K 判别特征

**架构**：
```
输入: [v1-v2, |v1-v2|, v1⊙v2, cos_sim]
  ↓
SAE编码器（冻结）→ 稀疏激活 [512维]
  ↓
特征选择: 仅保留Top-K=16特征
  ↓
线性分类器: Linear(16 → 1) → sigmoid
  ↓
输出: P(tie)
```

**训练命令**：
```bash
# 完整训练（effect特征选择）
python mlp_ranker/sae_classify/sae_linear_classifier.py \
  --input ../dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --selection effect --topk 16 \
  --epochs 10 --batch-size 512 \
  --linear-output mlp_ranker/artifacts/sae_linear_classifier_latest.npz

# L1特征选择
python mlp_ranker/sae_classify/sae_linear_classifier.py \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --selection l1 --topk 16
```

**关键参数**：
- `--checkpoint`：预训练 SAE 路径（必需）
- `--selection`：特征选择策略（effect/l1/manual/all）
- `--topk 16`：保留的 Top-K 特征数
- `--feature-indices "0,5,12,23"`：manual 模式下手动指定特征索引
- `--linear-output`：导出 .npz 路径（必需）

**性能**：
- 平局二分类准确率：~70%（仅判别 tie vs non-tie）
- 平局召回率：~52%
- ⚠️ 注意：这是二分类性能，不是三分类

**用途**：
- 作为级联方案的第一步（平局判定）
- 作为联合训练方案的平局头
- 验证 SAE 稀疏特征的判别能力

---

## 通用组件说明

以下组件在所有方案中复用：

### 数据处理（`train_*.py`）

**CSV 格式要求**：
```csv
id,embedding_a,embedding_b,winner_model_a,winner_model_b,winner_tie
1,"0.1 0.2 ...","0.3 0.4 ...",1,0,0
```

**特征增强**：
- L2 归一化（`--normalize`，强烈推荐）
- Top-K 特征选择（`--use-topk-features --top-k 512`）
- 方向先验（`--use-direction-prior`）

### 共享超参数

**训练**：
- `--epochs 15`：训练轮数
- `--batch-size 256`：批次大小
- `--lr 5e-4`：学习率
- `--weight-decay 1e-3`：权重衰减
- `--grad-clip 0.5`：梯度裁剪
- `--random-swap-p 0.5`：A/B 随机对调概率

**模型**：
- `--mlp-hidden 256`：MLP 隐层宽度
- `--dropout 0.2`：Dropout 比例
- `--normalize`：L2 归一化（必须开启）

**评估**：
- `--test-ratio 0.2`：验证集占比（80/20 分割）
- `--symmetrize-eval`：验证时 A/B 对调集成

---

## 故障排查（通用）

### 问题1：训练 loss 暴涨

**症状**：loss 从 0.x 突然跳到 10+ 或 NaN

**原因**：梯度爆炸

**解决方案**：
```bash
--lr 1e-4          # 降低学习率
--grad-clip 0.3    # 加强梯度裁剪
--normalize        # 强制输入归一化
```

### 问题2：平局召回率为 0

**症状**：混淆矩阵第 3 行全是 0

**原因**：
1. 阈值过高（级联方案、联合训练）
2. 模型未学到平局特征

**解决方案**：
- 级联方案：降低 `--override-tie-threshold`（0.5 → 0.4）
- 联合训练：降低平局判定阈值
- 检查训练日志中的平局样本统计
- 增加 SAE 特征数（`--topk 32`）

### 问题3：精度 < 40%

**症状**：所有方案精度都很低

**原因**：嵌入质量不足

**诊断**：
```bash
python mlp_ranker/diagnose_embeddings.py \
  --input ../dataset/train_embeddings.csv
```

**解决方案**：
1. 换更强的 Embedding 模型（BGE-M3、GTE-Large）
2. Fine-tune Qwen3-Embedding
3. 尝试不同的 prompt 拼接方式

### 问题4：SAE 重构损失不下降

**症状**：SAE 训练时重构损失保持在高位

**原因**：
1. `--topk` 设置过小，信息瓶颈太严重
2. 学习率过低
3. `--sparsity-loss-weight` 过大

**解决方案**：
```bash
--topk 32          # 增大 Top-K
--lr 3e-3          # 提高学习率
--sparsity-loss-weight 0.05  # 降低稀疏正则
```

---

## 理论基础与设计哲学

### 为什么解耦平局判定？

**三分类的问题**：
```
传统假设：P(A赢), P(B赢), P(平局) 相互独立
```
这个假设**不成立**！因为：
```
平局 ⟺ 用户认为"两个回答同样好"
     ⟺ embedding 表现为高相似度、低差异
     ⟺ 需要不同的判别特征（相似度 vs 差分）
```

**正确的建模**：
```
步骤1：判定是否为平局（相似度特征）
步骤2（如果非平局）：判定A还是B赢（差分特征）
```

---

### 为什么使用稀疏自编码器（SAE）？

#### 1. 平局特征的稀疏性

**观察**：平局判定只需要少量关键特征组合
- 余弦相似度高（cos > 0.95）
- L2 距离小（||v1-v2|| < 0.1）
- 白化差分范数小
- 方向一致性高

**SAE 的优势**：
- Top-K 稀疏门控自动筛选关键特征
- 仅 16 个稀疏激活就能达到 52% 平局召回率
- 避免冗余特征干扰判别

#### 2. 可解释性

SAE 隐层单元对应人类可理解的特征模式：
```
隐层单元 #5:  激活 ⟺ cos_sim > 0.95
隐层单元 #12: 激活 ⟺ L2距离 < 0.08
隐层单元 #23: 激活 ⟺ 白化差分L∞ < 0.05
```

#### 3. 避免梯度冲突

**预训练阶段**（无监督）：
- SAE 仅做重构学习，不受标签影响
- 发现数据内在的稀疏特征组合

**联合训练阶段**（有监督）：
- 冻结 SAE 编码器，仅训练线性分类头
- BinaryRanker 独立训练，两者梯度互不干扰

**级联推理阶段**（推理）：
- 平局判定与胜负判定完全独立
- 无梯度冲突，性能最优

---

### 级联推理 vs 联合训练 vs 两阶段训练

| 维度 | 级联推理 | 联合训练 | 两阶段训练 |
|------|---------|---------|-----------|
| **训练方式** | 3个独立模型 | 1个联合模型 | 2个独立模型 |
| **梯度冲突** | 无（推理解耦） | 有（需要权衡） | 有（PCGrad抑制） |
| **调优难度** | 简单（阈值） | 复杂（权重+缩放） | 中等（PCGrad参数） |
| **平局召回** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **胜负准确** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **训练时间** | 15-25分钟 | 10-15分钟 | 10-15分钟 |
| **推荐场景** | **生产部署** | 快速实验 | 性能对比 |

---

### 架构演进总结

| 阶段 | 方案 | 核心问题 | 解决方案 |
|------|------|---------|---------|
| 1 | 经典三分类 | 梯度冲突、平局召回低 | ❌ 废弃 |
| 2 | 双头输出 | 单模型学习两类特征 | ✅ 任务解耦 |
| 3 | 两阶段训练 | 梯度冲突仍存在 | ✅ PCGrad抑制 |
| 4 | SAE稀疏特征 | 平局特征冗余 | ✅ Top-K筛选 |
| 5 | 联合训练SAE+BR | 多任务梯度权衡 | ✅ 权重调优 |
| 6 | 级联推理 | 完全解耦 | 🏆 **当前最佳** |

---

### 关键设计决策

#### 1. 为什么冻结 SAE 编码器？

**理由**：
- SAE 已学到稀疏特征组合，无需继续调整
- 避免有监督信号破坏稀疏性
- 减少训练参数，加速收敛

#### 2. 为什么使用 logit 缩放？（仅联合训练）

**问题**：SAE 线性头与 BinaryRanker MLP 输出 logit 尺度不同
- SAE 线性头：tie_logit ∈ [-2, 2]（稀疏特征范围小）
- BinaryRanker：winner_logits ∈ [-5, 5]（MLP 非线性放大）

**解决**：独立缩放
```python
tie_prob = sigmoid(tie_logit * tie_scale)
winner_probs = softmax(winner_logits * winner_scale)
```

#### 3. 为什么采用级联推理？

**理由**：
- **完全解耦**：平局判定与胜负判定在推理时完全分离
- **专注单一任务**：各模型专注单一二分类，训练稳定
- **性能最优**：避免多任务学习的权衡，各模型达到最优
- **易于调优**：仅需调整平局判定阈值，无需调整损失权重

---

## 参考文献

1. **Focal Loss** - Lin et al. (2017): 处理类别不平衡
2. **PCGrad** - Yu et al. (2020): 多任务学习梯度冲突抑制
3. **Sparse Autoencoders** - Anthropic (2023): 可解释性特征发现
4. **Learning to Rank** - Burges et al. (2005): 排序学习理论基础
5. **Calibration** - Guo et al. (2017): 神经网络概率校准

---

## 项目文件结构

```
mlp_ranker/
├── eval_three_class_cascade.py        # 🏆 当前最佳：级联三分类推理
├── train_three_class_joint.py         # 联合训练SAE+BinaryRanker（备选）
├── train_three_class_transformer.py   # Transformer联合训练（实验）
├── diagnose_embeddings.py             # 嵌入质量诊断工具
├── explore/                            # 历史探索方案
│   ├── train_three_class_classify.py      # 方案A：经典三分类
│   ├── train_two_header_classify.py       # 方案B：双头输出
│   ├── train_two_stage_ranker.py          # 方案C：两阶段训练
│   ├── train_binary_with_uncertainty.py   # 方案D：二分类+不确定性
│   └── train_binary_no_tie.py             # 方案E：无平局二分类
├── sae_classify/                       # SAE稀疏自编码器
│   ├── sae_tie_split.py                    # SAE训练与特征分析
│   └── sae_linear_classifier.py            # SAE线性分类器
└── README.md                           # 本文档
```
