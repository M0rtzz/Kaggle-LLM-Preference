# MLP Ranker：LLM响应排序器技术文档

轻量级LLM响应排序器，记录了从经典三分类到SAE稀疏特征联合训练的**完整探索过程**。

---

## 📋 目录

1. [当前主力方案：联合训练SAE+BinaryRanker](#当前主力方案联合训练saebinaryranker)
2. [历史探索方案（explore/）](#历史探索方案)
3. [SAE稀疏自编码器方案（sae_classify/）](#sae稀疏自编码器方案)
4. [通用组件说明](#通用组件说明)
5. [故障排查](#故障排查)
6. [理论基础与设计哲学](#理论基础与设计哲学)

---

## 🏆 当前主力方案：联合训练SAE+BinaryRanker

**文件**：`train_three_class_joint.py`

### 核心架构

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

### 设计理念

#### 为什么使用SAE进行平局判别？

1. **平局特征的稀疏性**
   - 平局判定依赖少量关键特征组合（余弦相似度、L2距离、一致性指标）
   - SAE的Top-K稀疏门控能自动发现这些关键特征
   - 实验发现：仅16个稀疏特征就能达到52%的平局召回率

2. **避免梯度冲突**
   - SAE预训练阶段：无监督重构学习，不受标签影响
   - 联合训练阶段：冻结SAE编码器，仅训练线性分类头
   - BinaryRanker专注胜负判别，两者梯度互不干扰

3. **可解释性**
   - SAE隐层特征对应人类可理解的判别模式
   - 可通过特征选择（effect size / L1 logistic）分析关键特征

#### 为什么使用BinaryRanker进行胜负判别？

1. **密集差分特征**
   - 胜负判定需要全局差分信息：[v1-v2, |v1-v2|, v1⊙v2]
   - MLP能学习复杂非线性组合
   - 双线性相似度增强判别能力

2. **二分类建模清晰**
   - 仅输出 P(A wins) vs P(B wins)
   - 避免三分类的类别混淆问题

---

### 训练流程

#### 第一步：训练SAE自编码器

```bash
python mlp_ranker/sae_classify/sae_tie_split.py \
  --input ../dataset/train_embeddings.csv \
  --hidden-dim 512 \
  --topk 16 \
  --epochs 20 \
  --batch-size 512 \
  --normalize
```

**关键参数**：
- `--hidden-dim 512`：SAE隐层维度（建议4-8倍输入维度）
- `--topk 16`：Top-K稀疏门控阈值（每个样本仅保留最强的K个激活）
- `--sparsity-loss-weight 0.1`：稀疏正则化权重
- `--output mlp_ranker/artifacts/sae_tie_split.pt`：保存检查点路径

**输出文件**：
- `mlp_ranker/artifacts/sae_tie_split.pt`：SAE检查点
- 训练日志包含：重构损失、稀疏度统计、平局/非平局特征分析

#### 第二步：联合训练三分类模型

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
- `--checkpoint`：预训练SAE检查点路径（必需）
- `--selection`：SAE特征选择策略（详见下文）
  - `effect`：按效应量（Cohen's d）选择Top-K特征
  - `l1`：按L1逻辑回归系数选择Top-K特征
  - `manual`：手动指定特征索引（逗号分隔）
  - `all`：使用所有SAE隐层特征
- `--topk 16`：保留的Top-K特征数（仅effect/l1模式）
- `--tie-loss-weight 1.0`：平局损失权重
- `--winner-loss-weight 1.0`：胜负损失权重
- `--tie-logit-scale 1.0`：平局logit缩放因子（调整平局预测灵敏度）
- `--winner-logit-scale 1.0`：胜负logit缩放因子

**损失权重调优建议**：
- 默认 `1.0:1.0` 平衡训练
- 平局召回率低 → 增大 `--tie-loss-weight`（1.0 → 1.5）
- 胜负准确率低 → 增大 `--winner-loss-weight`（1.0 → 1.5）

**Logit缩放调优建议**：
- SAE线性头输出logit过小（tie_prob总是<0.3）→ 增大 `--tie-logit-scale`（1.0 → 1.5）
- SAE线性头输出logit过大（tie_prob总是>0.7）→ 减小 `--tie-logit-scale`（1.0 → 0.7）
- 观察验证集混淆矩阵动态调整

---

### 特征选择策略详解

#### 策略1：effect（推荐）

**原理**：计算平局/非平局样本在每个SAE隐层特征上的效应量（Cohen's d）

```python
effect_size = (mean_tie - mean_non_tie) / pooled_std
```

**优势**：
- ✅ 考虑均值差异和方差，更稳健
- ✅ 标准化指标，跨特征可比
- ✅ 适合特征分布差异显著的场景

**使用场景**：默认推荐，适用于大多数情况

#### 策略2：l1

**原理**：在SAE隐层激活上训练L1正则化逻辑回归，按系数绝对值选择Top-K

```python
LogisticRegression(penalty='l1', C=0.1).fit(sae_codes, binary_labels)
```

**优势**：
- ✅ 考虑特征间相关性（联合选择）
- ✅ L1自动做特征选择
- ✅ 适合高维稀疏场景

**使用场景**：SAE隐层维度很高（>512）且特征冗余时

#### 策略3：manual

**原理**：手动指定SAE隐层特征索引

```bash
--selection manual --feature-indices "0,5,12,23,45,67"
```

**使用场景**：
- 已知关键特征索引（通过sae_tie_split.py分析）
- 需要精确控制特征组合

#### 策略4：all

**原理**：使用所有SAE隐层特征（无筛选）

**使用场景**：
- SAE隐层维度较小（<256）
- 探索阶段，评估完整特征的性能上界

---

### 评估与调优

#### 关键指标

训练日志输出以下指标：

1. **三分类准确率**：整体分类正确率
2. **平局召回率**：正确识别平局的比例
3. **平局精确率**：预测为平局中的正确比例
4. **混淆矩阵**：详细的类别混淆情况
5. **Log Loss**：Kaggle竞赛评估指标

#### 调优流程

**步骤1：观察初始训练**
```bash
python mlp_ranker/train_three_class_joint.py \
  --input ../dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --epochs 5 --test-size 0.3
```

**步骤2：根据混淆矩阵调整**

情况A：平局被过度预测（第3列很大）
```bash
# 降低tie_logit_scale
--tie-logit-scale 0.8
```

情况B：平局召回率低（第3行第3列小）
```bash
# 增大tie_loss_weight或增大tie_logit_scale
--tie-loss-weight 1.5 --tie-logit-scale 1.2
```

情况C：胜负判别混淆（第1行第2列和第2行第1列大）
```bash
# 增大winner_loss_weight
--winner-loss-weight 1.5
```

**步骤3：完整训练**
```bash
python mlp_ranker/train_three_class_joint.py \
  --input ../dataset/train_embeddings.csv \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --epochs 15 --batch-size 512 \
  --tie-loss-weight 1.2 \
  --tie-logit-scale 1.1
```

---

## 📚 历史探索方案

以下方案存放于 `explore/` 目录，记录了项目的完整探索过程。

### 方案A：经典三分类（已废弃）

**文件**：`explore/train_three_class_classify.py`

**核心思想**：
- 直接输出 3-way softmax：P(A wins), P(B wins), P(tie)
- 使用标准交叉熵损失

**问题**：
- ❌ 平局与胜负特征混淆
- ❌ 梯度冲突严重（平局样本既拉低P(A wins)又拉低P(B wins)）
- ❌ 平局召回率不稳定（~15%）

**历史意义**：证明了三分类的根本缺陷，促使架构重构

---

### 方案B：双头输出排序器

**文件**：`explore/train_two_header_classify.py`

**核心思想**：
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

**优势**：
- ✅ 任务解耦清晰，训练稳定
- ✅ 平局特征与胜负特征可分别优化
- ✅ 支持Top-K特征选择和方向先验
- ✅ 阈值可调优，支持温度校准

**架构特点**：
- Tie头特征：相似度+统计特征（cos, L2, L2², L1, L∞, 范数比率等）
- Winner头特征：差分特征（v1-v2, |v1-v2|, v1⊙v2）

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
- TieNet仅使用相似度特征（cos, L2, 白化差分等）
- WinnerNet使用完整差分特征（v1-v2, |v1-v2|, v1⊙v2）

**增强特性**：
- ✅ PCGrad梯度冲突抑制
- ✅ Focal Loss处理困难样本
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
- `--use-pcgrad`：启用PCGrad梯度冲突抑制
- `--tie-focal-gamma 1.8`：Focal Loss聚焦参数
- `--near-boundary-sampling`：近边界优先采样
- `--calibrate-tie`：温度校准

---

### 方案D：二分类+不确定性建模

**文件**：`explore/train_binary_with_uncertainty.py`

**核心思想**：
- **只训练二分类器** P(A wins)，利用模型的自然不确定性推断平局
- 训练：仅在非平局样本上训练BCE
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

### 方案E：纯二分类（不适用）

**文件**：`explore/train_binary_no_tie.py`

**核心思想**：
- 完全忽略平局，仅训练 P(A wins) 二分类器
- 仅在非平局样本上训练

**结论**：
- ❌ 不适用于本竞赛（需要预测平局）
- 仅作为胜负判别的上界参考

---

## 🔬 SAE稀疏自编码器方案

存放于 `sae_classify/` 目录，是联合训练方案的基础。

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
- 收集平局/非平局样本的SAE隐层激活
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
- `--hidden-dim 512`：SAE隐层维度（建议输入维度的4-8倍）
- `--topk 16`：Top-K稀疏阈值
- `--sparsity-loss-weight 0.1`：稀疏正则化权重
- `--lr 1e-3`：学习率
- `--normalize`：输入L2归一化（必须开启）

**输出**：
- 检查点文件：包含SAE编码器/解码器权重
- 训练日志：重构损失、稀疏度统计
- 特征分析：平局判别的 Top-16 关键特征索引

---

### SAE-2：SAE线性分类器

**文件**：`sae_classify/sae_linear_classifier.py`

**核心原理**：
- 加载预训练SAE，冻结编码器权重
- 在SAE隐层激活上训练线性分类器（平局 vs 非平局）
- 支持特征选择：仅使用Top-K判别特征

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
  --epochs 10 --batch-size 512

# L1特征选择
python mlp_ranker/sae_classify/sae_linear_classifier.py \
  --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
  --selection l1 --topk 16
```

**关键参数**：
- `--checkpoint`：预训练SAE路径（必需）
- `--selection`：特征选择策略（effect/l1/manual/all）
- `--topk 16`：保留的Top-K特征数
- `--feature-indices "0,5,12,23"`：manual模式下手动指定特征索引

**性能**：
- 平局二分类准确率：~70%（仅判别tie vs non-tie）
- 平局召回率：~52%
- ⚠️ 注意：这是二分类性能，不是三分类

**用途**：
- 验证SAE稀疏特征的判别能力
- 为联合训练提供预训练检查点
- 分析哪些SAE特征对平局判别最重要

---

## 通用组件说明

以下组件在所有方案中复用：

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
- L2距离小（||v1-v2|| < 0.1）
- 白化差分范数小
- 方向一致性高

**SAE的优势**：
- Top-K稀疏门控自动筛选关键特征
- 仅16个稀疏激活就能达到52%平局召回率
- 避免冗余特征干扰判别

#### 2. 可解释性

SAE隐层单元对应人类可理解的特征模式：
```
隐层单元 #5:  激活 ⟺ cos_sim > 0.95
隐层单元 #12: 激活 ⟺ L2距离 < 0.08
隐层单元 #23: 激活 ⟺ 白化差分L∞ < 0.05
```

#### 3. 避免梯度冲突

**预训练阶段**（无监督）：
- SAE仅做重构学习，不受标签影响
- 发现数据内在的稀疏特征组合

**联合训练阶段**（有监督）：
- 冻结SAE编码器，仅训练线性分类头
- BinaryRanker独立训练，两者梯度互不干扰

---

### 架构演进总结

| 阶段 | 方案 | 核心问题 | 解决方案 |
|------|------|---------|---------|
| 1 | 经典三分类 | 梯度冲突、平局召回低 | ❌ 废弃 |
| 2 | 双头输出 | 单模型学习两类特征 | ✅ 任务解耦 |
| 3 | 两阶段训练 | 梯度冲突仍存在 | ✅ PCGrad抑制 |
| 4 | SAE稀疏特征 | 平局特征冗余 | ✅ Top-K筛选 |
| 5 | 联合训练SAE+BR | 完美融合稀疏+密集特征 | 🏆 当前最佳 |

---

### 关键设计决策

#### 1. 为什么冻结SAE编码器？

**理由**：
- SAE已学到稀疏特征组合，无需继续调整
- 避免有监督信号破坏稀疏性
- 减少训练参数，加速收敛

#### 2. 为什么使用logit缩放？

**问题**：SAE线性头与BinaryRanker MLP输出logit尺度不同
- SAE线性头：tie_logit ∈ [-2, 2]（稀疏特征范围小）
- BinaryRanker：winner_logits ∈ [-5, 5]（MLP非线性放大）

**解决**：独立缩放
```python
tie_prob = sigmoid(tie_logit * tie_scale)
winner_probs = softmax(winner_logits * winner_scale)
```

#### 3. 为什么特征选择重要？

**效应量（effect）vs L1逻辑回归**：
- **effect**：单变量差异，不考虑相关性 → 适合特征独立场景
- **l1**：联合选择，考虑特征冗余 → 适合高维冗余场景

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
├── explore/                              # 历史探索方案
│   ├── train_three_class_classify.py        # 方案A：经典三分类
│   ├── train_two_header_classify.py          # 方案B：双头输出
│   ├── train_two_stage_ranker.py             # 方案C：两阶段训练
│   ├── train_binary_with_uncertainty.py      # 方案D：二分类+不确定性
│   └── train_binary_no_tie.py                # 方案E：纯二分类
├── sae_classify/                         # SAE稀疏自编码器
│   ├── sae_tie_split.py                      # SAE训练与特征分析
│   └── sae_linear_classifier.py              # SAE线性分类器
├── train_three_class_joint.py            # 🏆 当前主力：联合训练SAE+BR
├── diagnose_embeddings.py                # 嵌入质量诊断工具
└── README.md                             # 本文档
```

---

## 贡献者

本项目由 Gracivio 开发，记录了完整的探索过程（16个提交，6个月探索）。
