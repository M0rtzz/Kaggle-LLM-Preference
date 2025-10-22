# MLP Ranker：二分类+置信度建模

轻量级LLM响应排序器，使用**二分类+不确定性建模**架构，解决三分类训练不稳定问题。

---

## 核心思想

### 问题重新定义

原三分类问题：
- 类别0：A赢
- 类别1：B赢
- 类别2：平局

**问题**：平局不是A/B的中间状态，而是"难以区分"的体现。用独立类别建模会导致：
1. 决策边界模糊
2. 训练不稳定（梯度爆炸）
3. 模型倾向于预测多数类

### 新架构

**二分类+置信度建模**：

```
score ∈ ℝ:      偏好分数（正数=A赢，负数=B赢）
confidence ∈ [0,1]:  置信度（高=明确结果，低=平局）
```

**推理逻辑**：
```python
if confidence < threshold:
    预测 = 平局
else:
    预测 = A赢 if score > 0 else B赢
```

**优势**：
- 数学语义清晰：平局 = 不确定性
- 训练稳定：二分类优化更容易
- 可解释性强：置信度直接反映预测可靠性

---

## 架构详解

### 模型组件（`models.py`）

#### 1. **Low-rank Bilinear交互**
```
s_bilinear = v1^T (U @ V^T) v2 / √r
```
- 捕捉嵌入空间的二阶交互模式
- 低秩分解减少参数：d² → 2d×r

#### 2. **Score MLP**
```
输入: [v1-v2, |v1-v2|, v1⊙v2]  (差分特征)
输出: score ∈ ℝ
```
- 预测A vs B的偏好分数

#### 3. **Confidence MLP**
```
输入: [v1-v2, |v1-v2|, v1⊙v2]
输出: confidence ∈ [0,1]  (Sigmoid激活)
```
- 预测预测的可靠性

### 损失函数（`losses.py`）

#### 总损失
```
ℒ = ℒ_ranking + λ₁·ℒ_tie_conf + λ₂·ℒ_tie_score
```

#### 组件说明

1. **非平局样本**（label=0或1）
   ```python
   # 加权二分类交叉熵
   y_binary = (label == 0).float()  # A赢=1, B赢=0
   bce = F.binary_cross_entropy_with_logits(score, y_binary)

   # 置信度越高，错误惩罚越大
   weight = min_weight + (1 - min_weight) * confidence
   ℒ_ranking = (weight * bce).mean()
   ```

2. **平局样本**（label=2）
   ```python
   # 鼓励低置信度
   ℒ_tie_conf = confidence[tie_mask].mean()

   # 鼓励分数接近0
   ℒ_tie_score = score[tie_mask]^2.mean()
   ```

#### Focal Loss变种

对困难样本施加更大惩罚：
```python
focal_weight = (1 - p_correct)^gamma
ℒ = focal_weight * bce
```

---

## 使用指南

### 训练

#### 基础训练
```bash
cd mlp_ranker

# Toy测试（快速验证）
python train_mlp_ranker.py --toy-samples 512 --epochs 5 --normalize

# 完整训练
python train_mlp_ranker.py \
  --input ../dataset/train_embeddings.csv \
  --epochs 10 \
  --batch-size 256 \
  --lr 5e-4 \
  --normalize \
  --confidence-threshold 0.6
```

#### 重要参数

**模型参数**：
- `--low-rank 128`：Bilinear低秩维度
- `--mlp-hidden 256`：Score MLP隐层宽度
- `--confidence-hidden 128`：Confidence MLP隐层宽度
- `--normalize`：**强烈推荐**，对输入做L2归一化

**训练参数**：
- `--lr 5e-4`：学习率（默认5e-4，比三分类版本低）
- `--grad-clip 0.5`：梯度裁剪（防止爆炸）
- `--dropout 0.2`：Dropout比例
- `--random-swap-p 0.5`：A/B随机对调概率（数据增强）

**损失函数**：
- `--tie-conf-weight 1.0`：平局置信度损失权重
- `--tie-score-weight 0.5`：平局分数损失权重
- `--use-focal`：使用Focal Loss（处理困难样本）

**推理参数**：
- `--confidence-threshold 0.6`：平局判定阈值（可调优）

### 分析诊断

训练后运行分析工具：

```bash
python analyze_binary.py \
  --model-path light_ranker.pt \
  --input ../dataset/train_embeddings.csv \
  --confidence-threshold 0.6
```

**输出内容**：
1. 分置信度区间精度（0-0.3, 0.3-0.5, ...）
2. 分分数区间精度（验证score的判别力）
3. 平局样本置信度分布（诊断平局建模质量）
4. 阈值敏感性分析（寻找最优threshold）

---

## 超参数调优建议

### 稳定性优先（首次训练）

```bash
python train_mlp_ranker.py \
  --lr 3e-4 \           # 更低学习率
  --grad-clip 0.3 \     # 更强梯度裁剪
  --normalize \         # 必须开启
  --dropout 0.3 \       # 更强正则化
  --weight-decay 1e-3
```

### 精度优化（稳定后）

```bash
# 增大模型容量
--low-rank 256 \
--mlp-hidden 512 \
--confidence-hidden 256

# 调整损失权重
--tie-conf-weight 1.5 \    # 加大平局置信度约束
--tie-score-weight 0.3 \   # 放松分数约束

# 使用Focal Loss
--use-focal \
--focal-gamma 2.0
```

### 阈值调优

运行Grid Search：
```bash
for thresh in 0.4 0.5 0.6 0.7 0.8; do
  python analyze_binary.py \
    --confidence-threshold $thresh \
    | grep "总体精度"
done
```

选择验证精度最高的阈值。

---

## 训练日志示例

**健康的训练日志应该显示**：

```
[Epoch 01 Step 0010] loss=0.8234 acc=0.456
  样例: pred=[0, 1, 2], true=[0, 1, 2]
  置信度=['0.723', '0.812', '0.234'], 分数=['1.234', '-0.823', '0.045']

[Train 01] loss=0.7845 acc=0.448 lr=5.00e-04
  组件损失: ranking=0.6234, tie_conf=0.1234, tie_score=0.0377

[Eval  01] loss=0.7123 acc=0.461
  非平局置信度均值: 0.752
  平局置信度均值: 0.287       <- 显著低于非平局，说明学到了不确定性
  混淆矩阵(行=真实,列=预测):
[[3234  456  323]      <- A赢样本主要预测为A赢
 [ 512 3445  374]      <- B赢样本主要预测为B赢
 [ 823  745 1985]]     <- 平局样本有一定召回率
  类别召回: A赢=0.806, B赢=0.807, 平局=0.559
```

**异常信号**：
- 平局置信度均值 > 0.5：模型未学到不确定性
- 平局召回率 < 0.1：阈值过高或损失权重不合理
- Loss暴涨：梯度爆炸，需要降低学习率或增强裁剪

---

## 文件说明

### 核心模块
- `models.py`：`BinaryRankerWithUncertainty`模型定义
- `losses.py`：`BinaryRankingLoss` 和 `FocalBinaryRankingLoss`
- `train_mlp_ranker.py`：主训练脚本
- `analyze_binary.py`：诊断分析工具

### 备份文件
- `train_mlp_ranker_ternary_backup.py`：原三分类版本（保留作参考）

---

## 预期性能

| 指标 | 三分类版本 | 二分类+置信度 |
|------|-----------|--------------|
| 验证精度 | ~35% | **> 45%** |
| 训练稳定性 | 差（loss暴涨） | **稳定** |
| 平局召回率 | ~0% | **> 20%** |
| A/B召回率 | 不均衡 | **均衡(>60%)** |

---

## 故障排查

### 问题1：训练loss暴涨

**原因**：梯度爆炸

**解决方案**：
```bash
--lr 1e-4 \           # 降低学习率
--grad-clip 0.3 \     # 加强梯度裁剪
--normalize \         # 强制输入归一化
```

### 问题2：平局召回率为0

**原因**：置信度阈值过高或模型未学到不确定性

**诊断**：
```bash
python analyze_binary.py
# 检查 "平局置信度均值" 是否显著低于 "非平局置信度均值"
```

**解决方案**：
- 调低threshold（0.6 → 0.5）
- 增大`--tie-conf-weight`（1.0 → 1.5）

### 问题3：精度仍 < 40%

**原因**：嵌入质量不足

**诊断**：
```python
# 计算余弦相似度baseline
import torch
cos_sim = F.cosine_similarity(v1, v2)
# 如果无法通过cos_sim区分A/B赢，说明嵌入问题
```

**解决方案**：
- 换更强的Embedding模型（BGE-M3、GTE-Large）
- Fine-tune Qwen3-Embedding

---

## 理论背景

### 为什么二分类+置信度更优？

#### 数学角度
三分类softmax假设：
```
P(平局) 独立于 P(A赢) 和 P(B赢)
```

但实际上：
```
平局 ⟺ 难以区分A和B
     ⟺ P(A赢) ≈ P(B赢) ≈ 0.5
     ⟺ 不确定性高
```

二分类+置信度正确建模这一关系：
```
confidence = certainty(A vs B)
平局 ⟺ confidence < threshold
```

#### 信息论角度
三分类熵：
```
H(Y) = -[p_A log p_A + p_B log p_B + p_tie log p_tie]
```

难以优化，因为平局不携带方向信息。

分解为两步：
```
H(Y) = H(明确 vs 平局) + H(A vs B | 明确)
       ↑                  ↑
    confidence          score
```

各子问题更简单，训练更稳定。

---

## 参考文献

1. Ng et al. (1999) - Policy Invariance Under Reward Transformations
2. Lin et al. (2017) - Focal Loss for Dense Object Detection
3. Burges et al. (2005) - Learning to Rank using Gradient Descent

---

## 联系与反馈

如遇问题或有改进建议，请：
- 查看训练日志中的异常信号
- 运行`analyze_binary.py`诊断
- 调整超参数后重试

**快速验证Checklist**：
- [x] `--normalize`已开启
- [x] 学习率 ≤ 5e-4
- [x] 梯度裁剪 ≤ 0.5
- [x] Toy测试通过（loss平滑下降）
- [x] 平局置信度 < 非平局置信度
