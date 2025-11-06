# SAE平局分类器处理流程

## 概览

本文档展示基于**稀疏自编码器(SAE)**的平局/非平局分类处理流程，包含两个核心模块：
- **sae_tie_split.py**: SAE训练与特征分析
- **sae_linear_classifier.py**: 线性分类器训练

---

## 完整处理流程

```mermaid
flowchart TD
    Start([开始]) --> LoadData[加载嵌入数据<br/>embedding_a, embedding_b, winner]

    LoadData --> BuildVector[构造综合向量 v<br/>v = [v1-v2, |v1-v2|, v1⊙v2, cosine_sim]<br/>维度: 3D+1]

    BuildVector --> Normalize[特征标准化<br/>零均值, 单位方差]

    Normalize --> TrainSAE[训练K-Sparse SAE<br/>编码器: Linear → ReLU → Top-K<br/>解码器: Linear<br/>损失: MSE + L1稀疏]

    TrainSAE --> SaveSAE[保存SAE模型<br/>+ 标准化参数]

    SaveSAE --> Encode[SAE编码<br/>输入v → 隐层激活z]

    Encode --> Split{按标签划分}

    Split -->|winner=2| TieGroup[平局组 z_tie]
    Split -->|winner=0/1| NonTieGroup[非平局组 z_non]

    TieGroup --> AnalyzeFeatures[特征分析]
    NonTieGroup --> AnalyzeFeatures

    AnalyzeFeatures --> TopFeatures[提取Top特征<br/>1. 效应量排序 Cohen's d<br/>2. L1逻辑回归系数<br/>3. 类内平均激活]

    TopFeatures --> EvalFeatures[评估特征组合<br/>- 平局Top-3<br/>- 非平局Top-3<br/>- 效应量Top-K<br/>- L1 Top-K]

    EvalFeatures --> SaveResults1[输出分析报告<br/>+ 混淆矩阵]

    SaveResults1 --> LinearClassifier[===线性分类器模块===]

    LinearClassifier --> LoadSAE[加载SAE检查点<br/>+ 标准化参数]

    LoadSAE --> LoadNewData[加载新数据<br/>或使用同一数据集]

    LoadNewData --> EncodeNew[使用SAE编码<br/>v_new → z_new]

    EncodeNew --> SelectStrategy{选择特征策略}

    SelectStrategy -->|all| UseAll[使用全部隐层特征]
    SelectStrategy -->|effect| UseEffect[使用效应量Top-K]
    SelectStrategy -->|l1| UseL1[使用L1 Top-K]
    SelectStrategy -->|manual| UseManual[手动指定索引]

    UseAll --> TrainLR[训练逻辑回归<br/>StandardScaler + LR<br/>可选: CV调参]
    UseEffect --> TrainLR
    UseL1 --> TrainLR
    UseManual --> TrainLR

    TrainLR --> EvalLR[测试集评估<br/>Acc, AUC, F1<br/>Precision, Recall]

    EvalLR --> SaveClassifier[保存线性分类器<br/>权重 + 特征索引 + 标准化参数]

    SaveClassifier --> End([结束])

    style Start fill:#e1f5e1
    style End fill:#ffe1e1
    style TrainSAE fill:#fff4e1
    style TrainLR fill:#fff4e1
    style AnalyzeFeatures fill:#e1f0ff
    style EvalFeatures fill:#e1f0ff
    style LinearClassifier fill:#f0e1ff
```

---

## 详细步骤说明

### 阶段1: 数据准备与特征构造

**步骤1: 加载嵌入数据**
- 输入: CSV文件 (embedding_a, embedding_b, winner_model_a/b/tie)
- 标签映射: A赢=0, B赢=1, 平局=2
- 可选: L2归一化嵌入向量

**步骤2: 构造综合向量**
```python
v = [v1 - v2,          # 差值 (D维)
     |v1 - v2|,        # 绝对差 (D维)
     v1 ⊙ v2,          # 逐元素积 (D维)
     cosine_sim(v1,v2)] # 余弦相似度 (1维)
# 总维度: 3D + 1
```

**步骤3: 特征标准化**
- 计算均值μ和标准差σ (逐特征维度)
- v_std = (v - μ) / σ
- 保存μ和σ供后续使用

---

### 阶段2: SAE训练与编码

**步骤4: 训练K-Sparse自编码器**

**模型结构:**
```
编码器: Linear(3D+1 → H) → ReLU → Top-K稀疏门控
解码器: Linear(H → 3D+1)
```

**训练目标:**
- 重构损失: MSE(v_std, v_reconstructed)
- 稀疏正则: L1(隐层激活) × λ
- 可选增强:
  - 代码去相关 (协方差矩阵非对角项惩罚)
  - 字典正交 (W^T W ≈ I)
  - 解码器列单位化

**Top-K稀疏机制:**
- 对每个样本的隐层激活，仅保留前K个最大值
- 其余置零，强制稀疏表示

**步骤5: SAE编码**
- 输入标准化特征 v_std
- 输出隐层激活 z (N × H), 每行最多K个非零值

---

### 阶段3: 特征分析与评估

**步骤6: 按标签划分**
- z_tie: 平局样本的隐层激活
- z_non: 非平局样本的隐层激活

**步骤7: 提取Top特征**

**方法1: 效应量排序 (Cohen's d)**
```
d_j = (mean_tie_j - mean_non_j) / pooled_std_j
```
- 正值 → 该特征偏向平局
- 负值 → 该特征偏向非平局
- 按|d|降序选Top-K

**方法2: L1逻辑回归系数**
- 训练L1正则逻辑回归: y ~ z (y=1表示平局)
- 按|coef|降序选Top-K

**方法3: 类内平均激活**
- 分别计算z_tie和z_non每个特征的平均激活
- 选各自Top-3

**步骤8: 评估特征组合**

测试以下特征子集的分类能力 (8:2划分):
1. 平局Top-3
2. 非平局Top-3
3. 效应量Top-K
4. L1 Top-K
5. 效应量+L1组合

输出指标: Acc, AUC, F1, Precision, Recall, 混淆矩阵

---

### 阶段4: 线性分类器训练

**步骤9: 加载SAE检查点**
- 恢复SAE模型权重
- 恢复标准化参数 (μ, σ)

**步骤10: 特征选择**

支持4种策略:
- `all`: 使用全部H个隐层特征
- `effect`: 使用效应量Top-K
- `l1`: 使用L1逻辑回归Top-K
- `manual`: 手动指定索引列表

**步骤11: 训练逻辑回归**

**模型流程:**
```
输入z_selected → StandardScaler → LogisticRegression(balanced) → 预测概率
```

**可选调参模式 (--tune):**
- 3折分层交叉验证
- 超参网格:
  - solver: liblinear/saga
  - penalty: l1/l2/elasticnet
  - C: 0.1, 1, 3, 10
  - l1_ratio: 0.2, 0.5, 0.8 (elasticnet)
- 优化目标: AUC或F1
- 阈值调优: 在验证集上搜索最优F1阈值

**步骤12: 测试集评估**
- 输出完整指标: Acc, AUC, F1, Precision, Recall
- 混淆矩阵: [[TN, FP], [FN, TP]]

**步骤13: 保存分类器**
- 保存内容:
  - 逻辑回归权重 (coef, intercept)
  - StandardScaler参数 (mean, scale)
  - 特征索引列表
  - 评估指标

---

## 核心创新点

### 1. K-Sparse稀疏门控
- **传统SAE**: 使用L1正则鼓励稀疏，但激活仍是稠密的
- **K-Sparse SAE**: 强制每个样本仅激活K个特征，稀疏度可控且可解释性更强

### 2. 综合向量设计
- 融合差值、绝对差、逐元素积、相似度
- 与BinaryRanker输入形状一致 (3D+1)
- 捕捉多种交互模式

### 3. 特征可解释性分析
- 效应量: 统计显著性 (Cohen's d)
- L1系数: 预测重要性
- 字典原子能量分布: 理解特征关注的输入子块 (diff/abs/prod/score)

### 4. 两阶段设计
- **阶段1 (SAE)**: 无监督特征学习，发现数据内在结构
- **阶段2 (LR)**: 监督分类，专注于平局判别

---

## 关键超参数

### SAE训练
- `--hidden-dim`: 隐层维度 (默认512)
- `--topk`: Top-K稀疏度 (默认16)
- `--epochs`: 训练轮数 (默认120)
- `--l1-coef`: L1正则系数 (默认1e-3)
- `--lr`: 学习率 (默认1e-3, cosine退火)

### 特征选择
- `--selection`: 策略 (effect/l1/all/manual)
- `--topk`: Top-K特征数 (默认16)

### 线性分类器
- `--tune`: 启用CV调参
- `--cv`: 交叉验证折数 (默认3)
- `--objective`: 优化目标 (auc/f1)

---

## 使用示例

### 完整流程
```bash
# 1. 训练SAE并分析特征
python mlp_ranker/sae_classify/sae_tie_split.py \
    --input dataset/train_embeddings.csv \
    --hidden-dim 512 --topk 16 --epochs 120 \
    --export-csv analysis/sae_features.csv

# 2. 训练线性分类器 (效应量Top-12, 启用调参)
python mlp_ranker/sae_classify/sae_linear_classifier.py \
    --input dataset/train_embeddings.csv \
    --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
    --selection effect --topk 12 \
    --tune --cv 5 --objective auc \
    --linear-output artifacts/tie_classifier_effect12.npz
```

### 快速测试
```bash
# 小样本快速验证
python mlp_ranker/sae_classify/sae_tie_split.py --test --test-rows 512
```

---

## 输出产物

### sae_tie_split.py
1. **SAE检查点**: `mlp_ranker/artifacts/sae_tie_split.pt`
   - 模型权重
   - 标准化参数 (μ, σ)
   - 训练配置

2. **分析报告** (控制台):
   - 标签分布统计
   - 平局/非平局Top-3特征
   - 效应量排序Top-N
   - L1逻辑回归Top-N
   - 字典原子子块能量占比
   - 多组特征组合的分类性能

3. **特征统计CSV** (可选):
   - 每个隐层特征的密度、均值、效应量
   - 字典原子在diff/abs/prod/score子块的能量分布

### sae_linear_classifier.py
1. **线性分类器**: `artifacts/sae_linear_classifier_latest.npz`
   - 逻辑回归权重 (coef, intercept)
   - StandardScaler参数
   - 特征索引列表
   - 测试集评估指标

2. **评估报告** (控制台):
   - Acc, AUC, F1, Precision, Recall
   - 混淆矩阵
   - 最优阈值 (若启用调参)

---

## 技术细节

### 为什么使用Top-K稀疏?
- **可解释性**: 每个样本仅激活少数特征，便于人工分析
- **鲁棒性**: 强制稀疏减少过拟合风险
- **效率**: 稀疏激活加速推理

### 为什么标准化很重要?
- SAE对特征尺度敏感
- 标准化后各维度贡献更均衡
- 提升字典原子的可解释性

### 效应量 vs L1系数的区别?
- **效应量 (Cohen's d)**: 衡量组间差异的统计显著性，不依赖模型
- **L1系数**: 衡量特征在预测中的重要性，依赖线性假设
- 两者互补，组合使用效果更佳

---

## PPT展示要点

### 幻灯片1: 问题定义
- **目标**: 准确识别平局样本
- **挑战**: 平局占比较低，特征不明显
- **方案**: 两阶段 - SAE特征学习 + 线性分类

### 幻灯片2: 核心流程图
- 展示上方完整Mermaid流程图
- 突出四个阶段的颜色区分

### 幻灯片3: SAE稀疏编码
- **输入**: 3D+1综合向量
- **输出**: K-Sparse隐层激活 (每样本仅K个非零)
- **优势**: 可解释性强、鲁棒性高

### 幻灯片4: 特征分析方法
- 效应量排序
- L1逻辑回归
- 类内Top激活
- 字典原子解读

### 幻灯片5: 实验结果
- 展示不同特征组合的性能对比表格
- 混淆矩阵热图
- 最优配置推荐

### 幻灯片6: 关键优势
1. **两阶段解耦**: SAE无监督学习 + LR监督分类
2. **强可解释性**: 稀疏激活 + 特征重要性分析
3. **灵活配置**: 多种特征选择策略
4. **生产就绪**: 完整的保存/加载机制

---

## 常见问题

**Q: 为什么不直接用原始嵌入训练分类器?**
A: 原始嵌入维度高(D=1024)且冗余，SAE学习到的稀疏表示更紧凑且可解释。

**Q: Top-K如何选择?**
A: 建议K=隐层维度的3-5%。hidden_dim=512时，K=16较合适。过小损失表达能力，过大失去稀疏性。

**Q: 是否需要调参?**
A: 快速验证可用默认参数。生产环境建议启用`--tune`做CV搜索。

**Q: 如何选择特征策略?**
A: 优先尝试`effect`(效应量)，样本量大时可用`l1`。两者组合通常最优。

**Q: 能否用于在线推理?**
A: 可以。加载SAE检查点和线性分类器，对新样本做编码→特征选择→预测即可。

---

**文档生成时间**: 2025-11-06
**版本**: v1.0
**维护**: mlp_ranker/sae_classify/
