"""
路径2：基于不确定性的二分类方法

核心思想：
- 训练一个二分类模型预测 P(A wins)
- 推理时：如果 P(A) ∈ (threshold_low, threshold_high)，则判定为平局
- 优势：不强行学习"平局特征"，而是利用模型的自然不确定性

训练策略：
1. 只在非平局样本上训练（label=0或1）
2. 使用标准BCE loss
3. 推理时根据概率阈值推断平局

用法：
    # Toy测试
    python mlp_ranker/train_binary_with_uncertainty.py --toy-samples 256 --epochs 5

    # 完整训练
    python mlp_ranker/train_binary_with_uncertainty.py \
        --input dataset/train_embeddings.csv \
        --epochs 15 \
        --batch-size 256 \
        --lr 5e-4 \
        --tie-threshold-low 0.40 \
        --tie-threshold-high 0.60
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 数据处理工具
# ============================================================

def string_to_embedding(s: str) -> np.ndarray:
    """空格分隔的字符串 → numpy数组"""
    return np.fromstring(s, sep=' ')


def determine_label(row: pd.Series) -> int:
    """
    根据winner_model_a/b/tie列确定标签。
    返回: 0=A赢, 1=B赢, 2=平局
    """
    if row['winner_model_a'] == 1:
        return 0
    elif row['winner_model_b'] == 1:
        return 1
    elif row['winner_tie'] == 1:
        return 2
    else:
        raise ValueError(f"No winner found in row {row['id']}")


def load_embeddings_csv(
    csv_path: str,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    加载embeddings CSV。

    返回:
        emb_a: [N, D] numpy数组
        emb_b: [N, D] numpy数组
        labels: [N] 标签 (0/1/2)
        ids: [N] 样本ID
    """
    df = pd.read_csv(csv_path)

    # 解析embeddings
    emb_a = np.stack([string_to_embedding(s) for s in df['embedding_a']])
    emb_b = np.stack([string_to_embedding(s) for s in df['embedding_b']])

    # 归一化
    if normalize:
        emb_a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
        emb_b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)

    # 提取标签
    labels = np.array([determine_label(row) for _, row in df.iterrows()])
    ids = df['id'].values

    print(f"[数据] 加载 {len(labels)} 样本，embedding维度 {emb_a.shape[1]}")
    print(f"[数据] 标签分布: A赢={np.sum(labels==0)}, B赢={np.sum(labels==1)}, 平局={np.sum(labels==2)}")

    return emb_a, emb_b, labels, ids


def generate_toy_data(
    n_samples: int = 256,
    dim: int = 512,
    tie_ratio: float = 0.3,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    生成玩具数据用于快速测试。

    策略：
    - A赢: v1接近[1, 0, ...], v2接近[0, 1, ...]
    - B赢: v1接近[0, 1, ...], v2接近[1, 0, ...]
    - 平局: v1和v2都添加大噪声，使得难以区分
    """
    np.random.seed(42)

    n_tie = int(n_samples * tie_ratio)
    n_non_tie = n_samples - n_tie
    n_a = n_non_tie // 2
    n_b = n_non_tie - n_a

    emb_a = []
    emb_b = []
    labels = []

    # A赢样本
    for _ in range(n_a):
        v1 = np.random.randn(dim) * 0.3
        v1[0] += 2.0  # 强信号
        v2 = np.random.randn(dim) * 0.3
        v2[1] += 2.0
        emb_a.append(v1)
        emb_b.append(v2)
        labels.append(0)

    # B赢样本
    for _ in range(n_b):
        v1 = np.random.randn(dim) * 0.3
        v1[1] += 2.0
        v2 = np.random.randn(dim) * 0.3
        v2[0] += 2.0
        emb_a.append(v1)
        emb_b.append(v2)
        labels.append(1)

    # 平局样本（高噪声）
    for _ in range(n_tie):
        v1 = np.random.randn(dim) * 1.5  # 大噪声
        v2 = np.random.randn(dim) * 1.5
        # 添加微小差异但不明显
        v1[0] += np.random.choice([-0.5, 0.5])
        v2[0] += np.random.choice([-0.5, 0.5])
        emb_a.append(v1)
        emb_b.append(v2)
        labels.append(2)

    emb_a = np.stack(emb_a)
    emb_b = np.stack(emb_b)
    labels = np.array(labels)

    if normalize:
        emb_a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
        emb_b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)

    print(f"[玩具数据] 生成 {n_samples} 样本: A赢={n_a}, B赢={n_b}, 平局={n_tie}")

    return emb_a, emb_b, labels


# ============================================================
# 模型定义
# ============================================================

class BinaryRanker(nn.Module):
    """
    二分类排序模型：预测 P(A wins)

    架构：
    1. 输入归一化: L2 normalize输入embeddings
    2. Bilinear交互: s_bilin = v1^T (U @ V^T) v2 / √r → LayerNorm(1)
    3. 差分特征: [v1-v2, |v1-v2|, v1⊙v2]
    4. 特征拼接归一化: LayerNorm(3d+1)
    5. MLP: 特征 → 隐层 → LayerNorm → 隐层 → LayerNorm → logit
    6. 输出: sigmoid(logit / temperature) = P(A wins)

    归一化策略（强正则化）：
    - 4层归一化：输入/Bilinear/特征拼接/MLP最后层
    - 配合Dropout(0.3)和Weight Decay(1e-3)
    - 防止过拟合，鼓励输出不确定概率
    """

    def __init__(
        self,
        input_dim: int,
        low_rank: int = 64,
        mlp_hidden: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.low_rank = low_rank
        self.temperature = 1.0  # 温度参数，用于校准概率输出

        # Bilinear低秩分解
        self.bilinear_u = nn.Linear(input_dim, low_rank, bias=False)
        self.bilinear_v = nn.Linear(input_dim, low_rank, bias=False)

        # 归一化层
        self.bilinear_norm = nn.LayerNorm(1)  # Bilinear分支归一化

        # 差分特征维度: 3 * input_dim
        diff_dim = 3 * input_dim
        self.feature_norm = nn.LayerNorm(diff_dim + 1)  # 特征拼接后归一化

        # MLP（在最后一层前再加一层归一化）
        self.mlp = nn.Sequential(
            nn.Linear(diff_dim + 1, mlp_hidden),  # +1 for bilinear score
            nn.LayerNorm(mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.LayerNorm(mlp_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(mlp_hidden // 2),  # 最后一层前额外归一化
            nn.Linear(mlp_hidden // 2, 1),  # 输出单个logit
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """Xavier初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播（含多层归一化）。

        参数:
            v1: [B, D] embedding A
            v2: [B, D] embedding B

        返回:
            logit: [B, 1] 二分类logit
        """
        # 0. 输入归一化（位置1）
        v1 = F.normalize(v1, p=2, dim=1)
        v2 = F.normalize(v2, p=2, dim=1)

        # 1. Bilinear交互
        u1 = self.bilinear_u(v1)  # [B, r]
        u2 = self.bilinear_v(v2)  # [B, r]
        s_bilin = (u1 * u2).sum(dim=1, keepdim=True) / (self.low_rank ** 0.5)  # [B, 1]

        # Bilinear分支归一化（位置2）
        s_bilin = self.bilinear_norm(s_bilin)

        # 2. 差分特征
        diff = v1 - v2  # [B, D]
        abs_diff = torch.abs(diff)  # [B, D]
        prod = v1 * v2  # [B, D]
        features = torch.cat([diff, abs_diff, prod], dim=1)  # [B, 3D]

        # 3. 拼接bilinear分数
        features = torch.cat([features, s_bilin], dim=1)  # [B, 3D+1]

        # 特征拼接后归一化（位置3）
        features = self.feature_norm(features)

        # 4. MLP（内部已在最后一层前有归一化，位置4）
        logit = self.mlp(features)  # [B, 1]

        return logit

    def predict_proba(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
        use_temperature: bool = True,
    ) -> torch.Tensor:
        """
        预测概率 P(A wins)。

        参数:
            use_temperature: 是否使用温度校准（默认True）

        返回:
            prob: [B, 1] 概率值 ∈ [0, 1]
        """
        logit = self.forward(v1, v2)
        if use_temperature:
            logit = logit / self.temperature
        prob = torch.sigmoid(logit)
        return prob

    def predict_three_class(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
        tie_threshold_low: float = 0.40,
        tie_threshold_high: float = 0.60,
    ) -> torch.Tensor:
        """
        三分类预测（基于不确定性）。

        逻辑:
            if tie_threshold_low < P(A) < tie_threshold_high:
                prediction = 2 (平局)
            elif P(A) >= tie_threshold_high:
                prediction = 0 (A赢)
            else:
                prediction = 1 (B赢)

        返回:
            preds: [B] 预测标签 (0/1/2)
        """
        prob = self.predict_proba(v1, v2).squeeze()  # [B]

        preds = torch.zeros_like(prob, dtype=torch.long)

        # 平局区间
        tie_mask = (prob > tie_threshold_low) & (prob < tie_threshold_high)
        preds[tie_mask] = 2

        # A赢
        a_wins_mask = (prob >= tie_threshold_high)
        preds[a_wins_mask] = 0

        # B赢
        b_wins_mask = (prob <= tie_threshold_low)
        preds[b_wins_mask] = 1

        return preds


# ============================================================
# 训练和评估
# ============================================================

@dataclass
class BatchStats:
    """批次统计"""
    loss: float = 0.0
    correct: int = 0
    total: int = 0

    def update(self, loss: float, correct: int, total: int):
        self.loss += loss
        self.correct += correct
        self.total += total

    def get_accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    def get_avg_loss(self) -> float:
        return self.loss / self.total if self.total > 0 else 0.0


def train_epoch(
    model: BinaryRanker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
    label_smoothing: float = 0.1,
    tie_loss_weight: float = 1.0,
) -> Tuple[float, float]:
    """
    训练一个epoch（混合训练：非平局用BCE，平局用MSE）。

    参数:
        label_smoothing: 标签平滑系数（0.1 means 0→0.1, 1→0.9）
        tie_loss_weight: 平局损失权重

    返回:
        (平均loss, 准确率)
    """
    model.train()
    stats = BatchStats()

    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        # 分离非平局和平局样本
        non_tie_mask = (labels != 2)
        tie_mask = (labels == 2)

        total_loss = torch.tensor(0.0, device=device)
        batch_correct = 0
        batch_total = 0

        # ========== 1. 非平局样本：BCE with Label Smoothing ==========
        if non_tie_mask.any():
            v1_non_tie = v1[non_tie_mask]
            v2_non_tie = v2[non_tie_mask]
            labels_non_tie = labels[non_tie_mask].float()  # 0 or 1

            # Label smoothing: 0 → ε, 1 → 1-ε
            labels_smoothed = labels_non_tie * (1.0 - label_smoothing) + label_smoothing * 0.5

            # 前向传播（不使用temperature，训练时temperature=1）
            logits_non_tie = model(v1_non_tie, v2_non_tie).squeeze()

            # BCE loss
            loss_non_tie = F.binary_cross_entropy_with_logits(
                logits_non_tie, labels_smoothed
            )
            total_loss = total_loss + loss_non_tie

            # 统计准确率（非平局样本）
            probs_non_tie = torch.sigmoid(logits_non_tie)
            preds_non_tie = (probs_non_tie > 0.5).long()
            batch_correct += (preds_non_tie == labels_non_tie.long()).sum().item()
            batch_total += len(labels_non_tie)

        # ========== 2. 平局样本：MSE(P, 0.5) ==========
        if tie_mask.any():
            v1_tie = v1[tie_mask]
            v2_tie = v2[tie_mask]

            # 前向传播
            logits_tie = model(v1_tie, v2_tie).squeeze()
            probs_tie = torch.sigmoid(logits_tie)

            # 目标：让P(A)接近0.5（不确定）
            target_prob = torch.full_like(probs_tie, 0.5)
            loss_tie = F.mse_loss(probs_tie, target_prob)

            total_loss = total_loss + tie_loss_weight * loss_tie

        # ========== 3. 反向传播 ==========
        if total_loss.item() > 0:
            optimizer.zero_grad()
            total_loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            # 更新统计（只计算非平局的准确率）
            if batch_total > 0:
                stats.update(
                    loss=total_loss.item() * batch_total,
                    correct=batch_correct,
                    total=batch_total,
                )

    return stats.get_avg_loss(), stats.get_accuracy()


def evaluate(
    model: BinaryRanker,
    loader: DataLoader,
    device: torch.device,
    tie_threshold_low: float = 0.40,
    tie_threshold_high: float = 0.60,
) -> dict:
    """
    评估模型（包含三分类指标）。

    返回:
        metrics字典，包含:
        - binary_acc: 二分类准确率（非平局样本）
        - binary_auc: 二分类AUC
        - three_class_acc: 三分类准确率
        - tie_auc: 平局AUC (one-vs-rest)
        - tie_precision/recall/f1: 平局指标
        - confusion_matrix: 混淆矩阵
    """
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for v1, v2, labels in loader:
            v1 = v1.to(device)
            v2 = v2.to(device)

            probs = model.predict_proba(v1, v2).squeeze().cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    # 1. 二分类指标（只在非平局样本上）
    non_tie_mask = (all_labels != 2)
    if non_tie_mask.any():
        probs_binary = all_probs[non_tie_mask]
        labels_binary = all_labels[non_tie_mask]
        preds_binary = (probs_binary > 0.5).astype(int)

        binary_acc = accuracy_score(labels_binary, preds_binary)
        binary_auc = roc_auc_score(labels_binary, probs_binary)
    else:
        binary_acc = 0.0
        binary_auc = 0.0

    # 2. 三分类预测
    preds_three = []
    for p in all_probs:
        if tie_threshold_low < p < tie_threshold_high:
            preds_three.append(2)  # 平局
        elif p >= tie_threshold_high:
            preds_three.append(0)  # A赢
        else:
            preds_three.append(1)  # B赢
    preds_three = np.array(preds_three)

    three_class_acc = accuracy_score(all_labels, preds_three)

    # 3. 平局AUC (one-vs-rest)
    tie_labels_binary = (all_labels == 2).astype(int)
    # 平局概率 = 1 - |P(A) - 0.5| * 2 （越接近0.5，平局概率越高）
    tie_probs = 1.0 - np.abs(all_probs - 0.5) * 2.0

    if tie_labels_binary.sum() > 0 and tie_labels_binary.sum() < len(tie_labels_binary):
        tie_auc = roc_auc_score(tie_labels_binary, tie_probs)
    else:
        tie_auc = 0.0

    # 4. 混淆矩阵和平局指标
    cm = confusion_matrix(all_labels, preds_three, labels=[0, 1, 2])

    # 平局的precision/recall
    tie_tp = cm[2, 2]
    tie_fp = cm[0, 2] + cm[1, 2]
    tie_fn = cm[2, 0] + cm[2, 1]

    tie_precision = tie_tp / (tie_tp + tie_fp) if (tie_tp + tie_fp) > 0 else 0.0
    tie_recall = tie_tp / (tie_tp + tie_fn) if (tie_tp + tie_fn) > 0 else 0.0
    tie_f1 = 2 * tie_precision * tie_recall / (tie_precision + tie_recall) if (tie_precision + tie_recall) > 0 else 0.0

    # 平局预测比例
    tie_pred_ratio = (preds_three == 2).sum() / len(preds_three)
    tie_true_ratio = (all_labels == 2).sum() / len(all_labels)

    metrics = {
        'binary_acc': binary_acc,
        'binary_auc': binary_auc,
        'three_class_acc': three_class_acc,
        'tie_auc': tie_auc,
        'tie_precision': tie_precision,
        'tie_recall': tie_recall,
        'tie_f1': tie_f1,
        'tie_pred_ratio': tie_pred_ratio,
        'tie_true_ratio': tie_true_ratio,
        'confusion_matrix': cm,
    }

    return metrics


def calibrate_temperature(
    model: BinaryRanker,
    loader: DataLoader,
    device: torch.device,
    max_iter: int = 50,
    lr: float = 0.01,
) -> float:
    """
    在验证集上校准温度参数T，通过最小化负对数似然（NLL）。

    温度校准原理：
    - 训练后的模型可能输出过度自信的概率（接近0或1）
    - 通过学习温度T，调整logits: logit_calibrated = logit / T
    - T > 1时，概率分布更平滑（减少过度自信）
    - T < 1时，概率分布更锐利（增加自信）

    参数:
        model: 训练好的模型
        loader: 验证集DataLoader
        device: 设备
        max_iter: 最大优化迭代次数
        lr: 温度优化学习率

    返回:
        optimal_temperature: 最优温度值
    """
    model.eval()

    # 收集所有logits和标签（只用非平局样本校准）
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for v1, v2, labels in loader:
            v1 = v1.to(device)
            v2 = v2.to(device)
            labels = labels.to(device)

            # 只保留非平局样本
            non_tie_mask = (labels != 2)
            if not non_tie_mask.any():
                continue

            v1_filtered = v1[non_tie_mask]
            v2_filtered = v2[non_tie_mask]
            labels_filtered = labels[non_tie_mask].float()

            logits = model(v1_filtered, v2_filtered).squeeze()

            all_logits.append(logits)
            all_labels.append(labels_filtered)

    if len(all_logits) == 0:
        print("[温度校准] 警告：没有非平局样本，跳过校准")
        return 1.0

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    # 初始化温度参数（可学习）
    temperature = torch.nn.Parameter(torch.ones(1, device=device))
    optimizer = torch.optim.LBFGS([temperature], lr=lr, max_iter=max_iter)

    def eval_loss():
        optimizer.zero_grad()
        # 校准后的logits
        logits_scaled = all_logits / temperature
        # NLL loss
        loss = F.binary_cross_entropy_with_logits(logits_scaled, all_labels)
        loss.backward()
        return loss

    optimizer.step(eval_loss)

    optimal_temp = temperature.item()
    print(f"[温度校准] 最优温度: {optimal_temp:.4f}")

    # 更新模型的温度参数
    model.temperature = optimal_temp

    return optimal_temp


def print_metrics(metrics: dict, prefix: str = ""):
    """打印评估指标"""
    print(f"{prefix}二分类准确率: {metrics['binary_acc']:.4f}")
    print(f"{prefix}二分类AUC:     {metrics['binary_auc']:.4f}")
    print(f"{prefix}三分类准确率:   {metrics['three_class_acc']:.4f}")
    print(f"{prefix}平局AUC:        {metrics['tie_auc']:.4f}")
    print(f"{prefix}平局Precision:  {metrics['tie_precision']:.4f}")
    print(f"{prefix}平局Recall:     {metrics['tie_recall']:.4f}")
    print(f"{prefix}平局F1:         {metrics['tie_f1']:.4f}")
    print(f"{prefix}平局预测比例:   {metrics['tie_pred_ratio']:.2%} (真实: {metrics['tie_true_ratio']:.2%})")
    print(f"{prefix}混淆矩阵:")
    print(metrics['confusion_matrix'])


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="路径2: 基于不确定性的二分类方法")

    # 数据参数
    parser.add_argument('--input', type=str, default='../dataset/train_embeddings.csv', help='输入CSV路径（相对于mlp_ranker目录）')
    parser.add_argument('--toy-samples', type=int, default=None, help='玩具数据样本数（用于快速测试）')
    parser.add_argument('--normalize', action='store_true', default=True, help='是否归一化embeddings')

    # 模型参数
    parser.add_argument('--low-rank', type=int, default=64, help='Bilinear低秩维度')
    parser.add_argument('--mlp-hidden', type=int, default=256, help='MLP隐层维度')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout比例（强正则化）')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=15, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=256, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-3, help='权重衰减（强正则化）')
    parser.add_argument('--grad-clip', type=float, default=1.0, help='梯度裁剪')
    parser.add_argument('--label-smoothing', type=float, default=0.2, help='标签平滑系数（0.1 means 0→0.1, 1→0.9）')
    parser.add_argument('--tie-loss-weight', type=float, default=0.1, help='平局损失权重')
    parser.add_argument('--early-stopping-patience', type=int, default=5, help='Early stopping耐心值')

    # 推理参数
    parser.add_argument('--tie-threshold-low', type=float, default=0.45, help='平局下界')
    parser.add_argument('--tie-threshold-high', type=float, default=0.55, help='平局上界')

    # 其他
    parser.add_argument('--output', type=str, default='binary_ranker.pt', help='模型保存路径')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--calibrate-temp', action='store_true', default=True, help='是否启用温度校准')

    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[设备] {device}")

    # ========== 加载数据 ==========
    if args.toy_samples is not None:
        print(f"\n[模式] 玩具数据测试 ({args.toy_samples} 样本)")
        emb_a, emb_b, labels = generate_toy_data(
            n_samples=args.toy_samples,
            normalize=args.normalize,
        )
    else:
        if args.input is None:
            raise ValueError("必须指定 --input 或 --toy-samples")
        print(f"\n[模式] 完整训练 (数据: {args.input})")
        emb_a, emb_b, labels, _ = load_embeddings_csv(
            args.input,
            normalize=args.normalize,
        )

    # 划分训练/验证集
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=args.seed,
        stratify=labels,
    )

    train_emb_a = torch.from_numpy(emb_a[train_idx]).float()
    train_emb_b = torch.from_numpy(emb_b[train_idx]).float()
    train_labels = torch.from_numpy(labels[train_idx]).long()

    val_emb_a = torch.from_numpy(emb_a[val_idx]).float()
    val_emb_b = torch.from_numpy(emb_b[val_idx]).float()
    val_labels = torch.from_numpy(labels[val_idx]).long()

    train_dataset = TensorDataset(train_emb_a, train_emb_b, train_labels)
    val_dataset = TensorDataset(val_emb_a, val_emb_b, val_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"[数据] 训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    # ========== 创建模型 ==========
    input_dim = emb_a.shape[1]
    model = BinaryRanker(
        input_dim=input_dim,
        low_rank=args.low_rank,
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
    ).to(device)

    print(f"\n[模型] BinaryRanker")
    print(f"  - 输入维度: {input_dim}")
    print(f"  - Low-rank: {args.low_rank}")
    print(f"  - MLP隐层: {args.mlp_hidden}")
    print(f"  - 参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ========== 训练循环 ==========
    print(f"\n{'='*60}")
    print("开始训练")
    print(f"{'='*60}\n")

    best_val_f1 = 0.0  # 改为监控平局F1
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        # 训练（传入label_smoothing和tie_loss_weight）
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, device,
            grad_clip=args.grad_clip,
            label_smoothing=args.label_smoothing,
            tie_loss_weight=args.tie_loss_weight,
        )

        # 验证
        val_metrics = evaluate(
            model, val_loader, device,
            tie_threshold_low=args.tie_threshold_low,
            tie_threshold_high=args.tie_threshold_high,
        )

        print(f"Epoch {epoch}/{args.epochs}")
        print(f"  训练: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        print(f"  验证: 二分类Acc={val_metrics['binary_acc']:.4f}, "
              f"三分类Acc={val_metrics['three_class_acc']:.4f}, "
              f"平局AUC={val_metrics['tie_auc']:.4f}")
        print(f"  平局: P={val_metrics['tie_precision']:.4f}, "
              f"R={val_metrics['tie_recall']:.4f}, "
              f"F1={val_metrics['tie_f1']:.4f}, "
              f"预测比例={val_metrics['tie_pred_ratio']:.2%}")

        # 保存最佳模型（改为基于平局F1）
        current_f1 = val_metrics['tie_f1']
        if current_f1 > best_val_f1:
            best_val_f1 = current_f1
            best_epoch = epoch
            patience_counter = 0  # 重置计数器

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'args': vars(args),
            }, args.output)
            print(f"  ✓ 保存最佳模型 (平局F1={best_val_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  早停计数: {patience_counter}/{args.early_stopping_patience}")

        # Early Stopping
        if patience_counter >= args.early_stopping_patience:
            print(f"\n[Early Stopping] {args.early_stopping_patience}个epoch未提升，提前停止训练")
            break

        print()

    # ========== 最终评估 ==========
    print(f"\n{'='*60}")
    print("训练完成")
    print(f"{'='*60}\n")

    # 加载最佳模型
    checkpoint = torch.load(args.output, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"最佳模型: Epoch {best_epoch}")

    # ========== Temperature Calibration ==========
    if args.calibrate_temp:
        print(f"\n{'='*60}")
        print("温度校准")
        print(f"{'='*60}\n")

        optimal_temp = calibrate_temperature(
            model, val_loader, device,
            max_iter=50, lr=0.01
        )

        # 重新保存带温度校准的模型
        checkpoint['model_state_dict'] = model.state_dict()
        checkpoint['temperature'] = optimal_temp
        torch.save(checkpoint, args.output)
        print(f"✓ 已保存校准后的模型")

    print("\n验证集指标（校准前）:")
    print_metrics(checkpoint['val_metrics'], prefix="  ")

    # 用校准后的模型重新评估
    if args.calibrate_temp:
        print("\n验证集指标（校准后）:")
        val_metrics_calibrated = evaluate(
            model, val_loader, device,
            tie_threshold_low=args.tie_threshold_low,
            tie_threshold_high=args.tie_threshold_high,
        )
        print_metrics(val_metrics_calibrated, prefix="  ")

    print(f"\n模型已保存至: {args.output}")

    # ========== 阈值敏感性分析 ==========
    print(f"\n{'='*60}")
    print("阈值敏感性分析")
    print(f"{'='*60}\n")

    threshold_candidates = [
        (0.35, 0.65),
        (0.38, 0.62),
        (0.40, 0.60),
        (0.42, 0.58),
        (0.45, 0.55),
    ]

    print("格式: (low, high) -> 三分类Acc / 平局AUC / 平局F1 / 平局预测比例")
    print("-" * 60)

    best_threshold = None
    best_f1 = 0.0

    for low, high in threshold_candidates:
        metrics = evaluate(model, val_loader, device, low, high)
        print(f"({low:.2f}, {high:.2f}) -> "
              f"Acc={metrics['three_class_acc']:.4f} / "
              f"AUC={metrics['tie_auc']:.4f} / "
              f"F1={metrics['tie_f1']:.4f} / "
              f"比例={metrics['tie_pred_ratio']:.2%}")

        if metrics['tie_f1'] > best_f1:
            best_f1 = metrics['tie_f1']
            best_threshold = (low, high)

    print(f"\n推荐阈值: {best_threshold} (平局F1={best_f1:.4f})")


if __name__ == '__main__':
    main()
