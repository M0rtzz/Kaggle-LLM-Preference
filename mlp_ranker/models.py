"""
二分类+置信度建模的排序器架构。

核心思想：
- 平局不是独立类别，而是"不确定性"的体现
- score ∈ ℝ：正数=A赢，负数=B赢
- confidence ∈ [0,1]：高置信=明确结果，低置信=平局
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_features(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """
    基于两条嵌入向量构造差分特征。

    参数:
        v1: 张量 [B, d]，response A的嵌入
        v2: 张量 [B, d]，response B的嵌入

    返回:
        拼接后的特征 [B, 3d]：[差分, 绝对差分, Hadamard积]
    """
    delta = v1 - v2
    abs_delta = delta.abs()
    hadamard = v1 * v2
    return torch.cat([delta, abs_delta, hadamard], dim=-1)


class BinaryRankerWithUncertainty(nn.Module):
    """
    二分类排序器 + 不确定性建模。

    架构组成：
    1. Low-rank Bilinear 交互：v1^T (U @ V^T) v2
       - 捕捉嵌入空间的二阶交互模式
       - 低秩分解减少参数：d² → 2×d×low_rank

    2. Score MLP：差分特征 → 标量分数
       - 输入：[v1-v2, |v1-v2|, v1⊙v2]
       - 输出：score ∈ ℝ（正=A赢，负=B赢）

    3. Confidence MLP：差分特征 → 置信度
       - 输入：同上
       - 输出：confidence ∈ [0,1]（低值=平局）

    数学保证：
    - 输入归一化（可选）：stabilize bilinear scale
    - LayerNorm on features：减小不同维度尺度差异
    - Sigmoid on confidence：严格约束到[0,1]
    """

    def __init__(
        self,
        d: int,
        low_rank: int = 128,
        mlp_hidden: int = 256,
        confidence_hidden: int = 128,
        normalize_inputs: bool = True,
        dropout: float = 0.1,
    ) -> None:
        """
        参数:
            d: 嵌入维度
            low_rank: Bilinear低秩维度
            mlp_hidden: Score MLP隐层宽度
            confidence_hidden: Confidence MLP隐层宽度
            normalize_inputs: 是否对输入做L2归一化（强烈建议True）
            dropout: MLP dropout比例
        """
        super().__init__()
        self.normalize_inputs = normalize_inputs

        # Bilinear交互矩阵的低秩分解：M = U @ V^T
        self.u_proj = nn.Linear(d, low_rank, bias=False)
        self.v_proj = nn.Linear(d, low_rank, bias=False)
        # 缩放因子：避免内积过大导致梯度爆炸
        self.bilinear_scale = 1.0 / math.sqrt(max(low_rank, 1))

        # 差分特征维度
        feature_dim = 3 * d

        # 特征归一化层
        self.feature_norm = nn.LayerNorm(feature_dim)

        # Score分支：预测A vs B的偏好分数
        self.score_mlp = nn.Sequential(
            nn.Linear(feature_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, 1),
        )

        # Confidence分支：预测预测的可靠性
        self.confidence_mlp = nn.Sequential(
            nn.Linear(feature_dim, confidence_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(confidence_hidden, 1),
            nn.Sigmoid(),  # 输出[0,1]
        )

        # 自适应融合权重
        self.alpha = nn.Parameter(torch.tensor(1.0))  # Bilinear权重
        self.beta = nn.Parameter(torch.tensor(1.0))   # Feature权重
        self.bias = nn.Parameter(torch.tensor(0.0))   # 偏置项

        # 参数初始化
        self._init_weights()

    def _init_weights(self) -> None:
        """
        保守的参数初始化策略，防止训练初期梯度爆炸。
        """
        # Bilinear投影用极小的Xavier初始化
        nn.init.xavier_normal_(self.u_proj.weight, gain=0.01)
        nn.init.xavier_normal_(self.v_proj.weight, gain=0.01)

        # MLP层用标准Xavier初始化
        for module in [self.score_mlp, self.confidence_mlp]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播。

        参数:
            v1: [B, d]，response A的嵌入
            v2: [B, d]，response B的嵌入

        返回:
            score: [B, 1]，偏好分数（正=A赢，负=B赢）
            confidence: [B, 1]，置信度∈[0,1]
            score_bilinear: [B, 1]，Bilinear分量（用于分析）
        """
        # 可选：输入归一化（强烈建议）
        if self.normalize_inputs:
            v1 = F.normalize(v1, p=2, dim=-1)
            v2 = F.normalize(v2, p=2, dim=-1)

        # 1. Bilinear交互分数
        h1 = self.u_proj(v1)  # [B, low_rank]
        h2 = self.v_proj(v2)  # [B, low_rank]
        score_bilinear = (h1 * h2).sum(dim=-1, keepdim=True) * self.bilinear_scale

        # 2. 构造差分特征
        features = build_features(v1, v2)  # [B, 3d]
        features = self.feature_norm(features)

        # 3. Score MLP分数
        score_feat = self.score_mlp(features)  # [B, 1]

        # 4. 融合最终分数
        score = self.alpha * score_bilinear + self.beta * score_feat + self.bias

        # 5. Confidence预测
        confidence = self.confidence_mlp(features)  # [B, 1]

        return score, confidence, score_bilinear


def predict_with_threshold(
    score: torch.Tensor,
    confidence: torch.Tensor,
    threshold: float = 0.6
) -> torch.Tensor:
    """
    基于置信度阈值的三分类推理。

    推理逻辑：
    - confidence < threshold → 平局（label=2）
    - confidence ≥ threshold → 根据score符号判断A/B赢

    参数:
        score: [B, 1] or [B]，偏好分数
        confidence: [B, 1] or [B]，置信度
        threshold: 置信度阈值（默认0.6）

    返回:
        pred: [B]，预测标签（0=A赢，1=B赢，2=平局）
    """
    score = score.squeeze()
    confidence = confidence.squeeze()

    # 低置信度 → 平局
    is_tie = (confidence < threshold)

    # 高置信度 → 根据score判断
    # score > 0 → A赢(0), score <= 0 → B赢(1)
    winner = (score <= 0).long()

    # 合并
    pred = torch.where(is_tie, torch.full_like(winner, 2), winner)

    return pred
