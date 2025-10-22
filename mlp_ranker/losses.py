"""
损失函数集合。

包含：
1) 旧版：BinaryRankingLoss / FocalBinaryRankingLoss（分数+置信度）
2) 新版：TwoHeadLoss（先判平局，再判胜负的双头）
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryRankingLoss(nn.Module):
    """
    二分类排序损失 + 不确定性正则化。

    损失组成：
    ℒ = ℒ_ranking + λ₁·ℒ_tie_confidence + λ₂·ℒ_tie_score

    其中：
    - ℒ_ranking: 非平局样本的加权二分类损失
    - ℒ_tie_confidence: 平局样本的置信度正则（鼓励低confidence）
    - ℒ_tie_score: 平局样本的分数正则（鼓励|score|接近0）
    """

    def __init__(
        self,
        tie_confidence_weight: float = 1.0,
        tie_score_weight: float = 0.5,
        confidence_weighting: bool = True,
        min_confidence_weight: float = 0.1,
    ) -> None:
        """
        参数:
            tie_confidence_weight: 平局置信度正则权重（λ₁）
            tie_score_weight: 平局分数正则权重（λ₂）
            confidence_weighting: 是否用置信度加权非平局损失
            min_confidence_weight: 置信度权重下限（避免完全忽略低置信样本）
        """
        super().__init__()
        self.tie_confidence_weight = tie_confidence_weight
        self.tie_score_weight = tie_score_weight
        self.confidence_weighting = confidence_weighting
        self.min_confidence_weight = min_confidence_weight

    def forward(
        self,
        score: torch.Tensor,
        confidence: torch.Tensor,
        label: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        计算损失。

        参数:
            score: [B, 1] or [B]，偏好分数
            confidence: [B, 1] or [B]，置信度 ∈ [0,1]
            label: [B]，真实标签（0=A赢，1=B赢，2=平局）

        返回:
            loss: 标量总损失
            metrics: 损失组件字典（用于日志）
        """
        score = score.squeeze()
        confidence = confidence.squeeze()

        device = score.device
        metrics = {}

        # ========== 1. 非平局样本：Pairwise Ranking Loss ==========
        non_tie_mask = (label != 2)
        ranking_loss = torch.tensor(0.0, device=device)

        if non_tie_mask.any():
            # 将0/1标签转为±1符号
            # label=0 (A赢) → y=+1 (score应该>0)
            # label=1 (B赢) → y=-1 (score应该<0)
            y_sign = torch.where(label[non_tie_mask] == 0,
                                torch.ones(1, device=device),
                                -torch.ones(1, device=device))

            s = score[non_tie_mask].squeeze()

            # Pairwise Ranking Loss (Hinge Loss with margin)
            # 目标：y*s > margin
            margin = 1.0
            ranking_loss = torch.relu(margin - y_sign * s).mean()

            metrics['ranking_loss'] = ranking_loss.item()
            metrics['non_tie_confidence_mean'] = confidence[non_tie_mask].mean().item() if non_tie_mask.any() else 0.0
        else:
            metrics['ranking_loss'] = 0.0
            metrics['non_tie_confidence_mean'] = 0.0

        # ========== 2. 置信度Hinge Loss（硬边界约束） ==========
        conf_hinge_loss = torch.tensor(0.0, device=device)

        # 非平局样本：confidence应该 > 0.75（上边界）
        if non_tie_mask.any():
            conf_pos = confidence[non_tie_mask].squeeze()
            upper_threshold = 0.75
            # Hinge: 如果conf < 0.75，惩罚 (0.75 - conf)
            loss_pos = torch.relu(upper_threshold - conf_pos).mean()

            conf_hinge_loss = conf_hinge_loss + 5.0 * loss_pos  # 强权重

            metrics['non_tie_confidence_mean'] = conf_pos.mean().item()
        else:
            metrics['non_tie_confidence_mean'] = 0.0

        # 平局样本：confidence应该 < 0.35（下边界）
        if (label == 2).any():
            conf_neg = confidence[label == 2].squeeze()
            lower_threshold = 0.35
            # Hinge: 如果conf > 0.35，惩罚 (conf - 0.35)
            loss_neg = torch.relu(conf_neg - lower_threshold).mean()

            conf_hinge_loss = conf_hinge_loss + 5.0 * loss_neg  # 强权重

            metrics['tie_confidence_loss'] = loss_neg.item()
            metrics['tie_confidence_mean'] = conf_neg.mean().item()
        else:
            metrics['tie_confidence_loss'] = 0.0
            metrics['tie_confidence_mean'] = 0.0

        # 额外：Margin违反惩罚（确保conf_neg < conf_pos - 0.4）
        if non_tie_mask.any() and (label == 2).any():
            margin = 0.4
            conf_pos_mean = confidence[non_tie_mask].mean()
            conf_neg_mean = confidence[label == 2].mean()
            margin_violation = torch.relu(conf_neg_mean - conf_pos_mean + margin)
            conf_hinge_loss = conf_hinge_loss + 10.0 * margin_violation  # 极强权重

            metrics['margin_violation'] = margin_violation.item()
        else:
            metrics['margin_violation'] = 0.0

        # ========== 3. 平局样本：分数正则化 ==========
        tie_score_loss = torch.tensor(0.0, device=device)

        if (label == 2).any():
            s_tie = score[label == 2]

            # 鼓励分数接近0：平局意味着A和B难分伯仲
            tie_score_loss = s_tie.pow(2).mean()

            metrics['tie_score_loss'] = tie_score_loss.item()
            metrics['tie_score_abs_mean'] = s_tie.abs().mean().item()
        else:
            metrics['tie_score_loss'] = 0.0
            metrics['tie_score_abs_mean'] = 0.0

        # ========== 4. 总损失 ==========
        total_loss = (
            ranking_loss
            + self.tie_confidence_weight * conf_hinge_loss  # 使用Hinge Loss
            + self.tie_score_weight * tie_score_loss
        )

        metrics['total_loss'] = total_loss.item()

        return total_loss, metrics


class TwoHeadLoss(nn.Module):
    """
    双头损失：
    - tie头：二分类（tie vs non-tie）BCEWithLogitsLoss
    - winner头：仅在非平局样本上进行A/B二分类CrossEntropyLoss

    总损失：L = λ_tie * L_tie + λ_win * L_win

    可选：winner类不均衡时的类别权重（weights长度2，顺序为[A,B]）。
    """

    def __init__(
        self,
        tie_weight: float = 1.0,
        win_weight: float = 1.0,
        class_weights: torch.Tensor | None = None,
        tie_pos_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.tie_weight = float(tie_weight)
        self.win_weight = float(win_weight)
        # 简化处理：直接保存为属性（已在调用处放置到正确device）。
        self.class_weights = class_weights
        # 平局头BCE正类权重（平局=1）
        self.tie_pos_weight = tie_pos_weight

    def forward(
        self,
        tie_logit: torch.Tensor,
        winner_logits: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """计算双头损失。

        参数:
            tie_logit: [B,1] 平局logit
            winner_logits: [B,2] A/B胜负logits
            label: [B] 0=A赢, 1=B赢, 2=平局
        返回:
            (loss, metrics)
        """
        device = winner_logits.device
        metrics: dict[str, float] = {}

        # 1) tie头（tie=1, non-tie=0）
        tie_target = (label == 2).float().unsqueeze(-1)  # [B,1]
        if self.tie_pos_weight is not None:
            bce = nn.BCEWithLogitsLoss(pos_weight=self.tie_pos_weight)
            tie_loss = bce(tie_logit, tie_target)
        else:
            tie_loss = F.binary_cross_entropy_with_logits(tie_logit, tie_target)
        metrics['tie_loss'] = tie_loss.item()

        # 2) winner头（仅非平局样本）
        non_tie = (label != 2)
        if non_tie.any():
            y_win = label[non_tie].long()  # 0 or 1
            logits_win = winner_logits[non_tie]
            win_loss = F.cross_entropy(logits_win, y_win, weight=self.class_weights)
            metrics['win_loss'] = win_loss.item()
        else:
            win_loss = torch.tensor(0.0, device=device)
            metrics['win_loss'] = 0.0

        total = self.tie_weight * tie_loss + self.win_weight * win_loss
        metrics['total_loss'] = total.item()
        return total, metrics


class FocalBinaryRankingLoss(BinaryRankingLoss):
    """
    Focal Loss变种：对困难样本（预测错误）施加更大惩罚。

    适用场景：
    - 数据存在噪声标注
    - 简单样本过多导致模型过拟合
    """

    def __init__(
        self,
        gamma: float = 2.0,
        tie_confidence_weight: float = 1.0,
        tie_score_weight: float = 0.5,
        confidence_weighting: bool = True,
        min_confidence_weight: float = 0.1,
    ) -> None:
        """
        参数:
            gamma: Focal调制系数（越大越关注困难样本）
            其他参数同父类
        """
        super().__init__(
            tie_confidence_weight=tie_confidence_weight,
            tie_score_weight=tie_score_weight,
            confidence_weighting=confidence_weighting,
            min_confidence_weight=min_confidence_weight,
        )
        self.gamma = gamma

    def forward(
        self,
        score: torch.Tensor,
        confidence: torch.Tensor,
        label: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        前向传播（Focal Loss版本）。
        """
        score = score.squeeze()
        confidence = confidence.squeeze()

        device = score.device
        metrics = {}

        # ========== 1. 非平局样本：Focal二分类损失 + 置信度鼓励 ==========
        non_tie_mask = (label != 2)
        ranking_loss = torch.tensor(0.0, device=device)

        if non_tie_mask.any():
            y_binary = (label[non_tie_mask] == 0).float()
            s = score[non_tie_mask]
            c = confidence[non_tie_mask]

            # 计算BCE
            bce = F.binary_cross_entropy_with_logits(s, y_binary, reduction='none')

            # Focal调制：(1 - p_t)^gamma
            # p_t是模型对正确类别的预测概率
            prob = torch.sigmoid(s)
            p_t = torch.where(y_binary == 1, prob, 1 - prob)
            focal_weight = (1 - p_t).pow(self.gamma)

            # 结合置信度权重
            if self.confidence_weighting:
                conf_weight = self.min_confidence_weight + (1.0 - self.min_confidence_weight) * c
                total_weight = focal_weight * conf_weight
            else:
                total_weight = focal_weight

            ranking_loss = (total_weight * bce).mean()

            # 🔥 关键修复：强烈鼓励非平局样本的高置信度
            confidence_target = torch.ones_like(c)
            confidence_bce = F.binary_cross_entropy(c.clamp(min=1e-7, max=1-1e-7), confidence_target)
            ranking_loss = ranking_loss + 1.0 * confidence_bce

            metrics['ranking_loss'] = ranking_loss.item()
            metrics['non_tie_confidence_mean'] = c.mean().item()
            metrics['focal_weight_mean'] = focal_weight.mean().item()
        else:
            metrics['ranking_loss'] = 0.0
            metrics['non_tie_confidence_mean'] = 0.0
            metrics['focal_weight_mean'] = 0.0

        # ========== 2-3. 平局损失（同父类） ==========
        tie_mask = (label == 2)
        tie_conf_loss = torch.tensor(0.0, device=device)
        tie_score_loss = torch.tensor(0.0, device=device)

        if tie_mask.any():
            c_tie = confidence[tie_mask]
            s_tie = score[tie_mask]

            tie_conf_loss = c_tie.mean()
            tie_score_loss = s_tie.pow(2).mean()

            metrics['tie_confidence_loss'] = tie_conf_loss.item()
            metrics['tie_confidence_mean'] = c_tie.mean().item()
            metrics['tie_score_loss'] = tie_score_loss.item()
            metrics['tie_score_abs_mean'] = s_tie.abs().mean().item()
        else:
            metrics['tie_confidence_loss'] = 0.0
            metrics['tie_confidence_mean'] = 0.0
            metrics['tie_score_loss'] = 0.0
            metrics['tie_score_abs_mean'] = 0.0

        # ========== 4. 总损失 ==========
        total_loss = (
            ranking_loss
            + self.tie_confidence_weight * tie_conf_loss
            + self.tie_score_weight * tie_score_loss
        )

        metrics['total_loss'] = total_loss.item()

        return total_loss, metrics
