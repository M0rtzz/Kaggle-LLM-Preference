"""
双头输出训练脚本：先判平局，再判胜负。

架构要点：
- 模型输出 tie_logit 与 winner_logits
- 训练同时优化两个头（BCE + CE）
- 推理：若 sigmoid(tie_logit) ≥ 阈值 → 平局，否则 winner argmax
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_

# 导入新的模型和损失函数
from models import TwoHeadRanker, predict_two_head


def compute_direction_prior(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    normalize: bool = True,
) -> torch.Tensor | None:
    """基于训练集估计方向先验w = mean(Δ_A) − mean(Δ_B)。

    参数:
        rows: 训练样本（embedding_a, embedding_b, label）
        normalize: 是否在计算前对向量做L2归一化（与模型一致）
    返回:
        单位向量w: [d]；若A/B不足则返回None
    """
    deltas_a: list[torch.Tensor] = []
    deltas_b: list[torch.Tensor] = []
    for a, b, y in rows:
        if normalize:
            a = torch.nn.functional.normalize(a, p=2, dim=0)
            b = torch.nn.functional.normalize(b, p=2, dim=0)
        d = a - b
        if y == 0:
            deltas_a.append(d)
        elif y == 1:
            deltas_b.append(d)
    if not deltas_a or not deltas_b:
        return None
    da = torch.stack(deltas_a, dim=0).mean(dim=0)
    db = torch.stack(deltas_b, dim=0).mean(dim=0)
    w = da - db
    n = torch.norm(w, p=2)
    if n.item() == 0:
        return None
    return w / n
from losses import TwoHeadLoss


def compute_delta_std(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    normalize: bool = True,
) -> torch.Tensor:
    """估计差分向量Δ=v1-v2逐维标准差，用于Tie头白化差分特征。

    参数:
        rows: 训练样本（embedding_a, embedding_b, label）
        normalize: 是否先做L2归一化（与模型口径一致）
    返回:
        std: [d]，按维度的标准差，做最小值截断避免除零
    """
    deltas: list[torch.Tensor] = []
    for a, b, _ in rows:
        if normalize:
            a = torch.nn.functional.normalize(a, p=2, dim=0)
            b = torch.nn.functional.normalize(b, p=2, dim=0)
        deltas.append((a - b).unsqueeze(0))
    if not deltas:
        raise RuntimeError("无样本用于估计Δ标准差")
    D = torch.cat(deltas, dim=0)
    std = D.std(dim=0, unbiased=False).clamp_min(1e-6)
    return std


def _l2_normalize_rows(rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]]) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """对数据行的两个嵌入向量做L2归一化。

    说明：与模型的 `normalize_inputs=True` 一致，便于与诊断脚本口径统一。
    """
    out: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for a, b, y in rows:
        a_n = torch.nn.functional.normalize(a, p=2, dim=0)
        b_n = torch.nn.functional.normalize(b, p=2, dim=0)
        out.append((a_n, b_n, y))
    return out


def compute_topk_dimensions(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    k: int,
    normalize: bool = True,
) -> list[int]:
    """基于单因素ANOVA的维度打分，返回Top-K维度索引。

    方法与 diagnose_embeddings.analyze_per_dimension_variance 对齐：
    - 以差分向量 Δ = v_a - v_b 为分析对象
    - 按标签分组（A赢、B赢、平局），计算每一维的F统计量
    - 排序取Top-K维度

    参数:
        rows: (embedding_a, embedding_b, label) 列表
        k: 选择的Top-K维度
        normalize: 是否在计算前对向量做L2归一化（与模型一致）
    返回:
        维度索引列表（升序无要求）
    """
    if not rows:
        return []

    data = list(rows)
    if normalize:
        data = _l2_normalize_rows(data)

    # 收集差分向量，按标签分组
    deltas_by_label = {0: [], 1: [], 2: []}
    for a, b, y in data:
        deltas_by_label[y].append((a - b).unsqueeze(0))

    # 任一类别缺失也可以做ANOVA（降为两组），但至少两组、且每组≥2
    groups: list[torch.Tensor] = []
    for lbl in [0, 1, 2]:
        if len(deltas_by_label[lbl]) >= 2:
            groups.append(torch.cat(deltas_by_label[lbl], dim=0))  # [n_i, d]

    if len(groups) < 2:
        # 判别信息不足，回退为“全维”
        d = rows[0][0].numel()
        return list(range(min(k, d)))

    # 计算每一维的F统计量（离线实现）
    # F = MS_between / MS_within
    # MS_between = SS_between / (g - 1),  MS_within = SS_within / (N_total - g)
    # SS_between = Σ n_i (mean_i - grand_mean)^2
    # SS_within  = Σ Σ (x - mean_i)^2
    with torch.no_grad():
        # 对齐到同设备/类型以获得更快计算
        device = groups[0].device
        dtype = groups[0].dtype
        means = [g.mean(dim=0) for g in groups]             # [d] x g
        ns = [g.shape[0] for g in groups]
        grand_mean = (sum(m * n for m, n in zip(means, ns)) / float(sum(ns)))

        ss_between = torch.zeros_like(grand_mean)
        for m, n in zip(means, ns):
            ss_between = ss_between + float(n) * (m - grand_mean) ** 2  # [d]
        ss_within_terms = []
        for g, m in zip(groups, means):
            diff = g - m  # [n_i, d]
            ss_within_terms.append((diff * diff).sum(dim=0))
        ss_within = torch.stack(ss_within_terms, dim=0).sum(dim=0)  # [d]

        g = float(len(groups))
        n_total = float(sum(ns))
        ms_between = ss_between / max(g - 1.0, 1.0)
        ms_within = ss_within / max(n_total - g, 1.0)
        # 避免除零
        f_vals = (ms_between / (ms_within + 1e-12)).cpu().numpy()

    # 选择Top-K
    d = f_vals.shape[0]
    k_eff = max(1, min(k, d))
    idx = f_vals.argsort()[::-1][:k_eff].tolist()
    return idx


def slice_rows_by_dims(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    dims: Sequence[int],
) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """将每行(a, b)嵌入裁剪到指定维度集合。

    注意：保持标签不变，返回新列表，保证原数据不被修改。
    """
    if not dims:
        return list(rows)
    dims_t = torch.tensor(dims, dtype=torch.long)
    out: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for a, b, y in rows:
        out.append((a.index_select(0, dims_t), b.index_select(0, dims_t), y))
    return out


def set_seed(seed: int) -> None:
    """设定随机种子，确保训练过程可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EmbeddingDataset(Dataset):
    """封装嵌入CSV的数据集，输出 (embedding_a, embedding_b, label)。"""

    def __init__(self, rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        return self.rows[idx]


@dataclass
class BatchStat:
    """用于聚合批次统计信息。"""

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    # 损失组件统计
    total_ranking_loss: float = 0.0
    total_tie_conf_loss: float = 0.0
    total_tie_score_loss: float = 0.0
    # 双头损失统计
    total_tie_loss: float = 0.0
    total_win_loss: float = 0.0
    # 置信度统计
    total_non_tie_conf: float = 0.0
    total_tie_conf: float = 0.0
    non_tie_count: int = 0
    tie_count: int = 0

    def update(
        self,
        loss: float,
        correct: int,
        batch_size: int,
        metrics: dict[str, float]
    ) -> None:
        """更新统计量。"""
        self.total_loss += loss * batch_size
        self.total_correct += correct
        self.total_samples += batch_size

        # 损失组件
        self.total_ranking_loss += metrics.get('ranking_loss', 0.0) * batch_size
        self.total_tie_conf_loss += metrics.get('tie_confidence_loss', 0.0) * batch_size
        self.total_tie_score_loss += metrics.get('tie_score_loss', 0.0) * batch_size
        self.total_tie_loss += metrics.get('tie_loss', 0.0) * batch_size
        self.total_win_loss += metrics.get('win_loss', 0.0) * batch_size

        # 置信度统计
        if 'non_tie_confidence_mean' in metrics:
            self.total_non_tie_conf += metrics['non_tie_confidence_mean'] * batch_size
            self.non_tie_count += batch_size
        if 'tie_confidence_mean' in metrics:
            self.total_tie_conf += metrics['tie_confidence_mean'] * batch_size
            self.tie_count += batch_size

    def summarize(self) -> dict[str, float]:
        """返回聚合后的指标。"""
        n = max(self.total_samples, 1)
        return {
            'loss': self.total_loss / n,
            'acc': self.total_correct / n,
            'ranking_loss': self.total_ranking_loss / n,
            'tie_conf_loss': self.total_tie_conf_loss / n,
            'tie_score_loss': self.total_tie_score_loss / n,
            'tie_loss': self.total_tie_loss / n,
            'win_loss': self.total_win_loss / n,
            'non_tie_conf': self.total_non_tie_conf / max(self.non_tie_count, 1),
            'tie_conf': self.total_tie_conf / max(self.tie_count, 1),
        }


def read_embedding_csv(path: Path, limit: int | None = None) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """
    从三向量CSV读取数据，返回 (v1, v2, label) 列表。

    预期CSV列：
    - embedding_prompt: prompt向量
    - embedding_a: response_a向量
    - embedding_b: response_b向量

    输入编码策略（正交去投影）：
    - 记 p_hat = e_p / ||e_p||₂（如 ||e_p||≈0 则跳过）
    - v_a = e_a - (e_a·p_hat) p_hat
    - v_b = e_b - (e_b·p_hat) p_hat

    直觉：去除回答在“prompt方向”的分量，弱化公共语境的主导效应，
    保留与prompt正交的差异成分，提升A/B区分度；其余训练流程保持不变。
    """
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'embedding_prompt' not in reader.fieldnames:
            raise ValueError("输入CSV缺少必需列 embedding_prompt/embedding_a/embedding_b（已放弃旧版格式）")
        for i, row in enumerate(reader):
            e_p = torch.tensor(
                list(map(float, row["embedding_prompt"].split())),
                dtype=torch.float32
            )
            e_a = torch.tensor(
                list(map(float, row["embedding_a"].split())),
                dtype=torch.float32
            )
            e_b = torch.tensor(
                list(map(float, row["embedding_b"].split())),
                dtype=torch.float32
            )

            # 正交去投影
            n = torch.norm(e_p, p=2)
            if n.item() > 1e-12:
                p_hat = e_p / n
                v1 = e_a - (torch.dot(e_a, p_hat) * p_hat)
                v2 = e_b - (torch.dot(e_b, p_hat) * p_hat)
            else:
                # 极端情况：prompt接近零向量，退化为原始答案向量
                v1, v2 = e_a, e_b

            label = determine_label(row)
            rows.append((v1, v2, label))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def determine_label(row: dict) -> int:
    """
    根据CSV行中的胜负标记确定三分类标签。

    返回:
        0: A赢
        1: B赢
        2: 平局
    """
    a_flag = int(row["winner_model_a"])
    b_flag = int(row["winner_model_b"])
    tie_flag = int(row["winner_tie"])
    votes = a_flag + b_flag + tie_flag
    if votes != 1:
        raise ValueError(f"无效标签: {row['id']} -> ({a_flag}, {b_flag}, {tie_flag})")
    if a_flag:
        return 0
    if b_flag:
        return 1
    return 2


def split_dataset(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    test_ratio: float,
    seed: int
) -> Tuple[EmbeddingDataset, EmbeddingDataset]:
    """按类别分层划分训练集和验证集。"""
    rng = random.Random(seed)
    buckets: dict[int, list[Tuple[torch.Tensor, torch.Tensor, int]]] = {0: [], 1: [], 2: []}

    for row in rows:
        buckets[row[2]].append(row)

    train_rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    valid_rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []

    for label, items in buckets.items():
        if not items:
            continue
        rng.shuffle(items)
        pivot = int(math.floor(len(items) * (1.0 - test_ratio)))
        if 0 < pivot < len(items):
            train_rows.extend(items[:pivot])
            valid_rows.extend(items[pivot:])
        elif pivot <= 0:
            valid_rows.extend(items)
        else:
            train_rows.extend(items)

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)

    return EmbeddingDataset(train_rows), EmbeddingDataset(valid_rows)


def collate_batch(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将样本打包成批次张量。"""
    a_list, b_list, label_list = zip(*batch)
    v1 = torch.stack(a_list)
    v2 = torch.stack(b_list)
    labels = torch.tensor(label_list, dtype=torch.long)
    return v1, v2, labels


def train_one_epoch(
    model: TwoHeadRanker,
    criterion: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    tie_threshold: float,
    log_interval: int = 20,
    grad_clip: float | None = None,
    random_swap_p: float = 0.0,
    direction_w: torch.Tensor | None = None,
    lambda_dir: float = 0.0,
) -> BatchStat:
    """训练单个epoch。"""
    model.train()
    stat = BatchStat()

    for step, (v1, v2, labels) in enumerate(loader, start=1):
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        # 随机A/B对调增强
        if random_swap_p > 0:
            swap_mask = (torch.rand_like(labels.float()) < random_swap_p)
            if swap_mask.any():
                v1_tmp = v1.clone()
                v1[swap_mask] = v2[swap_mask]
                v2[swap_mask] = v1_tmp[swap_mask]

                # 非平局标签互换
                flip_mask = swap_mask & (labels != 2)
                labels[flip_mask] = 1 - labels[flip_mask]

        optimizer.zero_grad()

        # 前向传播
        tie_logit, win_logits = model(v1, v2)

        # 计算损失
        loss, metrics = criterion(tie_logit, win_logits, labels)

        # 方向先验正则：鼓励 y_sign·(Δ·w) 足够大（线性一致性）
        if direction_w is not None and lambda_dir > 0:
            v1_eff = torch.nn.functional.normalize(v1, p=2, dim=-1) if model.normalize_inputs else v1
            v2_eff = torch.nn.functional.normalize(v2, p=2, dim=-1) if model.normalize_inputs else v2
            delta = (v1_eff - v2_eff)
            # y_sign: A赢=+1, B赢=-1，仅对非平局样本
            non_tie = (labels != 2)
            if non_tie.any():
                y_sign = torch.where(labels[non_tie] == 0,
                                     torch.ones(1, device=device),
                                     -torch.ones(1, device=device))
                s_dir = (delta[non_tie] @ direction_w.to(device)).squeeze()
                margin = 0.5
                dir_loss = torch.relu(margin - y_sign * s_dir).mean()
                loss = loss + lambda_dir * dir_loss
                metrics['dir_loss'] = float(dir_loss.item())

        # 反向传播
        loss.backward()

        if grad_clip and grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        # 计算准确率
        with torch.no_grad():
            pred = predict_two_head(tie_logit, win_logits, tie_threshold)
            correct = (pred == labels).sum().item()
            stat.update(loss.item(), correct, labels.size(0), metrics)

        # 日志输出
        if step % log_interval == 0 or step == 1:
            pred_sample = pred[:3].cpu().tolist()
            label_sample = labels[:3].cpu().tolist()
            tie_prob_sample = torch.sigmoid(tie_logit[:3].squeeze()).cpu().tolist()
            win_logits_sample = win_logits[:3].cpu().tolist()

            print(f"[Epoch {epoch:02d} Step {step:04d}] "
                  f"loss={loss.item():.4f} acc={correct / labels.size(0):.3f}")
            print(f"  样例: pred={pred_sample}, true={label_sample}")
            print(f"  tie_prob={[f'{c:.3f}' for c in (tie_prob_sample if isinstance(tie_prob_sample, list) else [tie_prob_sample])]} ")

    return stat


@torch.no_grad()
def evaluate(
    model: TwoHeadRanker,
    criterion: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    tie_threshold: float,
    symmetrize: bool = False,
) -> BatchStat:
    """在验证集上评估。"""
    model.eval()
    stat = BatchStat()

    # 混淆矩阵：3×3（0=A赢，1=B赢，2=平局）
    confusion = torch.zeros(3, 3, dtype=torch.long, device=device)
    n_true_tie = 0
    n_pred_tie = 0

    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        # 前向传播（可选A/B对调集成）
        tie_logit, win_logits = model(v1, v2)
        if symmetrize:
            tie_logit_ba, win_logits_ba = model(v2, v1)
            # 平局头对称性：直接对logit取均值
            tie_logit = (tie_logit + tie_logit_ba) / 2.0
            # 胜负头对称性：BA方向需要交换[A,B]列再平均
            win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
            win_logits = (win_logits + win_logits_ba_swapped) / 2.0

        # 计算损失
        loss, metrics = criterion(tie_logit, win_logits, labels)

        # 预测
        pred = predict_two_head(tie_logit, win_logits, tie_threshold)

        # 统计
        stat.update(loss.item(), (pred == labels).sum().item(), labels.size(0), metrics)

        # 混淆矩阵
        for t, p in zip(labels, pred):
            confusion[t.long(), p.long()] += 1
        n_true_tie += int((labels == 2).sum().item())
        n_pred_tie += int((pred == 2).sum().item())

    # 输出评估结果
    summary = stat.summarize()
    print(f"\n[Eval  {epoch:02d}] loss={summary['loss']:.4f} acc={summary['acc']:.3f}")
    # 打印关键损失组件（如有）
    if 'tie_loss' in summary or 'win_loss' in summary:
        t = summary.get('tie_loss', float('nan'))
        w = summary.get('win_loss', float('nan'))
        print(f"  组件损失: tie={t:.4f}, win={w:.4f}")

    # 混淆矩阵
    print("  混淆矩阵(行=真实,列=预测):")
    confusion_cpu = confusion.cpu()
    print(confusion_cpu.numpy())

    # 各类别召回率
    recalls = confusion_cpu.diag().float() / confusion_cpu.sum(dim=1).clamp_min(1).float()
    print(f"  类别召回: A赢={recalls[0]:.3f}, B赢={recalls[1]:.3f}, 平局={recalls[2]:.3f}")
    total_n = int(confusion.sum().item())
    print(f"  平局占比: true={n_true_tie/max(total_n,1):.3f}, pred={n_pred_tie/max(total_n,1):.3f}")

    return stat


def _auc_rank_based(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """无依赖计算ROC-AUC（仅非平局样本）。"""
    s = scores.detach().cpu().numpy().astype(float)
    y = labels.detach().cpu().numpy().astype(int)
    mask = (y != 2)
    s = s[mask]
    y = (y[mask] == 0).astype(int)  # A赢为正类
    if s.size == 0 or y.sum() == 0 or (1 - y).sum() == 0:
        return float('nan')
    import numpy as np  # 局部导入以保持文件顶部整洁
    ranks = s.argsort().argsort().astype(float) + 1.0
    n_pos = y.sum()
    n_neg = (1 - y).sum()
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _auc_binary_rank(scores: torch.Tensor, y_binary: torch.Tensor) -> float:
    """基于秩的二分类ROC-AUC计算（y_binary∈{0,1}）。"""
    s = scores.detach().cpu().numpy().astype(float)
    y = y_binary.detach().cpu().numpy().astype(int)
    if s.size == 0:
        return float('nan')
    import numpy as np  # 局部导入
    n_pos = y.sum()
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = s.argsort().argsort().astype(float) + 1.0
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def run_training(args: argparse.Namespace) -> None:
    """主训练入口。"""
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(args.seed)

    # 读取数据
    csv_path = Path(args.input).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {csv_path}")

    limit = args.toy_samples if args.toy_samples else None
    rows = read_embedding_csv(csv_path, limit=limit)
    if not rows:
        raise RuntimeError("输入数据为空，无法训练。")

    # 统计标签分布
    label_counts = [0, 0, 0]
    for _, _, label in rows:
        label_counts[label] += 1

    dim = rows[0][0].numel()
    print(f"加载样本 {len(rows)} 条，嵌入维度 {dim}。使用设备: {device}")
    print(f"标签计数: A赢={label_counts[0]}, B赢={label_counts[1]}, 平局={label_counts[2]}")

    # 划分数据集
    train_set, valid_set = split_dataset(rows, args.test_ratio, seed=args.seed)

    # Top-K特征选择（在训练集上拟合，避免信息泄露）
    topk_dims: list[int] | None = None
    if args.use_topk_features and args.top_k > 0:
        topk_dims = compute_topk_dimensions(train_set.rows, k=args.top_k, normalize=args.normalize)
        if topk_dims:
            print(f"\nTop-K特征识别: 选出 {len(topk_dims)} 个判别力最强的维度")
            # 注意：启用增强特征时，不裁剪数据维度，而是将topk_dims传给模型
            # 模型会在这些维度上提取聚合统计特征（均值/方差/能量等）
            if not getattr(args, 'use_enhanced_tie_features', True):
                # 旧版行为：裁剪数据到Top-K维度
                old_dim = dim
                train_set.rows = slice_rows_by_dims(train_set.rows, topk_dims)
                valid_set.rows = slice_rows_by_dims(valid_set.rows, topk_dims)
                dim = len(topk_dims)
                print(f"  → 裁剪数据维度: {old_dim} → {dim}")
                topk_dims = None  # 裁剪后topk_dims失去意义
            else:
                print(f"  → 保留完整维度 {dim}，Top-K维度索引传给模型用于特征聚合")
        else:
            print("\nTop-K特征选择失败或数据不足，回退为全维训练。")

    # 基于训练集估计方向先验w（在可能的Top-K裁剪之后）
    direction_w: torch.Tensor | None = None
    if args.use_direction_prior:
        direction_w = compute_direction_prior(train_set.rows, normalize=args.normalize)
        if direction_w is not None:
            print("\n方向先验 w 已估计：")
            print(f"  ‖w‖2 = {torch.norm(direction_w).item():.4f}")
        else:
            print("\n方向先验 w 估计失败（A/B类别样本不足或零向量）")
    # 训练集Loader（可选过采样平局样本）
    sampler = None
    if getattr(args, 'oversample_tie', False):
        from torch.utils.data import WeightedRandomSampler
        labels_arr = torch.tensor([y for _, _, y in train_set.rows], dtype=torch.long)
        tie_count = int((labels_arr == 2).sum().item())
        non_tie_count = len(train_set.rows) - tie_count
        if tie_count > 0 and non_tie_count > 0:
            target = args.oversample_tie_ratio
            w_non = 1.0
            w_tie = (target * non_tie_count) / max((1.0 - target) * tie_count, 1e-8)
            weights = torch.tensor([w_tie if y == 2 else w_non for y in labels_arr], dtype=torch.float)
            sampler = WeightedRandomSampler(weights, num_samples=len(train_set.rows), replacement=True)
            print(f"启用Tie过采样: target_ratio={target:.2f}, w_tie={w_tie:.3f}, w_non={w_non:.3f}")
        else:
            print("Tie过采样开启但类别计数不足，回退为普通采样。")
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0,
        collate_fn=collate_batch,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch
    )

    # 创建模型（双头V2增强版）
    # 估计Δ标准差（用于白化特征）
    delta_std = compute_delta_std(train_set.rows, normalize=args.normalize)

    # V2增强特征开关（默认启用）
    use_enhanced = getattr(args, 'use_enhanced_tie_features', True)

    model = TwoHeadRanker(
        d=dim,
        low_rank=args.low_rank,
        mlp_hidden=args.mlp_hidden,
        normalize_inputs=args.normalize,
        dropout=args.dropout,
        # V2增强特征参数
        use_enhanced_tie_features=use_enhanced,
        direction_w=direction_w if use_enhanced else None,
        topk_dims=topk_dims if use_enhanced else None,
        tie_delta_std=delta_std,
        # 旧版兼容参数（use_enhanced=False时生效）
        use_tie_sim_features=args.use_tie_sim_features,
        use_tie_whitened_diff=args.use_tie_whitened_diff,
        tie_small_threshold=args.tie_small_threshold,
    ).to(device)

    if use_enhanced:
        print("\n✅ 使用增强型平局判定特征（V2）")
        feat_count = 3 + 6 + 8  # 基础特征
        if direction_w is not None:
            print(f"  - 方向一致性特征: +3维")
            feat_count += 3
        if topk_dims is not None:
            print(f"  - Top-K聚合特征: +6维 (基于 {len(topk_dims)} 个判别维度)")
            feat_count += 6
        if delta_std is not None:
            print(f"  - 白化增强特征: +12维")
            feat_count += 12
        print(f"  总计: ~{feat_count} 维增强特征 (vs 旧版3-7维)")
        print(f"  Tie头容量: mlp_hidden={args.mlp_hidden} (vs 旧版{args.mlp_hidden//2})")
    else:
        print("\n⚠️  使用旧版平局判定特征（兼容模式）")

    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # winner类权重（可选）：在训练集上按A/B非平局计数构建
    class_weights = None
    if args.class_weighted:
        a_count = sum(1 for _, _, y in train_set.rows if y == 0)
        b_count = sum(1 for _, _, y in train_set.rows if y == 1)
        if a_count > 0 and b_count > 0:
            total = a_count + b_count
            # 反频率权重
            w_a = total / (2.0 * a_count)
            w_b = total / (2.0 * b_count)
            class_weights = torch.tensor([w_a, w_b], dtype=torch.float32, device=device)
            print(f"使用类别权重: A={w_a:.3f}, B={w_b:.3f}")
        else:
            print("类别权重启用但A/B非平局样本不足，忽略。")

    # 平局pos_weight：缺省按 non_tie/tie 自动计算
    tie_pos_weight = None
    if getattr(args, 'tie_pos_weight', None) is not None and args.tie_pos_weight > 0:
        tie_pos_weight = torch.tensor([args.tie_pos_weight], dtype=torch.float32, device=device)
        print(f"使用指定tie_pos_weight: {args.tie_pos_weight:.3f}")
    else:
        tie_count_tr = sum(1 for _, _, y in train_set.rows if y == 2)
        non_tie_count_tr = len(train_set.rows) - tie_count_tr
        if tie_count_tr > 0 and non_tie_count_tr > 0:
            pos_w = non_tie_count_tr / float(tie_count_tr)
            tie_pos_weight = torch.tensor([pos_w], dtype=torch.float32, device=device)
            print(f"自动计算tie_pos_weight: {pos_w:.3f} (non_tie/tie)")

    # 创建损失函数（双头）
    criterion = TwoHeadLoss(
        tie_weight=args.tie_weight,
        win_weight=args.win_weight,
        class_weights=class_weights,
        tie_pos_weight=tie_pos_weight,
    )

    # 动态权重管理
    adaptive_tie_weight = getattr(args, 'adaptive_tie_weight', False)
    initial_tie_weight = args.tie_weight
    current_tie_weight = initial_tie_weight

    # 预热策略参数
    tie_warmup_epochs = getattr(args, 'tie_warmup_epochs', 0)
    if tie_warmup_epochs > 0:
        print(f"\n🔥 启用Tie头预热策略: 前 {tie_warmup_epochs} 个epoch仅训练tie头（winner_weight=0）")

    # 创建优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # 学习率调度器
    scheduler = None
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=args.scheduler_patience,
            verbose=True
        )

    # 训练循环
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        # 预热策略：前N个epoch只训练tie头
        if epoch <= tie_warmup_epochs:
            criterion.tie_weight = current_tie_weight
            criterion.win_weight = 0.0
            print(f"  [预热模式] 仅优化tie头: tie_weight={current_tie_weight:.1f}, win_weight=0.0")
        else:
            criterion.tie_weight = current_tie_weight
            criterion.win_weight = args.win_weight
            if epoch == tie_warmup_epochs + 1:
                print(f"  [正常模式] 恢复联合训练: tie_weight={current_tie_weight:.1f}, win_weight={args.win_weight:.1f}")

        # 训练
        train_stat = train_one_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            tie_threshold=args.tie_threshold,
            log_interval=args.log_interval,
            grad_clip=args.grad_clip,
            random_swap_p=args.random_swap_p,
            direction_w=direction_w.to(device) if direction_w is not None else None,
            lambda_dir=args.lambda_dir,
        )

        train_summary = train_stat.summarize()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n[Train {epoch:02d}] "
              f"loss={train_summary['loss']:.4f} "
              f"acc={train_summary['acc']:.3f} "
              f"lr={current_lr:.2e}")
        if 'tie_loss' in train_summary or 'win_loss' in train_summary:
            print(f"  组件损失: tie={train_summary.get('tie_loss', float('nan')):.4f}, "
                  f"win={train_summary.get('win_loss', float('nan')):.4f}")

        # 评估
        eval_stat = evaluate(
            model=model,
            criterion=criterion,
            loader=valid_loader,
            device=device,
            epoch=epoch,
            tie_threshold=args.tie_threshold,
            symmetrize=args.symmetrize_eval,
        )

        eval_summary = eval_stat.summarize()

        # 计算AUC
        # - 非平局AUC：winner头 logit差的线性可分性
        # - 平局判定AUC：tie头 logit 对“是否平局”的判别
        model.eval()
        all_scores = []  # winner差
        all_labels = []
        all_tie_scores = []  # tie logits
        all_tie_labels = []  # 0/1（二分类：1=平局）
        with torch.no_grad():
            for v1, v2, labels in valid_loader:
                v1 = v1.to(device)
                v2 = v2.to(device)
                tie_logit, win_logits = model(v1, v2)
                if args.symmetrize_eval:
                    tie_logit_ba, win_logits_ba = model(v2, v1)
                    tie_logit = (tie_logit + tie_logit_ba) / 2.0
                    win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
                    win_logits = (win_logits + win_logits_ba_swapped) / 2.0
                # 用winner头的logit差作为判别分数计算AUC
                score = (win_logits[:, 0] - win_logits[:, 1]).unsqueeze(-1)
                all_scores.append(score.squeeze())
                all_labels.append(labels.to(device))
                # 收集平局AUC需要的logit与标签
                all_tie_scores.append(tie_logit.squeeze())
                all_tie_labels.append((labels == 2).long())
        all_scores_t = torch.cat(all_scores, dim=0)
        all_labels_t = torch.cat(all_labels, dim=0)
        auc = _auc_rank_based(all_scores_t, all_labels_t)
        all_tie_scores_t = torch.cat(all_tie_scores, dim=0)
        all_tie_labels_t = torch.cat(all_tie_labels, dim=0)
        tie_auc = _auc_binary_rank(all_tie_scores_t, all_tie_labels_t)
        print(f"  非平局AUC: {auc:.3f}")
        print(f"  平局判定AUC: {tie_auc:.3f}")

        # 动态tie_weight调整（基于tie_auc）
        if adaptive_tie_weight and epoch > tie_warmup_epochs:
            auc_threshold = getattr(args, 'adaptive_tie_auc_threshold', 0.65)
            boost_factor = getattr(args, 'adaptive_tie_boost_factor', 1.5)
            max_tie_weight = getattr(args, 'adaptive_tie_max_weight', 5.0)

            if tie_auc < auc_threshold and current_tie_weight < max_tie_weight:
                old_weight = current_tie_weight
                current_tie_weight = min(current_tie_weight * boost_factor, max_tie_weight)
                print(f"  ⚡ 动态调整: tie_auc={tie_auc:.3f} < {auc_threshold:.2f}")
                print(f"    → tie_weight: {old_weight:.2f} → {current_tie_weight:.2f} (boost={boost_factor:.1f}x)")

        # 阈值策略：acc/macro-F1/二元F1网格 + 占比对齐建议 + 可选自动采用 + 占比限幅
        if args.tune_threshold or args.auto_tie_threshold != 'none' or args.print_threshold_suggestion:
            import numpy as np
            th_grid = np.arange(args.tie_th_grid_min, args.tie_th_grid_max + 1e-9, args.tie_th_grid_step).tolist()
            best_th_acc = args.tie_threshold
            best_acc_eval = -1.0
            best_th_macro = args.tie_threshold
            best_macro = -1.0
            best_th_bin_f1 = args.tie_threshold
            best_bin_f1 = -1.0

            def macro_f1_from_confusion(cf: torch.Tensor) -> float:
                cf = cf.float()
                f1s = []
                for c in range(3):
                    tp = cf[c, c]
                    fp = cf[:, c].sum() - tp
                    fn = cf[c, :].sum() - tp
                    prec = tp / (tp + fp + 1e-8)
                    rec = tp / (tp + fn + 1e-8)
                    f1 = 2 * prec * rec / (prec + rec + 1e-8)
                    f1s.append(f1)
                return float(torch.stack(f1s).mean().item())

            def _binary_f1(tp, fp, fn):
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                return 2 * prec * rec / (prec + rec + 1e-8)

            for th in th_grid:
                acc_val_sum = 0.0
                n_total = 0
                confusion = torch.zeros(3, 3, dtype=torch.long)
                # 二元(Tie vs Non-Tie)统计
                tp_tie = 0.0
                fp_tie = 0.0
                fn_tie = 0.0
                n_pred_tie_grid = 0
                for v1, v2, labels in valid_loader:
                    v1 = v1.to(device)
                    v2 = v2.to(device)
                    tie_logit, win_logits = model(v1, v2)
                    if args.symmetrize_eval:
                        tie_logit_ba, win_logits_ba = model(v2, v1)
                        tie_logit = (tie_logit + tie_logit_ba) / 2.0
                        win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
                        win_logits = (win_logits + win_logits_ba_swapped) / 2.0
                    pred = predict_two_head(tie_logit, win_logits, tie_threshold=th)
                    acc_val_sum += (pred.cpu() == labels.cpu()).float().sum().item()
                    n_total += labels.size(0)
                    for t, p in zip(labels, pred):
                        confusion[t.long(), p.long()] += 1
                    # 二元T/N统计
                    y_tie = (labels == 2)
                    p_tie = (pred == 2)
                    n_pred_tie_grid += int(p_tie.sum().item())
                    tp_tie += float((y_tie & p_tie).sum().item())
                    fp_tie += float((~y_tie & p_tie).sum().item())
                    fn_tie += float((y_tie & (~p_tie)).sum().item())
                acc_val = acc_val_sum / max(n_total, 1)
                macro_f1 = macro_f1_from_confusion(confusion)
                bin_f1 = _binary_f1(tp_tie, fp_tie, fn_tie)
                if acc_val > best_acc_eval:
                    best_acc_eval = acc_val
                    best_th_acc = th
                if macro_f1 > best_macro:
                    best_macro = macro_f1
                    best_th_macro = th
                if bin_f1 > best_bin_f1:
                    best_bin_f1 = bin_f1
                    best_th_bin_f1 = th
            if args.tune_threshold:
                print(f"  阈值建议(acc最大): th={best_th_acc:.2f}, val acc={best_acc_eval:.3f}")
                print(f"  阈值建议(macro-F1最大): th={best_th_macro:.2f}, macro-F1={best_macro:.3f}")
                print(f"  阈值建议(二元F1最大): th={best_th_bin_f1:.2f}, bin-F1={best_bin_f1:.3f}")

            # 占比对齐阈值：按tie_prob分位数与真实平局占比对齐
            all_probs = []
            all_labels_bin = []
            with torch.no_grad():
                for v1, v2, labels in valid_loader:
                    v1 = v1.to(device)
                    v2 = v2.to(device)
                    tie_logit, _ = model(v1, v2)
                    if args.symmetrize_eval:
                        tie_logit_ba, _ = model(v2, v1)
                        tie_logit = (tie_logit + tie_logit_ba) / 2.0
                    probs = torch.sigmoid(tie_logit.squeeze()).detach().cpu()
                    all_probs.append(probs)
                    all_labels_bin.append((labels == 2).long())
            probs_all = torch.cat(all_probs, dim=0)
            ybin_all = torch.cat(all_labels_bin, dim=0)
            true_rate = float(ybin_all.float().mean().item())
            nprob = probs_all.numel()
            if nprob > 0:
                k = int(round(true_rate * nprob))
                sorted_probs, _ = torch.sort(probs_all, descending=True)
                if 0 < k < nprob:
                    th_rate = float(sorted_probs[k - 1].item())
                elif k == 0:
                    th_rate = 1.0
                else:
                    th_rate = 0.0
                print(f"  阈值建议(占比对齐): th={th_rate:.3f} (true tie rate={true_rate:.3f})")

                # 自动采用策略（带占比限幅）
                chosen = None
                if args.auto_tie_threshold == 'rate':
                    chosen = th_rate
                    print(f"  => 采用占比对齐阈值: {chosen:.3f}")
                elif args.auto_tie_threshold == 'acc':
                    chosen = best_th_acc
                    print(f"  => 采用acc最大阈值: {chosen:.3f}")
                elif args.auto_tie_threshold == 'macro_f1':
                    chosen = best_th_macro
                    print(f"  => 采用macro-F1最大阈值: {chosen:.3f}")
                elif args.auto_tie_threshold == 'binary_f1':
                    chosen = best_th_bin_f1
                    print(f"  => 采用二元F1最大阈值: {chosen:.3f}")

                # 若采用的是acc/macro/bin方案，进行占比限幅校正
                if chosen is not None and args.auto_tie_threshold != 'rate':
                    # 计算采用该阈值下的预测平局占比
                    pred_tie_total = 0
                    n_total = 0
                    for v1, v2, labels in valid_loader:
                        v1 = v1.to(device); v2 = v2.to(device)
                        tie_logit, win_logits = model(v1, v2)
                        if args.symmetrize_eval:
                            tie_logit_ba, win_logits_ba = model(v2, v1)
                            tie_logit = (tie_logit + tie_logit_ba) / 2.0
                            win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
                            win_logits = (win_logits + win_logits_ba_swapped) / 2.0
                        pred = predict_two_head(tie_logit, win_logits, tie_threshold=chosen)
                        pred_tie_total += int((pred == 2).sum().item())
                        n_total += labels.size(0)
                    pred_rate = pred_tie_total / max(n_total, 1)
                    if abs(pred_rate - true_rate) > args.tie_rate_tolerance:
                        print(f"  => 占比限幅触发: 预测平局占比={pred_rate:.3f} 偏离真实={true_rate:.3f} 超过容忍{args.tie_rate_tolerance:.3f}，改用占比对齐阈值 {th_rate:.3f}")
                        chosen = th_rate
                if chosen is not None:
                    args.tie_threshold = chosen

        # 学习率调度
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(eval_summary['loss'])
            else:
                scheduler.step()

        # 保存最佳模型（可选按AUC或Acc）
        metric_value = auc if args.early_stop_metric == 'auc' else eval_summary['acc']
        if metric_value > best_acc:
            best_acc = metric_value
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "epoch": epoch,
                    "dim": dim,
                    "best_metric": best_acc,
                },
                args.output,
            )
            print(f"  => 最佳{args.early_stop_metric}提升到 {best_acc:.3f}，保存模型到 {args.output}")

    print(f"\n{'='*60}")
    print(f"训练完成！最佳验证{args.early_stop_metric}: {best_acc:.3f}")
    print(f"{'='*60}\n")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    default_input = project_root / "dataset" / "train_embeddings.csv"
    default_output = script_dir / "light_ranker.pt"

    parser = argparse.ArgumentParser(description="训练双头排序模型（平局→胜负）")

    # 数据参数
    parser.add_argument("--input", type=str, default=str(default_input), help="嵌入CSV路径")
    parser.add_argument("--output", type=str, default=str(default_output), help="模型保存路径")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="验证集占比")
    parser.add_argument("--toy-samples", type=int, default=0, help="Toy模式样本数（0=完整数据）")
    parser.add_argument("--top-k", type=int, default=512, help="按ANOVA选择的Top-K特征维度数")

    # 训练参数
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--lr", type=float, default=5e-4, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="权重衰减")
    parser.add_argument("--grad-clip", type=float, default=0.5, help="梯度裁剪阈值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default=None, help="训练设备")

    # 模型参数
    parser.add_argument("--low-rank", type=int, default=128, help="Bilinear低秩维度")
    parser.add_argument("--mlp-hidden", type=int, default=256, help="MLP隐层宽度（winner头使用该宽度，tie头用其一半）")
    parser.add_argument("--normalize", action="store_true", help="对输入嵌入做L2归一化（强烈推荐）")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout比例")

    # 方向先验
    parser.add_argument("--use-direction-prior", action="store_true", help="使用训练集估计的方向先验w进行正则化")
    parser.add_argument("--lambda-dir", type=float, default=0.05, help="方向一致性正则权重")

    # 损失函数参数（双头）
    parser.add_argument("--tie-weight", type=float, default=2.0, help="tie头损失权重λ_tie（V2默认2.0，旧版1.0）")
    parser.add_argument("--win-weight", type=float, default=1.0, help="winner头损失权重λ_win")
    parser.add_argument("--class-weighted", action="store_true", help="winner头对A/B使用类权重（按训练集反频率）")
    parser.add_argument("--tie-pos-weight", type=float, default=None, help="平局BCE正类权重（平局=1）；缺省按non_tie/tie自动计算")

    # V2训练策略（增强tie头学习）
    parser.add_argument("--adaptive-tie-weight", action="store_true", help="启用动态tie_weight调整（当tie_auc低时自动增大权重）")
    parser.add_argument("--adaptive-tie-auc-threshold", type=float, default=0.65, help="动态调整触发阈值（tie_auc < 此值时增大权重）")
    parser.add_argument("--adaptive-tie-boost-factor", type=float, default=1.5, help="动态调整倍率（每次乘以此因子）")
    parser.add_argument("--adaptive-tie-max-weight", type=float, default=5.0, help="tie_weight的最大值上限")
    parser.add_argument("--tie-warmup-epochs", type=int, default=0, help="Tie头预热轮数（前N个epoch仅训练tie头，winner_weight=0）")

    # 推理参数
    parser.add_argument("--tie-threshold", type=float, default=0.6, help="平局判定的概率阈值（sigmoid(tie_logit) ≥ 阈值 → 平局）")
    parser.add_argument("--symmetrize-eval", action="store_true", help="验证时进行A/B对调集成以提升稳健性")
    parser.add_argument("--tune-threshold", action="store_true", help="在验证集上网格搜索最佳tie阈值")
    parser.add_argument("--tie-th-grid-min", type=float, default=0.2, help="阈值网格下界")
    parser.add_argument("--tie-th-grid-max", type=float, default=0.9, help="阈值网格上界")
    parser.add_argument("--tie-th-grid-step", type=float, default=0.02, help="阈值网格步长")
    parser.add_argument("--auto-tie-threshold", type=str, default='none', choices=['none','rate','acc','macro_f1','binary_f1'], help="自动阈值策略：占比对齐/acc最大/macro-F1最大/二元F1最大")
    parser.add_argument("--print-threshold-suggestion", action="store_true", help="打印阈值建议（当auto=none时仅打印不采用）")
    parser.add_argument("--tie-rate-tolerance", type=float, default=0.08, help="当auto采用acc/macro/bin方案时，预测平局占比与真实占比的最大允许偏差（超出则回退占比对齐）")

    # 数据增强
    parser.add_argument("--random-swap-p", type=float, default=0.5, help="训练时A/B随机对调概率")
    parser.add_argument("--oversample-tie", action="store_true", help="训练时对平局样本过采样（仅影响采样分布）")
    parser.add_argument("--oversample-tie-ratio", type=float, default=0.45, help="过采样目标平局占比（0-0.9）")

    # 学习率调度
    parser.add_argument("--lr-scheduler", type=str, default="cosine", choices=["none", "cosine", "plateau"], help="学习率调度策略")
    parser.add_argument("--scheduler-patience", type=int, default=2, help="Plateau调度器耐心轮数")

    # 早停指标
    parser.add_argument("--early-stop-metric", type=str, default="acc", choices=["acc", "auc"], help="保存最佳模型使用的指标")

    # 便捷关闭开关（默认开启时可关闭）
    parser.add_argument("--no-normalize", dest="normalize", action="store_false", help="关闭L2归一化")
    parser.add_argument("--no-direction-prior", dest="use_direction_prior", action="store_false", help="关闭方向先验正则")
    parser.add_argument("--no-symmetrize-eval", dest="symmetrize_eval", action="store_false", help="关闭验证集A/B对调集成")
    parser.add_argument("--no-tune-threshold", dest="tune_threshold", action="store_false", help="关闭验证阈值网格搜索")
    parser.add_argument("--no-topk", dest="use_topk_features", action="store_false", help="关闭Top-K特征选择，使用全维")
    parser.add_argument("--no-tie-sim-features", dest="use_tie_sim_features", action="store_false", help="关闭tie头相似度特征（cos/L2/L2²）")
    parser.add_argument("--no-tie-whitened-diff", dest="use_tie_whitened_diff", action="store_false", help="关闭tie头白化差分特征")
    parser.add_argument("--tie-small-threshold", type=float, default=0.25, help="白化差分小阈值τ，用于frac_small特征")

    # 日志
    parser.add_argument("--log-interval", type=int, default=20, help="训练日志打印间隔")

    # 默认开关
    parser.set_defaults(
        normalize=True,
        use_direction_prior=True,
        symmetrize_eval=True,
        tune_threshold=True,
        early_stop_metric="auc",
        use_topk_features=True,
        use_tie_sim_features=True,
        use_tie_whitened_diff=True,
    )

    return parser.parse_args()


def main() -> None:
    """主函数。"""
    args = parse_args()
    if args.toy_samples and args.toy_samples < 16:
        raise ValueError("toy_samples 至少为 16。")

    run_training(args)


if __name__ == "__main__":
    main()
