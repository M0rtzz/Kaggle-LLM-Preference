"""
使用二分类+置信度建模训练排序器。

架构改进：
- 从三分类改为二分类+不确定性建模
- 平局通过低置信度推断，而非独立类别
- 训练更稳定，数学语义更清晰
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
from models import BinaryRankerWithUncertainty, predict_with_threshold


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
from losses import BinaryRankingLoss, FocalBinaryRankingLoss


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
            'non_tie_conf': self.total_non_tie_conf / max(self.non_tie_count, 1),
            'tie_conf': self.total_tie_conf / max(self.tie_count, 1),
        }


def read_embedding_csv(path: Path, limit: int | None = None) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """从嵌入CSV读取数据，返回张量及标签列表。"""
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            embedding_a = torch.tensor(
                list(map(float, row["embedding_a"].split())),
                dtype=torch.float32
            )
            embedding_b = torch.tensor(
                list(map(float, row["embedding_b"].split())),
                dtype=torch.float32
            )
            label = determine_label(row)
            rows.append((embedding_a, embedding_b, label))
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
    model: BinaryRankerWithUncertainty,
    criterion: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    confidence_threshold: float,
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
        score, confidence, _ = model(v1, v2)

        # 计算损失
        loss, metrics = criterion(score, confidence, labels)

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
            pred = predict_with_threshold(score, confidence, confidence_threshold)
            correct = (pred == labels).sum().item()
            stat.update(loss.item(), correct, labels.size(0), metrics)

        # 日志输出
        if step % log_interval == 0 or step == 1:
            pred_sample = pred[:3].cpu().tolist()
            label_sample = labels[:3].cpu().tolist()
            conf_sample = confidence[:3].squeeze().cpu().tolist()
            score_sample = score[:3].squeeze().cpu().tolist()

            print(f"[Epoch {epoch:02d} Step {step:04d}] "
                  f"loss={loss.item():.4f} acc={correct / labels.size(0):.3f}")
            print(f"  样例: pred={pred_sample}, true={label_sample}")
            print(f"  置信度={[f'{c:.3f}' for c in (conf_sample if isinstance(conf_sample, list) else [conf_sample])]}, "
                  f"分数={[f'{s:.3f}' for s in (score_sample if isinstance(score_sample, list) else [score_sample])]}")

    return stat


@torch.no_grad()
def evaluate(
    model: BinaryRankerWithUncertainty,
    criterion: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    confidence_threshold: float,
    symmetrize: bool = False,
) -> BatchStat:
    """在验证集上评估。"""
    model.eval()
    stat = BatchStat()

    # 混淆矩阵：3×3（0=A赢，1=B赢，2=平局）
    confusion = torch.zeros(3, 3, dtype=torch.long, device=device)

    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        # 前向传播（可选A/B对调集成）
        score, confidence, _ = model(v1, v2)
        if symmetrize:
            score_ba, conf_ba, _ = model(v2, v1)
            score = (score - score_ba) / 2.0
            confidence = (confidence + conf_ba) / 2.0

        # 计算损失
        loss, metrics = criterion(score, confidence, labels)

        # 预测
        pred = predict_with_threshold(score, confidence, confidence_threshold)

        # 统计
        stat.update(loss.item(), (pred == labels).sum().item(), labels.size(0), metrics)

        # 混淆矩阵
        for t, p in zip(labels, pred):
            confusion[t.long(), p.long()] += 1

    # 输出评估结果
    summary = stat.summarize()
    print(f"\n[Eval  {epoch:02d}] loss={summary['loss']:.4f} acc={summary['acc']:.3f}")
    print(f"  非平局置信度均值: {summary['non_tie_conf']:.3f}")
    print(f"  平局置信度均值: {summary['tie_conf']:.3f}")

    # 混淆矩阵
    print("  混淆矩阵(行=真实,列=预测):")
    confusion_cpu = confusion.cpu()
    print(confusion_cpu.numpy())

    # 各类别召回率
    recalls = confusion_cpu.diag().float() / confusion_cpu.sum(dim=1).clamp_min(1).float()
    print(f"  类别召回: A赢={recalls[0]:.3f}, B赢={recalls[1]:.3f}, 平局={recalls[2]:.3f}")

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

    # 基于训练集估计方向先验w
    direction_w: torch.Tensor | None = None
    if args.use_direction_prior:
        direction_w = compute_direction_prior(train_set.rows, normalize=args.normalize)
        if direction_w is not None:
            print("\n方向先验 w 已估计：")
            print(f"  ‖w‖2 = {torch.norm(direction_w).item():.4f}")
        else:
            print("\n方向先验 w 估计失败（A/B类别样本不足或零向量）")
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch
    )

    # 创建模型
    model = BinaryRankerWithUncertainty(
        d=dim,
        low_rank=args.low_rank,
        mlp_hidden=args.mlp_hidden,
        confidence_hidden=args.confidence_hidden,
        normalize_inputs=args.normalize,
        dropout=args.dropout,
    ).to(device)

    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 创建损失函数
    if args.use_focal:
        criterion = FocalBinaryRankingLoss(
            gamma=args.focal_gamma,
            tie_confidence_weight=args.tie_conf_weight,
            tie_score_weight=args.tie_score_weight,
            confidence_weighting=args.confidence_weighting,
        )
        print("使用Focal Loss")
    else:
        criterion = BinaryRankingLoss(
            tie_confidence_weight=args.tie_conf_weight,
            tie_score_weight=args.tie_score_weight,
            confidence_weighting=args.confidence_weighting,
        )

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

        # 训练
        train_stat = train_one_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            confidence_threshold=args.confidence_threshold,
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
        print(f"  组件损失: ranking={train_summary['ranking_loss']:.4f}, "
              f"tie_conf={train_summary['tie_conf_loss']:.4f}, "
              f"tie_score={train_summary['tie_score_loss']:.4f}")

        # 评估
        eval_stat = evaluate(
            model=model,
            criterion=criterion,
            loader=valid_loader,
            device=device,
            epoch=epoch,
            confidence_threshold=args.confidence_threshold,
            symmetrize=args.symmetrize_eval,
        )

        eval_summary = eval_stat.summarize()

        # 计算AUC（非平局上的线性可分性）
        # 需再次跑一遍前向得到score（避免在evaluate里存储大量中间态）
        model.eval()
        all_scores = []
        all_labels = []
        all_confs = []
        with torch.no_grad():
            for v1, v2, labels in valid_loader:
                v1 = v1.to(device)
                v2 = v2.to(device)
                score, confidence, _ = model(v1, v2)
                if args.symmetrize_eval:
                    score_ba, conf_ba, _ = model(v2, v1)
                    score = (score - score_ba) / 2.0
                    confidence = (confidence + conf_ba) / 2.0
                all_scores.append(score.squeeze())
                all_labels.append(labels.to(device))
                all_confs.append(confidence.squeeze())
        all_scores_t = torch.cat(all_scores, dim=0)
        all_labels_t = torch.cat(all_labels, dim=0)
        all_confs_t = torch.cat(all_confs, dim=0)
        auc = _auc_rank_based(all_scores_t, all_labels_t)
        print(f"  非平局AUC: {auc:.3f}")

        # 阈值搜索（可选）
        if args.tune_threshold:
            th_grid = [0.4, 0.5, 0.6, 0.7, 0.8]
            best_th = args.confidence_threshold
            best_acc_eval = -1.0
            for th in th_grid:
                pred = predict_with_threshold(all_scores_t, all_confs_t, threshold=th)
                acc_val = (pred.cpu() == all_labels_t.cpu()).float().mean().item()
                if acc_val > best_acc_eval:
                    best_acc_eval = acc_val
                    best_th = th
            if best_th != args.confidence_threshold:
                print(f"  网格搜索更新阈值: {args.confidence_threshold:.2f} → {best_th:.2f} (val acc={best_acc_eval:.3f})")
                args.confidence_threshold = best_th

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

    parser = argparse.ArgumentParser(description="训练二分类+置信度排序模型")

    # 数据参数
    parser.add_argument("--input", type=str, default=str(default_input), help="嵌入CSV路径")
    parser.add_argument("--output", type=str, default=str(default_output), help="模型保存路径")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="验证集占比")
    parser.add_argument("--toy-samples", type=int, default=0, help="Toy模式样本数（0=完整数据）")

    # 训练参数
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--lr", type=float, default=5e-4, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="权重衰减")
    parser.add_argument("--grad-clip", type=float, default=0.5, help="梯度裁剪阈值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default=None, help="训练设备")

    # 模型参数
    parser.add_argument("--low-rank", type=int, default=128, help="Bilinear低秩维度")
    parser.add_argument("--mlp-hidden", type=int, default=256, help="Score MLP隐层宽度")
    parser.add_argument("--confidence-hidden", type=int, default=128, help="Confidence MLP隐层宽度")
    parser.add_argument("--normalize", action="store_true", help="对输入嵌入做L2归一化（强烈推荐）")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout比例")

    # 方向先验
    parser.add_argument("--use-direction-prior", action="store_true", help="使用训练集估计的方向先验w进行正则化")
    parser.add_argument("--lambda-dir", type=float, default=0.05, help="方向一致性正则权重")

    # 损失函数参数
    parser.add_argument("--tie-conf-weight", type=float, default=1.0, help="平局置信度损失权重")
    parser.add_argument("--tie-score-weight", type=float, default=0.5, help="平局分数损失权重")
    parser.add_argument("--confidence-weighting", action="store_true", default=True, help="用置信度加权非平局损失")
    parser.add_argument("--use-focal", action="store_true", help="使用Focal Loss")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal Loss的gamma参数")

    # 推理参数
    parser.add_argument("--confidence-threshold", type=float, default=0.6, help="平局判定的置信度阈值")
    parser.add_argument("--symmetrize-eval", action="store_true", help="验证时进行A/B对调集成以提升稳健性")
    parser.add_argument("--tune-threshold", action="store_true", help="在验证集上网格搜索最佳置信度阈值")

    # 数据增强
    parser.add_argument("--random-swap-p", type=float, default=0.5, help="训练时A/B随机对调概率")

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
    parser.add_argument("--no-focal", dest="use_focal", action="store_false", help="关闭Focal Loss")

    # 日志
    parser.add_argument("--log-interval", type=int, default=20, help="训练日志打印间隔")

    # ========== 默认开启与诊断一致的配置 ==========
    # 说明：可在命令行通过 --no-* 或显式关闭相关开关进行对照实验。
    parser.set_defaults(
        normalize=True,                 # 归一化与诊断一致
        use_direction_prior=True,       # 启用方向先验正则
        symmetrize_eval=True,           # 验证时A/B对调集成
        tune_threshold=True,            # 网格搜索阈值
        early_stop_metric="auc",       # 以AUC作为早停与保存指标
        use_focal=True,                 # 启用Focal以聚焦难例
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
