"""
使用离线嵌入训练轻量交互排序器的三分类模型。
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_


def set_seed(seed: int) -> None:
    """
    设定随机种子，确保训练过程可复现。
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_features(v1: torch.Tensor, v2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    基于两条嵌入向量构造差分特征。

    参数:
        v1: 张量 [B, d]
        v2: 张量 [B, d]
    返回:
        x: 拼接后的特征 [B, 3d]
        delta: 差分向量 [B, d]
    """
    delta = v1 - v2
    abs_delta = delta.abs()
    hadamard = v1 * v2
    x = torch.cat([delta, abs_delta, hadamard], dim=-1)
    return x, delta


class LightInteractionRanker(nn.Module):
    """
    轻量双线性交互头，结合差分特征生成主评分。
    """

    def __init__(self, d: int, low_rank: int = 128, mlp_hidden: int = 256, normalize_inputs: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        # 是否对输入向量做 L2 归一化（有助于稳定双线性打分的尺度）
        self.normalize_inputs = normalize_inputs
        self.u_proj = nn.Linear(d, low_rank, bias=False)
        self.v_proj = nn.Linear(d, low_rank, bias=False)
        feature_dim = 3 * d
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.bias0 = nn.Parameter(torch.tensor(0.0))
        self.bilinear_scale = 1.0 / math.sqrt(max(low_rank, 1))

    def forward(self, v1: torch.Tensor, v2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 可选输入归一化，降低向量范数差异带来的训练不稳定
        if self.normalize_inputs:
            v1 = F.normalize(v1, dim=-1)
            v2 = F.normalize(v2, dim=-1)
        h1 = self.u_proj(v1)
        h2 = self.v_proj(v2)
        score_bilinear = (h1 * h2).sum(dim=-1, keepdim=True) * self.bilinear_scale
        features, _ = build_features(v1, v2)
        features = self.feature_norm(features)
        score_feat = self.mlp(features)
        score = self.alpha * score_bilinear + self.beta * score_feat + self.bias0
        return score, score_bilinear, score_feat


class TernaryHead(nn.Module):
    """
    基于主评分扩展平局 logit，输出三分类 logits。
    """

    def __init__(self, d: int, tie_hidden: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.tie_head = nn.Sequential(
            nn.Linear(3 * d, tie_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(tie_hidden, 1),
        )

    def forward(self, v1: torch.Tensor, v2: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        features, _ = build_features(v1, v2)
        tie_logit = self.tie_head(features)
        logits = torch.cat([score, -score, tie_logit], dim=-1)
        return logits


class EmbeddingDataset(Dataset):
    """
    封装嵌入 CSV 的数据集，输出 (embedding_a, embedding_b, label)。
    """

    def __init__(self, rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        return self.rows[idx]


@dataclass
class BatchStat:
    """
    用于聚合批次统计信息，便于打印中间结果。
    """

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    total_scores: float = 0.0
    total_bilinear: float = 0.0
    total_feat: float = 0.0

    def update(self, loss: float, correct: int, batch_size: int, score: torch.Tensor, score_bilinear: torch.Tensor, score_feat: torch.Tensor) -> None:
        self.total_loss += loss * batch_size
        self.total_correct += correct
        self.total_samples += batch_size
        self.total_scores += score.mean().item() * batch_size
        self.total_bilinear += score_bilinear.mean().item() * batch_size
        self.total_feat += score_feat.mean().item() * batch_size

    def summarize(self) -> Tuple[float, float, float, float, float]:
        mean_loss = self.total_loss / max(self.total_samples, 1)
        accuracy = self.total_correct / max(self.total_samples, 1)
        mean_score = self.total_scores / max(self.total_samples, 1)
        mean_bilin = self.total_bilinear / max(self.total_samples, 1)
        mean_feat = self.total_feat / max(self.total_samples, 1)
        return mean_loss, accuracy, mean_score, mean_bilin, mean_feat


def read_embedding_csv(path: Path, limit: int | None = None) -> List[Tuple[torch.Tensor, torch.Tensor, int]]:
    """
    从嵌入 CSV 读取数据，返回张量及标签列表。
    """
    rows: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            embedding_a = torch.tensor(list(map(float, row["embedding_a"].split())), dtype=torch.float32)
            embedding_b = torch.tensor(list(map(float, row["embedding_b"].split())), dtype=torch.float32)
            label = determine_label(row)
            rows.append((embedding_a, embedding_b, label))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def determine_label(row: dict) -> int:
    """
    根据 CSV 行中的胜负标记确定三分类标签。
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


def split_dataset(rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]], test_ratio: float, seed: int) -> Tuple[EmbeddingDataset, EmbeddingDataset]:
    """
    将数据按比例划分为训练集与验证集。
    """
    rng = random.Random(seed)
    buckets: dict[int, List[Tuple[torch.Tensor, torch.Tensor, int]]] = {0: [], 1: [], 2: []}
    for row in rows:
        buckets[row[2]].append(row)
    train_rows: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    valid_rows: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for label, items in buckets.items():
        if not items:
            continue
        rng.shuffle(items)
        pivot = int(math.floor(len(items) * (1.0 - test_ratio)))
        if 0 < pivot < len(items):
            train_rows.extend(items[:pivot])
            valid_rows.extend(items[pivot:])
        elif pivot <= 0:
            # 样本极少时全部进入验证集以避免空验证
            valid_rows.extend(items)
        else:
            train_rows.extend(items)
    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    return EmbeddingDataset(train_rows), EmbeddingDataset(valid_rows)


def collate_batch(batch: Iterable[Tuple[torch.Tensor, torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    将样本打包成批次张量。
    """
    a_list, b_list, label_list = zip(*batch)
    v1 = torch.stack(a_list)
    v2 = torch.stack(b_list)
    labels = torch.tensor(label_list, dtype=torch.long)
    return v1, v2, labels


def train_one_epoch(
    model: LightInteractionRanker,
    head: TernaryHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 20,
    class_weights: torch.Tensor | None = None,
    grad_clip: float | None = None,
    random_swap_p: float = 0.0,
    label_smoothing: float = 0.0,
    aux_weight: float = 0.0,
    tie_mse_weight: float = 0.5,
) -> BatchStat:
    """
    训练单个 epoch，并打印阶段性统计。
    """
    model.train()
    head.train()
    stat = BatchStat()
    if class_weights is not None:
        class_weights = class_weights.to(device)
    params = list(model.parameters()) + list(head.parameters())
    for step, (v1, v2, labels) in enumerate(loader, start=1):
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)
        # 随机 A/B 对调增强：缓解位置偏置，并稳定 [s, -s] 的对称性
        if random_swap_p and random_swap_p > 0.0:
            swap_mask = (torch.rand_like(labels.float()) < random_swap_p)
            if swap_mask.any():
                v1_sw = v1.clone()
                v2_sw = v2.clone()
                v1[swap_mask] = v2_sw[swap_mask]
                v2[swap_mask] = v1_sw[swap_mask]
                # 非平局样本标签 0/1 互换；平局(2)保持不变
                flip_mask = swap_mask & (labels != 2)
                labels[flip_mask] = 1 - labels[flip_mask]
        optimizer.zero_grad()
        score, score_bilinear, score_feat = model(v1, v2)
        logits = head(v1, v2, score)
        ce = F.cross_entropy(
            logits,
            labels,
            weight=class_weights,
            label_smoothing=float(label_smoothing) if label_smoothing and label_smoothing > 0.0 else 0.0,
        )
        # 可选辅助对比损失：
        # - 非平局(0/1)：Logistic(-y*s)，推动分数朝正确方向增大间隔
        # - 平局(2)：MSE(s≈0)，鼓励接近零分数
        aux = torch.tensor(0.0, device=device)
        if aux_weight and aux_weight > 0.0:
            s = score.squeeze(-1)
            non_tie = (labels != 2)
            if non_tie.any():
                y = torch.where(labels == 0, torch.ones_like(s), -torch.ones_like(s))
                y = y[non_tie]
                s_nt = s[non_tie]
                pair_loss = F.softplus(-y * s_nt).mean()
                aux = aux + pair_loss
            tie_mask = (labels == 2)
            if tie_mask.any():
                s_tie = s[tie_mask]
                aux = aux + tie_mse_weight * (s_tie.pow(2).mean())
        loss = ce + aux_weight * aux
        loss.backward()
        if grad_clip and grad_clip > 0:
            clip_grad_norm_(params, grad_clip)
        optimizer.step()
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            correct = (pred == labels).sum().item()
            stat.update(loss.item(), correct, labels.size(0), score, score_bilinear, score_feat)
        if step % log_interval == 0 or step == 1:
            probs = F.softmax(logits, dim=-1)[:3]
            print(f"[Epoch {epoch:02d} Step {step:04d}] loss={loss.item():.4f} acc={correct / labels.size(0):.3f}")
            print("  样例概率:", probs.detach().cpu().numpy())
    return stat


@torch.no_grad()
def evaluate(
    model: LightInteractionRanker,
    head: TernaryHead,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    label_smoothing: float = 0.0,
) -> Tuple[BatchStat, float, float]:
    """
    在验证集上评估，返回统计指标并输出混淆样例。
    """
    model.eval()
    head.eval()
    stat = BatchStat()
    # 混淆矩阵需与索引张量在同一设备，避免 CUDA 索引报错
    confusion = torch.zeros(3, 3, dtype=torch.long, device=device)
    sample_log = []
    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)
        score, score_bilinear, score_feat = model(v1, v2)
        logits = head(v1, v2, score)
        loss = F.cross_entropy(
            logits,
            labels,
            label_smoothing=float(label_smoothing) if label_smoothing and label_smoothing > 0.0 else 0.0,
        )
        pred = logits.argmax(dim=-1)
        stat.update(loss.item(), (pred == labels).sum().item(), labels.size(0), score, score_bilinear, score_feat)
        # 确保索引与目标张量位于同一设备
        for t, p in zip(labels, pred):
            confusion[t.long(), p.long()] += 1
        if len(sample_log) < 3:
            prob = F.softmax(logits, dim=-1)
            sample_log.append((labels[0].item(), prob[0].cpu().tolist()))
    mean_loss, accuracy, _, _, _ = stat.summarize()
    # 从混淆矩阵提取所需验证指标：
    # - 总体准确率: 直接由 stat.summarize() 的 accuracy 给出
    # - 胜负分类准确率（不考虑平局）: 仅统计真实标签为 0/1 的样本在 0/1 上的准确率
    # - 平局判定准确率: 真实标签为 2 的样本被预测为 2 的比例
    confusion_cpu = confusion.detach().cpu()
    total_winlose = confusion_cpu[0, :].sum() + confusion_cpu[1, :].sum()
    correct_winlose = confusion_cpu[0, 0] + confusion_cpu[1, 1]
    winlose_acc = (correct_winlose.float() / total_winlose.clamp_min(1).float()).item()
    tie_total = confusion_cpu[2, :].sum()
    tie_correct = confusion_cpu[2, 2]
    tie_acc = (tie_correct.float() / tie_total.clamp_min(1).float()).item()

    print(f"[Eval  {epoch:02d}] loss={mean_loss:.4f} acc={accuracy:.3f}")
    print(f"  胜负分类准确率(不含平局)={winlose_acc:.3f}  平局判定准确率={tie_acc:.3f}")
    print("  验证集混淆矩阵(行=真实,列=预测):")
    print(confusion_cpu.numpy())
    recalls = confusion_cpu.diag().float() / confusion_cpu.sum(dim=1).clamp_min(1).float()
    print("  类别召回:", recalls.tolist())
    print("  样例概率输出:", sample_log)
    return stat, winlose_acc, tie_acc


def run_training(args: argparse.Namespace) -> None:
    """
    主训练入口：读取数据、划分、训练并评估。
    """
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(args.seed)
    csv_path = Path(args.input).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {csv_path}")
    limit = args.toy_samples if args.toy_samples else None
    rows = read_embedding_csv(csv_path, limit=limit)
    if not rows:
        raise RuntimeError("输入数据为空，无法训练。")
    label_counts = [0, 0, 0]
    for _, _, label in rows:
        label_counts[label] += 1
    dim = rows[0][0].numel()
    print(f"加载样本 {len(rows)} 条，嵌入维度 {dim}。使用设备: {device}")
    print(f"标签计数: {label_counts}")
    train_set, valid_set = split_dataset(rows, args.test_ratio, seed=args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_batch)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)
    class_weights: torch.Tensor | None = None
    if args.class_weighted:
        total = sum(label_counts)
        raw_weights = [total / max(c, 1) for c in label_counts]
        class_weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)
        class_weights = class_weights / class_weights.mean().clamp_min(1e-8)
        print("使用类别权重:", class_weights.detach().cpu().tolist())
    model = LightInteractionRanker(
        dim,
        low_rank=args.low_rank,
        mlp_hidden=args.mlp_hidden,
        normalize_inputs=args.normalize,
        dropout=args.dropout,
    ).to(device)
    head = TernaryHead(dim, tie_hidden=args.tie_hidden, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler: torch.optim.lr_scheduler._LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=args.scheduler_patience, verbose=True)
    best_acc = 0.0
    best_winlose_acc = 0.0
    best_tie_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_stat = train_one_epoch(
            model,
            head,
            train_loader,
            optimizer,
            device,
            epoch,
            log_interval=args.log_interval,
            class_weights=class_weights,
            grad_clip=args.grad_clip,
            random_swap_p=args.random_swap_p,
            label_smoothing=args.label_smoothing,
            aux_weight=args.aux_weight,
            tie_mse_weight=args.tie_mse_weight,
        )
        train_loss, train_acc, train_score, train_bilin, train_feat = train_stat.summarize()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[Train {epoch:02d}] loss={train_loss:.4f} acc={train_acc:.3f} lr={current_lr:.2e} "
              f"score_mean={train_score:.4f} bilin_mean={train_bilin:.4f} feat_mean={train_feat:.4f}")
        eval_stat, winlose_acc, tie_acc = evaluate(
            model,
            head,
            valid_loader,
            device,
            epoch,
            label_smoothing=args.label_smoothing,
        )
        eval_loss, eval_acc, _, _, _ = eval_stat.summarize()
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(eval_loss)
            else:
                scheduler.step()
        if eval_acc > best_acc:
            best_acc = eval_acc
            best_winlose_acc = winlose_acc
            best_tie_acc = tie_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "head_state": head.state_dict(),
                    "config": vars(args),
                    "epoch": epoch,
                    "dim": dim,
                },
                args.output,
            )
            print(f"  => 精度提升，保存模型到 {args.output}")
    print(
        f"训练完成，最佳验证精度 {best_acc:.3f}，"
        f"对应胜负分类准确率 {best_winlose_acc:.3f}，平局判定准确率 {best_tie_acc:.3f}。"
    )
    show_prediction_samples(model, head, valid_loader, device)


@torch.no_grad()
def show_prediction_samples(model: LightInteractionRanker, head: TernaryHead, loader: DataLoader, device: torch.device, limit: int = 5) -> None:
    """
    打印若干样本的概率输出，辅助检查训练效果。
    """
    print("示例预测（真实标签, 概率向量）:")
    count = 0
    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        score, _, _ = model(v1, v2)
        logits = head(v1, v2, score)
        probs = F.softmax(logits, dim=-1)
        for label, prob in zip(labels, probs):
            print(f"  {label.item()} -> {prob.cpu().tolist()}")
            count += 1
            if count >= limit:
                return


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数，支持完整训练与 toy 测试两种模式。
    """
    # 获取项目根目录（脚本的祖父目录）
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    default_input = project_root / "dataset" / "train_embeddings.csv"
    default_output = project_root / "mlp_ranker/artifacts" / "light_ranker_three_class.pt"

    parser = argparse.ArgumentParser(description="训练轻量交互三分类模型")
    parser.add_argument("--input", type=str, default=str(default_input), help="嵌入 CSV 路径")
    parser.add_argument("--output", type=str, default=str(default_output), help="模型保存路径")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="权重衰减系数")
    parser.add_argument("--low-rank", type=int, default=128, help="双线性低秩维度")
    parser.add_argument("--mlp-hidden", type=int, default=512, help="特征 MLP 隐层宽度")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="验证集占比")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default=None, help="指定训练设备，如 cuda:0")
    parser.add_argument("--toy-samples", type=int, default=0, help="toy 模式使用的样本条数，0 表示完整数据")
    parser.add_argument("--log-interval", type=int, default=10, help="训练日志打印间隔")
    parser.add_argument("--class-weighted", action="store_true", help="是否按类别频次反比设定交叉熵权重")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪阈值，<=0 表示关闭")
    parser.add_argument("--lr-scheduler", type=str, default="none", choices=["none", "cosine", "plateau"], help="学习率调度策略")
    parser.add_argument("--scheduler-patience", type=int, default=1, help="ReduceLROnPlateau 的耐心轮数")
    parser.add_argument("--tie-hidden", type=int, default=256, help="tie 分支 MLP 隐层宽度")
    # 稳健性与泛化增强选项
    parser.add_argument("--normalize", action="store_true", help="对输入嵌入做 L2 归一化")
    parser.add_argument("--dropout", type=float, default=0.1, help="MLP 与 tie head 的 dropout 比例")
    parser.add_argument("--random-swap-p", type=float, default=0.5, help="训练时 A/B 随机对调概率（仅训练集）")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="交叉熵的 label smoothing 系数")
    parser.add_argument("--aux-weight", type=float, default=0.2, help="辅助对比损失权重（0 关闭）")
    parser.add_argument("--tie-mse-weight", type=float, default=0.5, help="平局样本分数接近 0 的约束权重")
    return parser.parse_args()


def run_toy_demo(dim: int = 16) -> None:
    """
    使用随机生成的 toy 数据集验证模型正向与训练流程。
    """
    print("运行 toy demo，验证模型与损失是否可用。")
    set_seed(123)
    size = 64
    v1 = F.normalize(torch.randn(size, dim), dim=-1)
    v2 = F.normalize(torch.randn(size, dim), dim=-1)
    labels = torch.randint(0, 3, (size,), dtype=torch.long)
    dataset = EmbeddingDataset([(a, b, int(l.item())) for a, b, l in zip(v1, v2, labels)])
    loader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=collate_batch)
    model = LightInteractionRanker(dim, low_rank=8, mlp_hidden=32, normalize_inputs=True, dropout=0.1)
    head = TernaryHead(dim, tie_hidden=64, dropout=0.1)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    for epoch in range(1, 3):
        stat = train_one_epoch(
            model,
            head,
            loader,
            optimizer,
            torch.device("cpu"),
            epoch,
            log_interval=2,
            grad_clip=1.0,
            random_swap_p=0.5,
            label_smoothing=0.05,
            aux_weight=0.2,
        )
        loss, acc, _, _, _ = stat.summarize()
        print(f"[Toy Train {epoch}] loss={loss:.4f} acc={acc:.3f}")


def main() -> None:
    """
    区分 toy 与正式训练两种模式。
    """
    args = parse_args()
    if args.toy_samples and args.toy_samples < 16:
        raise ValueError("toy_samples 至少为 16，以确保批次内有足够样本。")
    if args.toy_samples:
        run_toy_demo()
    run_training(args)


if __name__ == "__main__":
    main()
