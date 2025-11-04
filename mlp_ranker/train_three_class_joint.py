"""联合训练 SAE 线性平局头与 BinaryRanker 胜负头的三分类脚本。"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

from mlp_ranker.explore.train_binary_with_uncertainty import BinaryRanker
from mlp_ranker.sae_classify.sae_linear_classifier import (
    apply_standardization,
    load_sae_checkpoint,
    select_features,
)
from mlp_ranker.sae_classify.sae_tie_split import (
    build_composite_vector,
    get_sae_codes,
    load_embeddings_csv,
    resolve_device,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="使用三分类交叉熵统一训练 SAE 线性平局头与 BinaryRanker 胜负头"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/train_embeddings.csv",
        help="embedding CSV 路径",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="mlp_ranker/artifacts/sae_tie_split.pt",
        help="SAE 检查点路径",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="计算设备，cpu/cuda/mps/auto",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="整体数据划分的测试集比例",
    )
    parser.add_argument(
        "--selection",
        type=str,
        default="effect",
        choices=["all", "effect", "l1", "manual"],
        help="SAE 隐层特征选择策略",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=16,
        help="需要保留的Top-K隐层特征数量（effect/l1模式生效）",
    )
    parser.add_argument(
        "--feature-indices",
        type=str,
        default=None,
        help="manual模式下显式指定隐层索引，逗号分隔",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="加载embedding时是否做L2归一化（默认 False）",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="联合训练轮次",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="批次大小",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="AdamW 学习率",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="AdamW 权重衰减",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="梯度裁剪阈值（L2）",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="训练集中划出的验证比例",
    )
    parser.add_argument(
        "--class-weight",
        type=str,
        default="auto",
        choices=["none", "auto", "manual"],
        help="交叉熵类别权重策略：auto按频率反比、manual自定义、none不加权",
    )
    parser.add_argument(
        "--manual-class-weights",
        type=str,
        default=None,
        help="manual模式下显式指定类别权重，格式示例：1.0,1.0,2.5（对应A/B/平局）",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="交叉熵的标签平滑系数，范围[0,1)",
    )
    parser.add_argument(
        "--val-metric",
        type=str,
        default="acc",
        choices=["acc", "macro_f1", "tie_f1"],
        help="选择用于挑选最佳模型的验证指标",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="mlp_ranker/artifacts",
        help="模型权重保存目录",
    )
    parser.add_argument(
        "--linear-output",
        type=str,
        default=None,
        help="可选：导出平局线性头参数的 .npz 路径",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """固定随机种子以确保可复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class JointDataLoaders:
    """联合训练用数据加载器集合。"""

    train: DataLoader
    val: Optional[DataLoader]
    test: DataLoader


class JointThreeClassModel(nn.Module):
    """同时包含 BinaryRanker 胜负头与线性平局头的三分类模型。"""

    def __init__(self, input_dim: int, tie_feature_dim: int):
        super().__init__()
        self.binary_ranker = BinaryRanker(input_dim=input_dim)
        self.tie_head = nn.Linear(tie_feature_dim, 1)

        # 让胜负两个通道拥有独立可学习的尺度与偏置，初始保持对称
        self.win_scale = nn.Parameter(torch.tensor([1.0, -1.0], dtype=torch.float32))
        self.win_bias = nn.Parameter(torch.zeros(2, dtype=torch.float32))

        # 平局通道的温度与偏置，避免与胜负 logit 尺度不一致
        self.tie_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.tie_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor,
        tie_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        参数：
            emb_a: [B, D]，选手A的embedding。
            emb_b: [B, D]，选手B的embedding。
            tie_features: [B, K]，SAE筛选后的隐层标准化特征。
        返回：
            logits: [B, 3]，分别对应 A胜、B胜、平局 的对数几率。
        """
        binary_logit = self.binary_ranker(emb_a, emb_b).squeeze(1)
        win_logits = binary_logit.unsqueeze(1) * self.win_scale + self.win_bias

        tie_raw = self.tie_head(tie_features).squeeze(1)
        tie_logit = tie_raw * self.tie_scale + self.tie_bias

        logits = torch.cat([win_logits, tie_logit.unsqueeze(1)], dim=1)
        return logits


def build_joint_loaders(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    tie_features: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    batch_size: int,
    val_ratio: float,
    seed: int,
) -> JointDataLoaders:
    """构建包含三类标签与平局特征的 DataLoader。"""
    if train_indices.size == 0 or test_indices.size == 0:
        raise ValueError("训练/测试样本数量不足，无法构建数据集。")

    rng = np.random.RandomState(seed)
    if val_ratio > 0 and train_indices.size > 1:
        val_count = int(round(train_indices.size * val_ratio))
        if val_count <= 0:
            val_count = 1
        if val_count >= train_indices.size:
            val_count = train_indices.size - 1
        if val_count <= 0:
            raise ValueError("val_ratio 设置过大，导致验证集无法划分，请调小该参数。")
        try:
            stratify_labels = labels[train_indices] if np.unique(labels[train_indices]).size > 1 else None
            train_final, val_indices = train_test_split(
                train_indices,
                test_size=val_count,
                random_state=seed,
                stratify=stratify_labels,
            )
        except ValueError:
            perm = rng.permutation(train_indices)
            val_indices = perm[:val_count]
            train_final = perm[val_count:]
    else:
        train_final = train_indices
        val_indices = np.array([], dtype=int)

    if train_final.size == 0:
        raise ValueError("训练集在划分验证集后为空，请调整 --val-ratio。")

    def _make_loader(idxs: np.ndarray, shuffle: bool) -> DataLoader:
        x1 = torch.from_numpy(emb_a[idxs]).float()
        x2 = torch.from_numpy(emb_b[idxs]).float()
        tie = torch.from_numpy(tie_features[idxs]).float()
        y = torch.from_numpy(labels[idxs].astype(np.int64))
        dataset = TensorDataset(x1, x2, tie, y)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    train_loader = _make_loader(train_final, shuffle=True)
    val_loader = _make_loader(val_indices, shuffle=False) if val_indices.size > 0 else None
    test_loader = _make_loader(test_indices, shuffle=False)
    return JointDataLoaders(train=train_loader, val=val_loader, test=test_loader)


def train_joint_epoch(
    model: JointThreeClassModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
) -> Tuple[float, float]:
    """联合训练单个epoch，返回平均损失与准确率。"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for emb_a_batch, emb_b_batch, tie_batch, labels_batch in loader:
        emb_a_batch = emb_a_batch.to(device)
        emb_b_batch = emb_b_batch.to(device)
        tie_batch = tie_batch.to(device)
        labels_batch = labels_batch.to(device)

        optimizer.zero_grad()
        logits = model(emb_a_batch, emb_b_batch, tie_batch)
        loss = criterion(logits, labels_batch)
        loss.backward()

        if grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        preds = logits.argmax(dim=1)
        total_correct += (preds == labels_batch).sum().item()
        batch_size = labels_batch.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size

    avg_loss = total_loss / total_samples
    acc = total_correct / total_samples
    return avg_loss, acc


def evaluate_joint(
    model: JointThreeClassModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    collect_logits: bool = False,
) -> Dict[str, torch.Tensor]:
    """在验证/测试集上评估模型表现。"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    logits_list = []
    labels_list = []

    with torch.no_grad():
        for emb_a_batch, emb_b_batch, tie_batch, labels_batch in loader:
            emb_a_batch = emb_a_batch.to(device)
            emb_b_batch = emb_b_batch.to(device)
            tie_batch = tie_batch.to(device)
            labels_batch = labels_batch.to(device)

            logits = model(emb_a_batch, emb_b_batch, tie_batch)
            loss = criterion(logits, labels_batch)

            preds = logits.argmax(dim=1)
            total_correct += (preds == labels_batch).sum().item()
            batch_size = labels_batch.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size

            if collect_logits:
                logits_list.append(logits.cpu())
                labels_list.append(labels_batch.cpu())

    metrics: Dict[str, torch.Tensor] = {
        "loss": torch.tensor(total_loss / total_samples, dtype=torch.float32),
        "accuracy": torch.tensor(total_correct / total_samples, dtype=torch.float32),
    }
    if collect_logits:
        metrics["logits"] = torch.cat(logits_list, dim=0)
        metrics["labels"] = torch.cat(labels_list, dim=0)
    return metrics


def summarize_three_class(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> Dict[str, object]:
    """汇总三分类整体与局部指标。"""
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = probs.argmax(axis=1)
    labels_np = labels.cpu().numpy()

    result: Dict[str, object] = {
        "acc": float(accuracy_score(labels_np, preds)),
        "macro_f1": float(f1_score(labels_np, preds, average="macro", zero_division=0)),
        "f1_per_class": f1_score(labels_np, preds, labels=[0, 1, 2], average=None, zero_division=0),
        "cm": confusion_matrix(labels_np, preds, labels=[0, 1, 2]),
    }

    tie_true = (labels_np == 2).astype(int)
    tie_pred = (preds == 2).astype(int)
    tie_prob = probs[:, 2]
    if np.unique(tie_true).size == 2:
        tie_auc = roc_auc_score(tie_true, tie_prob)
    else:
        tie_auc = float("nan")
    tie_metrics = {
        "precision": precision_score(tie_true, tie_pred, zero_division=0),
        "recall": recall_score(tie_true, tie_pred, zero_division=0),
        "f1": f1_score(tie_true, tie_pred, zero_division=0),
        "auc": float(tie_auc),
        "cm": confusion_matrix(tie_true, tie_pred, labels=[0, 1]),
    }
    result["tie_metrics"] = tie_metrics

    non_tie_mask = labels_np != 2
    if non_tie_mask.any():
        preds_non_tie = preds[non_tie_mask]
        labels_non_tie = labels_np[non_tie_mask]
        result["non_tie_acc"] = float(accuracy_score(labels_non_tie, preds_non_tie))
        result["non_tie_f1"] = f1_score(
            labels_non_tie,
            preds_non_tie,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )
    else:
        result["non_tie_acc"] = float("nan")
        result["non_tie_f1"] = float("nan")

    return result


def parse_manual_weights(raw: Optional[str]) -> np.ndarray:
    """解析用户手动输入的类别权重。"""
    if raw is None:
        raise ValueError("class-weight=manual 时必须通过 --manual-class-weights 指定权重。")
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if len(tokens) != 3:
        raise ValueError("手动权重需提供3个浮点数，依次对应A胜、B胜、平局。")
    weights = np.array([float(t) for t in tokens], dtype=np.float32)
    if np.any(weights <= 0):
        raise ValueError("类别权重必须为正数。")
    return weights


def resolve_class_weights(
    mode: str,
    manual_raw: Optional[str],
    train_labels: np.ndarray,
) -> Optional[np.ndarray]:
    """基于策略生成交叉熵类别权重。"""
    if mode == "none":
        return None
    if mode == "manual":
        return parse_manual_weights(manual_raw)
    counts = np.bincount(train_labels, minlength=3).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    inv_freq = counts.sum() / counts
    weights = inv_freq / inv_freq.mean()
    return weights.astype(np.float32)


def save_joint_artifacts(
    model: JointThreeClassModel,
    artifacts_dir: Path,
    feature_indices: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
) -> Path:
    """保存联合模型权重与平局特征统计。"""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "feature_indices": feature_indices,
        "tie_feature_mean": feature_mean,
        "tie_feature_std": feature_std,
    }
    path = artifacts_dir / "joint_three_class_model.pt"
    torch.save(payload, path)
    return path


def save_tie_head_npz(
    path: Path,
    model: JointThreeClassModel,
    feature_indices: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
) -> None:
    """可选地以 .npz 导出平局线性头参数及标准化统计量。"""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    weight = model.tie_head.weight.detach().cpu().numpy()
    bias = model.tie_head.bias.detach().cpu().numpy()
    tie_scale = model.tie_scale.detach().cpu().numpy()
    tie_bias = model.tie_bias.detach().cpu().numpy()
    np.savez(
        path,
        weight=weight,
        bias=bias,
        tie_scale=tie_scale,
        tie_bias=tie_bias,
        feature_indices=feature_indices,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )


def main() -> None:
    """主流程：联合训练与评估三分类模型。"""
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    print(f"[设备] 使用 {device.type.upper()} 设备进行联合训练。")

    csv_path = Path(args.input).expanduser().resolve()
    ckpt_path = Path(args.checkpoint).expanduser().resolve()

    emb_a, emb_b, labels, _ = load_embeddings_csv(str(csv_path), normalize=args.normalize)

    print("[阶段] 加载SAE检查点并提取隐层激活...")
    sae_model, feat_mean, feat_std = load_sae_checkpoint(ckpt_path, device)
    composite = build_composite_vector(emb_a, emb_b, use_cosine_score=True)
    composite_std = apply_standardization(composite, feat_mean, feat_std)
    codes = get_sae_codes(sae_model, composite_std, device)

    feature_idx = select_features(
        codes,
        labels,
        args.selection,
        args.topk,
        args.feature_indices,
    )
    print(f"[特征] 选用 {feature_idx.size} 个SAE隐层单元：{feature_idx.tolist()}")

    selected_codes = codes[:, feature_idx]

    indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=labels,
    )
    print(f"[划分] 训练样本 {train_idx.size} 条，测试样本 {test_idx.size} 条。")

    tie_mean = selected_codes[train_idx].mean(axis=0, keepdims=True)
    tie_std = selected_codes[train_idx].std(axis=0, keepdims=True)
    tie_std = np.where(tie_std < 1e-6, 1.0, tie_std)
    selected_codes_std = (selected_codes - tie_mean) / tie_std

    loaders = build_joint_loaders(
        emb_a=emb_a,
        emb_b=emb_b,
        tie_features=selected_codes_std,
        labels=labels,
        train_indices=train_idx,
        test_indices=test_idx,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    if loaders.val is not None:
        print(
            f"[数据] 训练 {len(loaders.train.dataset)} 条，验证 {len(loaders.val.dataset)} 条，测试 {len(loaders.test.dataset)} 条。"
        )
    else:
        print(
            f"[数据] 训练 {len(loaders.train.dataset)} 条，未划分验证集，测试 {len(loaders.test.dataset)} 条。"
        )

    train_labels_for_weight = loaders.train.dataset.tensors[-1].numpy().astype(np.int64)
    class_weights_np = resolve_class_weights(
        args.class_weight,
        args.manual_class_weights,
        train_labels_for_weight,
    )

    model = JointThreeClassModel(input_dim=emb_a.shape[1], tie_feature_dim=feature_idx.size)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if class_weights_np is not None:
        print(f"[损失] 使用类别权重 {class_weights_np.tolist()}")
        class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    else:
        class_weights = None
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    best_state = None
    best_val_acc = -1.0
    best_metric_value = -1.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        print(f"\n[训练] Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_joint_epoch(
            model=model,
            loader=loaders.train,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip=args.grad_clip,
        )

        log_line = f"[训练] loss={train_loss:.4f}, acc={train_acc:.4f}"

        if loaders.val is not None:
            val_metrics = evaluate_joint(
                model=model,
                loader=loaders.val,
                criterion=criterion,
                device=device,
                collect_logits=True,
            )
            val_loss = float(val_metrics["loss"])
            val_acc = float(val_metrics["accuracy"])
            summary = summarize_three_class(
                logits=val_metrics["logits"],
                labels=val_metrics["labels"],
            )
            val_macro_f1 = summary["macro_f1"]
            val_tie_f1 = summary["tie_metrics"]["f1"]
            # 新增：三个准确率
            val_winlose_acc = float(summary.get("non_tie_acc", float("nan")))
            val_tie_acc = float(summary["tie_metrics"]["recall"])  # 平局召回=平局判定准确率
            log_line += (
                f", val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, "
                f"val_winlose_acc={val_winlose_acc:.4f}, val_tie_acc={val_tie_acc:.4f}, "
                f"val_macro_f1={val_macro_f1:.4f}, val_tie_f1={val_tie_f1:.4f}"
            )
            if args.val_metric == "acc":
                metric_value = val_acc
            elif args.val_metric == "macro_f1":
                metric_value = val_macro_f1
            else:
                metric_value = val_tie_f1
            if metric_value > best_metric_value:
                best_metric_value = metric_value
                best_val_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                best_winlose_acc = val_winlose_acc
                best_tie_acc = val_tie_acc
        else:
            best_state = copy.deepcopy(model.state_dict())
            best_val_acc = float(train_acc)
            best_metric_value = float(train_acc)
            best_epoch = epoch
            best_winlose_acc = float("nan")
            best_tie_acc = float("nan")

        print(log_line)
        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)
        print(
            f"[训练] 选用 Epoch {best_epoch} 的最佳权重，"
            f"验证Acc={best_val_acc:.4f}, val_{args.val_metric}={best_metric_value:.4f}, "
            f"对应胜负分类准确率={best_winlose_acc:.4f}, 平局判定准确率={best_tie_acc:.4f}"
        )

    test_metrics = evaluate_joint(
        model=model,
        loader=loaders.test,
        criterion=criterion,
        device=device,
        collect_logits=True,
    )
    test_loss = float(test_metrics["loss"])
    test_acc = float(test_metrics["accuracy"])
    print(f"\n[测试] loss={test_loss:.4f}, acc={test_acc:.4f}")

    three_metrics = summarize_three_class(
        logits=test_metrics["logits"],
        labels=test_metrics["labels"],
    )
    # 新增：统一打印三个准确率
    print(
        "[测试] 三个准确率："
        f"overall={three_metrics['acc']:.4f}, "
        f"winlose(不含平局)={three_metrics.get('non_tie_acc', float('nan')):.4f}, "
        f"tie={three_metrics['tie_metrics']['recall']:.4f}"
    )
    print(
        "[测试] 三分类指标："
        f"acc={three_metrics['acc']:.4f}, macro_f1={three_metrics['macro_f1']:.4f}, "
        f"f1(A/B/Tie)={three_metrics['f1_per_class']}"
    )
    print(f"[测试] 混淆矩阵：\n{three_metrics['cm']}")
    tie_metrics = three_metrics["tie_metrics"]
    print(
        "[测试] 平局统计："
        f"precision={tie_metrics['precision']:.4f}, recall={tie_metrics['recall']:.4f}, "
        f"f1={tie_metrics['f1']:.4f}, auc={tie_metrics['auc']:.4f}"
    )
    print(f"[测试] 平局混淆矩阵：\n{tie_metrics['cm']}")
    print(
        "[测试] 非平局准确率={:.4f}, 非平局F1={:.4f}".format(
            three_metrics["non_tie_acc"], three_metrics["non_tie_f1"]
        )
    )

    artifacts_dir = Path(args.artifacts_dir).expanduser().resolve()
    joint_path = save_joint_artifacts(
        model=model,
        artifacts_dir=artifacts_dir,
        feature_indices=feature_idx,
        feature_mean=tie_mean.squeeze(0),
        feature_std=tie_std.squeeze(0),
    )
    print(f"[保存] 联合模型权重已写入 {joint_path}")

    if args.linear_output:
        tie_npz_path = Path(args.linear_output).expanduser().resolve()
        save_tie_head_npz(
            tie_npz_path,
            model=model,
            feature_indices=feature_idx,
            feature_mean=tie_mean.squeeze(0),
            feature_std=tie_std.squeeze(0),
        )
        print(f"[保存] 平局线性头参数已导出至 {tie_npz_path}")


if __name__ == "__main__":
    main()
