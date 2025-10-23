"""仅使用非平局样本训练二分类模型，并在留出的验证集上评估。"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlp_ranker.explore.train_binary_with_uncertainty import (
    BinaryRanker,
    load_embeddings_csv,
)


@dataclass
class EpochResult:
    """记录单个轮次的训练与验证结果。"""

    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    val_auc: float


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="使用非平局样本训练二分类胜负模型，并在验证集上评估"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/train_embeddings.csv",
        help="embedding 数据路径",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="训练轮次",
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
        help="学习率",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="AdamW 权重衰减系数",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="梯度裁剪阈值 (L2 范数)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="训练设备，可选 cpu / cuda / auto",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="artifacts",
        help="保存模型与指标的目录",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """固定随机种子以便复现。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(device_arg: str) -> torch.device:
    """根据参数选择训练设备。"""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_dataloaders(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    labels: np.ndarray,
    seed: int,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, int]:
    """构建仅包含非平局样本的训练与验证加载器。"""
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        shuffle=True,
    )

    train_mask = labels[train_idx] != 2
    val_mask = labels[val_idx] != 2

    train_idx = train_idx[train_mask]
    val_idx = val_idx[val_mask]

    if len(train_idx) == 0:
        raise ValueError("训练集在过滤平局后为空，无法训练。")
    if len(val_idx) == 0:
        raise ValueError("验证集在过滤平局后为空，无法评估。")

    x1_train = torch.from_numpy(emb_a[train_idx]).float()
    x2_train = torch.from_numpy(emb_b[train_idx]).float()
    y_train = torch.from_numpy(labels[train_idx].astype(np.float32))

    x1_val = torch.from_numpy(emb_a[val_idx]).float()
    x2_val = torch.from_numpy(emb_b[val_idx]).float()
    y_val = torch.from_numpy(labels[val_idx].astype(np.float32))

    train_loader = DataLoader(
        TensorDataset(x1_train, x2_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(x1_val, x2_val, y_val),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    input_dim = emb_a.shape[1]

    return train_loader, val_loader, input_dim


def train_one_epoch(
    model: BinaryRanker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
) -> Tuple[float, float]:
    """执行一个训练轮次并返回平均损失与准确率。"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for emb_a_batch, emb_b_batch, labels_batch in loader:
        optimizer.zero_grad()

        emb_a_batch = emb_a_batch.to(device)
        emb_b_batch = emb_b_batch.to(device)
        labels_batch = labels_batch.to(device)

        logits = model(emb_a_batch, emb_b_batch).squeeze(1)
        loss = criterion(logits, labels_batch)
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long()
        total_correct += (preds == labels_batch.long()).sum().item()

        batch_size = labels_batch.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy


def evaluate(
    model: BinaryRanker,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """在验证集评估模型表现并返回指标字典。"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for emb_a_batch, emb_b_batch, labels_batch in loader:
            emb_a_batch = emb_a_batch.to(device)
            emb_b_batch = emb_b_batch.to(device)
            labels_batch = labels_batch.to(device)

            logits = model(emb_a_batch, emb_b_batch).squeeze(1)
            loss = criterion(logits, labels_batch)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()

            batch_size = labels_batch.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels_batch.long()).sum().item()

            all_probs.append(probs.detach().cpu())
            all_labels.append(labels_batch.detach().cpu())

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    probs_np = torch.cat(all_probs).numpy()
    labels_np = torch.cat(all_labels).numpy()

    try:
        auc_score = roc_auc_score(labels_np, probs_np)
    except ValueError:
        auc_score = float("nan")

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "roc_auc": float(auc_score),
    }


def save_artifacts(
    model: BinaryRanker,
    history: Tuple[EpochResult, ...],
    artifacts_dir: Path,
) -> None:
    """保存模型参数与训练日志。"""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / "binary_no_tie_model.pt"
    torch.save(model.state_dict(), model_path)

    metrics_path = artifacts_dir / "binary_no_tie_metrics.json"
    history_dict = [
        {
            "epoch": item.epoch,
            "train_loss": item.train_loss,
            "train_accuracy": item.train_acc,
            "val_loss": item.val_loss,
            "val_accuracy": item.val_acc,
            "val_roc_auc": item.val_auc,
        }
        for item in history
    ]
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(history_dict, f, ensure_ascii=False, indent=2)

    print(f"[保存] 模型已保存至 {model_path}")
    print(f"[保存] 指标日志已保存至 {metrics_path}")


def main() -> None:
    """主流程：加载数据、训练模型、评估并保存结果。"""
    args = parse_args()
    set_seed(args.seed)
    device = select_device(args.device)
    print(f"[设备] 使用设备: {device}")

    emb_a, emb_b, labels, _ = load_embeddings_csv(args.input)

    train_loader, val_loader, input_dim = build_dataloaders(
        emb_a=emb_a,
        emb_b=emb_b,
        labels=labels,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    print(
        f"[数据] 训练样本 {len(train_loader.dataset)} 条，验证样本 {len(val_loader.dataset)} 条，输入维度 {input_dim}"
    )

    model = BinaryRanker(input_dim=input_dim)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    criterion = nn.BCEWithLogitsLoss()

    best_acc = -1.0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n[训练] Epoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            grad_clip=args.grad_clip,
        )

        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step()

        print(
            f"[指标] train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}, "
            f"val_auc={val_metrics['roc_auc']:.4f}"
        )

        history.append(
            EpochResult(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_metrics["loss"],
                val_acc=val_metrics["accuracy"],
                val_auc=val_metrics["roc_auc"],
            )
        )

        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_state = {
                "model": model.state_dict(),
                "val_metrics": val_metrics,
            }

    if best_state is not None:
        model.load_state_dict(best_state["model"])
        print(
            f"[最佳] 验证集最高准确率 {best_acc:.4f}，对应指标 {best_state['val_metrics']}"
        )

    artifacts_path = Path(args.artifacts_dir)
    save_artifacts(
        model=model,
        history=tuple(history),
        artifacts_dir=artifacts_path,
    )


if __name__ == "__main__":
    main()
