"""
二分类+置信度模型的诊断分析工具。

功能：
- 分置信度区间的精度分析
- 分分数区间的精度分析
- 平局样本的置信度分布分析
- 混淆矩阵详细分析
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import BinaryRankerWithUncertainty, predict_with_threshold
from train_mlp_ranker import EmbeddingDataset, read_embedding_csv, split_dataset, collate_batch


def analyze_by_confidence_bins(
    scores: torch.Tensor,
    confidences: torch.Tensor,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    bins: list[float] = [0.0, 0.3, 0.5, 0.7, 1.0]
) -> None:
    """
    分置信度区间分析精度。

    bins: 置信度区间边界，例如 [0.0, 0.3, 0.5, 0.7, 1.0]
          将分为 [0-0.3), [0.3-0.5), [0.5-0.7), [0.7-1.0]
    """
    print("\n" + "=" * 60)
    print("分置信度区间精度分析")
    print("=" * 60)

    confidences = confidences.squeeze()

    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        mask = (confidences >= low) & (confidences < high) if i < len(bins) - 2 else (confidences >= low) & (confidences <= high)

        if mask.sum() == 0:
            continue

        bin_labels = labels[mask]
        bin_preds = predictions[mask]
        bin_scores = scores[mask].squeeze()
        bin_confs = confidences[mask]

        acc = (bin_preds == bin_labels).float().mean().item()
        count = mask.sum().item()

        # 各类别分布
        label_dist = [
            (bin_labels == 0).sum().item(),
            (bin_labels == 1).sum().item(),
            (bin_labels == 2).sum().item()
        ]

        print(f"\n置信度区间 [{low:.1f}, {high:.1f}]:")
        print(f"  样本数: {count}")
        print(f"  精度: {acc:.3f}")
        print(f"  真实标签分布: A赢={label_dist[0]}, B赢={label_dist[1]}, 平局={label_dist[2]}")
        print(f"  平均置信度: {bin_confs.mean():.3f}")
        print(f"  平均|分数|: {bin_scores.abs().mean():.3f}")


def analyze_by_score_bins(
    scores: torch.Tensor,
    confidences: torch.Tensor,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    bins: list[float] = [-float('inf'), -1.0, -0.3, 0.0, 0.3, 1.0, float('inf')]
) -> None:
    """
    分分数区间分析精度。

    bins: 分数区间边界，例如 [-inf, -1.0, -0.3, 0.0, 0.3, 1.0, inf]
    """
    print("\n" + "=" * 60)
    print("分分数区间精度分析")
    print("=" * 60)

    scores_1d = scores.squeeze()

    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        mask = (scores_1d >= low) & (scores_1d < high)

        if mask.sum() == 0:
            continue

        bin_labels = labels[mask]
        bin_preds = predictions[mask]
        bin_scores = scores_1d[mask]
        bin_confs = confidences[mask].squeeze()

        acc = (bin_preds == bin_labels).float().mean().item()
        count = mask.sum().item()

        # 各类别分布
        label_dist = [
            (bin_labels == 0).sum().item(),
            (bin_labels == 1).sum().item(),
            (bin_labels == 2).sum().item()
        ]

        # 格式化区间边界
        low_str = f"{low:.1f}" if low != -float('inf') else "-∞"
        high_str = f"{high:.1f}" if high != float('inf') else "+∞"

        print(f"\n分数区间 [{low_str}, {high_str}):")
        print(f"  样本数: {count}")
        print(f"  精度: {acc:.3f}")
        print(f"  真实标签分布: A赢={label_dist[0]}, B赢={label_dist[1]}, 平局={label_dist[2]}")
        print(f"  平均置信度: {bin_confs.mean():.3f}")


def analyze_tie_samples(
    scores: torch.Tensor,
    confidences: torch.Tensor,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    confidence_threshold: float
) -> None:
    """
    分析平局样本的置信度分布。
    """
    print("\n" + "=" * 60)
    print("平局样本分析")
    print("=" * 60)

    # 真实平局样本
    true_tie_mask = (labels == 2)
    if true_tie_mask.sum() == 0:
        print("验证集中没有平局样本。")
        return

    tie_scores = scores[true_tie_mask].squeeze()
    tie_confs = confidences[true_tie_mask].squeeze()
    tie_preds = predictions[true_tie_mask]

    print(f"\n真实平局样本数: {true_tie_mask.sum().item()}")
    print(f"置信度均值: {tie_confs.mean():.3f}")
    print(f"置信度中位数: {tie_confs.median():.3f}")
    print(f"|分数|均值: {tie_scores.abs().mean():.3f}")
    print(f"分数均值: {tie_scores.mean():.3f}")

    # 预测正确的平局
    correct_tie = (tie_preds == 2)
    if correct_tie.sum() > 0:
        print(f"\n正确预测为平局: {correct_tie.sum().item()} / {true_tie_mask.sum().item()} "
              f"= {correct_tie.float().mean():.3f}")
        print(f"正确预测平局的置信度均值: {tie_confs[correct_tie].mean():.3f}")
    else:
        print("\n没有样本被正确预测为平局。")

    # 误判为A/B赢的平局样本
    wrong_a = (tie_preds == 0)
    wrong_b = (tie_preds == 1)
    if wrong_a.sum() > 0:
        print(f"\n误判为A赢: {wrong_a.sum().item()}")
        print(f"  置信度均值: {tie_confs[wrong_a].mean():.3f}")
        print(f"  分数均值: {tie_scores[wrong_a].mean():.3f}")
    if wrong_b.sum() > 0:
        print(f"\n误判为B赢: {wrong_b.sum().item()}")
        print(f"  置信度均值: {tie_confs[wrong_b].mean():.3f}")
        print(f"  分数均值: {tie_scores[wrong_b].mean():.3f}")


def analyze_threshold_sensitivity(
    scores: torch.Tensor,
    confidences: torch.Tensor,
    labels: torch.Tensor,
    thresholds: list[float] = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
) -> None:
    """
    分析不同置信度阈值下的模型性能。
    """
    print("\n" + "=" * 60)
    print("阈值敏感性分析")
    print("=" * 60)

    print(f"\n{'阈值':<8} {'总精度':<10} {'A赢召回':<12} {'B赢召回':<12} {'平局召回':<12}")
    print("-" * 60)

    for threshold in thresholds:
        preds = predict_with_threshold(scores, confidences, threshold)

        # 总精度
        acc = (preds == labels).float().mean().item()

        # 各类别召回率
        recall_a = (preds[labels == 0] == 0).float().mean().item() if (labels == 0).any() else 0.0
        recall_b = (preds[labels == 1] == 1).float().mean().item() if (labels == 1).any() else 0.0
        recall_tie = (preds[labels == 2] == 2).float().mean().item() if (labels == 2).any() else 0.0

        print(f"{threshold:<8.2f} {acc:<10.3f} {recall_a:<12.3f} {recall_b:<12.3f} {recall_tie:<12.3f}")


@torch.no_grad()
def run_analysis(args: argparse.Namespace) -> None:
    """主分析函数。"""
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    # 加载模型
    checkpoint = torch.load(args.model_path, map_location=device)
    model_config = checkpoint['config']
    dim = checkpoint['dim']

    model = BinaryRankerWithUncertainty(
        d=dim,
        low_rank=model_config['low_rank'],
        mlp_hidden=model_config['mlp_hidden'],
        confidence_hidden=model_config.get('confidence_hidden', 128),
        normalize_inputs=model_config.get('normalize', True),
        dropout=0.0,  # 评估时关闭dropout
    ).to(device)

    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    print(f"加载模型: {args.model_path}")
    print(f"模型配置: low_rank={model_config['low_rank']}, "
          f"mlp_hidden={model_config['mlp_hidden']}, "
          f"normalize={model_config.get('normalize', False)}")

    # 加载数据
    csv_path = Path(args.input).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {csv_path}")

    rows = read_embedding_csv(csv_path)
    _, valid_set = split_dataset(rows, model_config['test_ratio'], seed=model_config['seed'])

    valid_loader = DataLoader(
        valid_set,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch
    )

    print(f"验证集样本数: {len(valid_set)}")

    # 收集所有预测结果
    all_scores = []
    all_confidences = []
    all_predictions = []
    all_labels = []

    for v1, v2, labels in valid_loader:
        v1 = v1.to(device)
        v2 = v2.to(device)

        score, confidence, _ = model(v1, v2)
        pred = predict_with_threshold(score, confidence, args.confidence_threshold)

        all_scores.append(score.cpu())
        all_confidences.append(confidence.cpu())
        all_predictions.append(pred.cpu())
        all_labels.append(labels)

    # 拼接所有批次
    all_scores = torch.cat(all_scores)
    all_confidences = torch.cat(all_confidences)
    all_predictions = torch.cat(all_predictions)
    all_labels = torch.cat(all_labels)

    # 总体统计
    overall_acc = (all_predictions == all_labels).float().mean().item()
    print(f"\n总体精度: {overall_acc:.3f}")

    # 运行各类分析
    analyze_by_confidence_bins(all_scores, all_confidences, all_predictions, all_labels)
    analyze_by_score_bins(all_scores, all_confidences, all_predictions, all_labels)
    analyze_tie_samples(all_scores, all_confidences, all_predictions, all_labels, args.confidence_threshold)
    analyze_threshold_sensitivity(all_scores, all_confidences, all_labels)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    default_input = project_root / "dataset" / "train_embeddings.csv"
    default_model = script_dir / "light_ranker.pt"

    parser = argparse.ArgumentParser(description="分析二分类+置信度排序模型")

    parser.add_argument("--model-path", type=str, default=str(default_model), help="模型checkpoint路径")
    parser.add_argument("--input", type=str, default=str(default_input), help="嵌入CSV路径")
    parser.add_argument("--confidence-threshold", type=float, default=0.6, help="平局判定阈值")
    parser.add_argument("--device", type=str, default=None, help="运行设备")

    return parser.parse_args()


def main() -> None:
    """主函数。"""
    args = parse_args()
    run_analysis(args)


if __name__ == "__main__":
    main()
