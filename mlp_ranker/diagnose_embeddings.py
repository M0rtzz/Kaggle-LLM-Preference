"""
Embedding质量诊断工具。

分析Qwen3-Embedding的判别力：
- 余弦相似度分布
- 欧式距离分布
- 各类别的可分离性
- t-SNE可视化（可选）
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from train_mlp_ranker import read_embedding_csv


# ==========================
# 工具与统计辅助函数（离线友好）
# ==========================

def _try_import_scipy_stats():
    """尝试导入scipy.stats；失败则返回None。

    说明：
    - 离线/最小依赖环境下允许降级，仅输出统计量不含p值。
    """
    try:
        from scipy import stats  # type: ignore
        return stats
    except Exception:
        return None


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """对向量做L2归一化。

    参数:
        x: 输入向量
        eps: 防止除零的小常数
    返回:
        归一化后的向量
    """
    nrm = torch.norm(x, p=2)
    if nrm.item() < eps:
        return x.clone()
    return x / (nrm + eps)


def maybe_normalize_rows(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]],
    normalize: bool
) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """可选对嵌入做L2归一化，返回新列表。"""
    if not normalize:
        return rows
    out: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for a, b, y in rows:
        out.append((l2_normalize(a), l2_normalize(b), y))
    return out


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """计算两独立样本的Cohen's d效应量。"""
    a = a.astype(float)
    b = b.astype(float)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float('nan')
    v1 = a.var(ddof=1)
    v2 = b.var(ddof=1)
    s = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    if s == 0:
        return 0.0
    return (a.mean() - b.mean()) / s


def roc_auc_from_scores(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """基于秩的ROC-AUC计算，离线无依赖实现。

    原理：AUC = (sum(ranks_pos) - n_pos*(n_pos+1)/2) / (n_pos*n_neg)
    """
    n_pos = len(scores_pos)
    n_neg = len(scores_neg)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    all_scores = np.concatenate([scores_pos, scores_neg])
    ranks = all_scores.argsort().argsort().astype(float) + 1.0  # 1-based秩
    ranks_pos = ranks[:n_pos]
    auc = (ranks_pos.sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def cliffs_delta_from_auc(auc: float) -> float:
    """由AUC近似Cliff's delta（双样本）：delta ≈ 2*AUC - 1。"""
    if np.isnan(auc):
        return float('nan')
    return 2.0 * auc - 1.0


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """两样本KS统计量D的简实现（不返回p值）。"""
    a = np.sort(a)
    b = np.sort(b)
    na, nb = len(a), len(b)
    ia = ib = 0
    cdf_a = cdf_b = 0.0
    d = 0.0
    while ia < na and ib < nb:
        if a[ia] <= b[ib]:
            ia += 1
            cdf_a = ia / na
        else:
            ib += 1
            cdf_b = ib / nb
        d = max(d, abs(cdf_a - cdf_b))
    # 尾部
    d = max(d, abs(1.0 - ib / nb))
    d = max(d, abs(1.0 - ia / na))
    return float(d)


def analyze_cosine_similarity(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]]
) -> None:
    """
    分析余弦相似度的判别力。

    正确的假设：
    - 平局：两个response质量接近 → embedding应该更相似（cos_sim更高）
    - 非平局：一个response明显更好 → embedding差异更大（cos_sim更低）
    """
    print("\n" + "="*60)
    print("余弦相似度分析（平局 vs 非平局）")
    print("="*60)

    # 按标签分组
    label_names = {0: "A赢", 1: "B赢", 2: "平局"}
    cos_sims = {0: [], 1: [], 2: []}

    for emb_a, emb_b, label in rows:
        cos_sim = F.cosine_similarity(emb_a.unsqueeze(0), emb_b.unsqueeze(0)).item()
        cos_sims[label].append(cos_sim)

    # 统计每个标签的余弦相似度
    print(f"\n{'标签':<10} {'样本数':<10} {'均值':<12} {'中位数':<12} {'标准差':<12}")
    print("-"*60)

    for label in [0, 1, 2]:
        if not cos_sims[label]:
            continue
        sims = np.array(cos_sims[label])
        mean = sims.mean()
        median = np.median(sims)
        std = sims.std()
        count = len(sims)

        print(f"{label_names[label]:<10} {count:<10} {mean:<12.4f} {median:<12.4f} {std:<12.4f}")

    # 关键分析：平局 vs 非平局
    print("\n关键诊断：")

    if cos_sims[2]:
        mean_tie = np.mean(cos_sims[2])
        mean_non_tie = np.mean(cos_sims[0] + cos_sims[1])
        diff = mean_tie - mean_non_tie  # 注意：平局应该更高

        print(f"  平局均值: {mean_tie:.4f}")
        print(f"  非平局均值: {mean_non_tie:.4f}")
        print(f"  差值（平局 - 非平局）: {diff:+.4f}")

        if diff > 0.02:
            print("    ✓ 平局样本的embedding相似度明显更高，符合预期")
        elif diff > 0:
            print("    ⚠️  平局样本相似度略高，但差异不明显（<0.02）")
        else:
            print("    ✗ 平局样本相似度反而更低，违反预期！")
            print("    → 可能原因：embedding未捕捉response质量信息")

    # 统计检验与效应量（Welch + Mann–Whitney + Cohen's d）
    if cos_sims[2] and (cos_sims[0] or cos_sims[1]):
        tie_sims = np.array(cos_sims[2], dtype=float)
        non_tie_sims = np.array(cos_sims[0] + cos_sims[1], dtype=float)

        stats = _try_import_scipy_stats()
        print("\n  显著性检验与效应量：")

        # Welch t-test
        if stats is not None:
            t_stat, p_value = stats.ttest_ind(tie_sims, non_tie_sims, equal_var=False)
            print(f"    Welch t: t={t_stat:.3f}, p={p_value:.3e}")
        else:
            # 无scipy时仅输出t统计量近似（不含p值）
            n1, n2 = len(tie_sims), len(non_tie_sims)
            m1, m2 = tie_sims.mean(), non_tie_sims.mean()
            s1, s2 = tie_sims.var(ddof=1), non_tie_sims.var(ddof=1)
            t_num = m1 - m2
            t_den = np.sqrt(s1 / n1 + s2 / n2)
            t_stat = t_num / t_den if t_den > 0 else 0.0
            print(f"    Welch t: t={t_stat:.3f} (无p值，因scipy不可用)")

        # Mann–Whitney U（非参数）
        try:
            all_vals = np.concatenate([tie_sims, non_tie_sims])
            ranks = all_vals.argsort().argsort().astype(float) + 1.0
            r1 = ranks[: len(tie_sims)].sum()
            n1, n2 = len(tie_sims), len(non_tie_sims)
            u1 = r1 - n1 * (n1 + 1) / 2.0
            # 近似z分数（忽略并列修正）
            mu = n1 * n2 / 2.0
            sigma = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
            z = (u1 - mu) / sigma if sigma > 0 else 0.0
            print(f"    Mann–Whitney U: U={u1:.1f}, z≈{z:.3f}")
        except Exception:
            pass

        d = cohen_d(tie_sims, non_tie_sims)
        print(f"    Cohen's d: {d:.3f}")


def analyze_euclidean_distance(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]]
) -> None:
    """分析欧式距离的判别力。"""
    print("\n" + "="*60)
    print("欧式距离分析")
    print("="*60)

    label_names = {0: "A赢", 1: "B赢", 2: "平局"}
    distances = {0: [], 1: [], 2: []}

    for emb_a, emb_b, label in rows:
        dist = torch.norm(emb_a - emb_b, p=2).item()
        distances[label].append(dist)

    print(f"\n{'标签':<10} {'样本数':<10} {'均值':<12} {'中位数':<12} {'标准差':<12}")
    print("-"*60)

    for label in [0, 1, 2]:
        if not distances[label]:
            continue
        dists = np.array(distances[label])
        mean = dists.mean()
        median = np.median(dists)
        std = dists.std()
        count = len(dists)

        print(f"{label_names[label]:<10} {count:<10} {mean:<12.4f} {median:<12.4f} {std:<12.4f}")

    # 可分离性
    print("\n可分离性分析：")
    if distances[0] and distances[1]:
        mean_a = np.mean(distances[0])
        mean_b = np.mean(distances[1])
        diff = abs(mean_a - mean_b)
        print(f"  A赢 vs B赢 均值差: {diff:.4f}")


def analyze_cosine_euclid_consistency(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]], sample: int = 2000
) -> None:
    """
    在L2归一化后检查恒等式一致性：||a-b||^2 ≈ 2(1 - cos(a,b))。
    通过采样计算MSE与最大绝对误差，评估实现是否稳定。
    """
    print("\n" + "=" * 60)
    print("余弦-欧式一致性检查（需归一化）")
    print("=" * 60)

    vals = []
    for i, (a, b, _) in enumerate(rows):
        if i >= sample:
            break
        cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        dist2 = torch.norm(a - b, p=2).item() ** 2
        lhs = dist2
        rhs = 2.0 * (1.0 - cos)
        vals.append((lhs, rhs))
    if not vals:
        print("  数据不足，跳过")
        return
    arr = np.array(vals, dtype=float)
    mse = np.mean((arr[:, 0] - arr[:, 1]) ** 2)
    mae = np.max(np.abs(arr[:, 0] - arr[:, 1]))
    print(f"  MSE: {mse:.6e}  MaxAE: {mae:.6e}")
    if mse < 1e-10 and mae < 1e-5:
        print("    ✓ 一致性良好（实现稳定）")
    else:
        print("    ⚠️  一致性偏差较大，可能未归一化或数值不稳")


def analyze_differential_direction(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]]
) -> None:
    """
    分析差分向量的方向一致性。

    核心假设：
    - 如果embedding有判别力，A赢样本的差分向量 Δ_A = v_a - v_b
      应该与B赢样本的差分向量 Δ_B = v_a - v_b 方向相反
    - 理想情况：mean(Δ_A) 和 mean(Δ_B) 的余弦相似度接近 -1
    """
    print("\n" + "="*60)
    print("差分向量方向一致性分析")
    print("="*60)

    label_names = {0: "A赢", 1: "B赢", 2: "平局"}
    deltas = {0: [], 1: [], 2: []}

    for emb_a, emb_b, label in rows:
        delta = (emb_a - emb_b).numpy()
        deltas[label].append(delta)

    # 统计每个标签的差分向量大小
    print(f"\n{'标签':<10} {'样本数':<10} {'|Δ|均值':<15} {'|Δ|标准差':<15}")
    print("-"*60)

    for label in [0, 1, 2]:
        if not deltas[label]:
            continue
        delta_array = np.array(deltas[label])  # [N, d]
        delta_norm = np.linalg.norm(delta_array, axis=1)  # [N]

        mean_norm = delta_norm.mean()
        std_norm = delta_norm.std()
        count = len(deltas[label])

        print(f"{label_names[label]:<10} {count:<10} {mean_norm:<15.4f} {std_norm:<15.4f}")

    # 关键分析：A赢和B赢的平均差分向量方向
    print("\n方向一致性诊断：")

    if deltas[0] and deltas[1]:
        delta_a_mean = np.mean(deltas[0], axis=0)  # [d]
        delta_b_mean = np.mean(deltas[1], axis=0)  # [d]

        # 计算余弦相似度
        cos_sim = np.dot(delta_a_mean, delta_b_mean) / (
            np.linalg.norm(delta_a_mean) * np.linalg.norm(delta_b_mean)
        )

        print(f"  mean(Δ_A赢) 和 mean(Δ_B赢) 的余弦相似度: {cos_sim:+.4f}")

        if cos_sim < -0.5:
            print("    ✓ 两个方向明显相反（cos < -0.5），embedding有判别力")
        elif cos_sim < -0.1:
            print("    ⚠️  两个方向略微相反（-0.5 < cos < -0.1），判别力一般")
        elif cos_sim < 0.1:
            print("    ✗ 两个方向几乎正交（|cos| < 0.1），缺乏判别力")
        else:
            print("    ✗ 两个方向居然相同（cos > 0.1），严重问题！")

        # 计算方向一致性（类内方差）
        delta_a_centered = np.array(deltas[0]) - delta_a_mean  # [N, d]
        delta_b_centered = np.array(deltas[1]) - delta_b_mean

        var_a = np.mean(np.linalg.norm(delta_a_centered, axis=1)**2)
        var_b = np.mean(np.linalg.norm(delta_b_centered, axis=1)**2)

        print(f"\n  A赢样本的类内方差: {var_a:.4f}")
        print(f"  B赢样本的类内方差: {var_b:.4f}")

        if var_a < 0.1 and var_b < 0.1:
            print("    ✓ 类内方差很小，同类样本方向一致")
        elif var_a < 0.5 and var_b < 0.5:
            print("    ⚠️  类内方差中等，同类样本方向较一致")
        else:
            print("    ✗ 类内方差很大，同类样本方向分散")


def analyze_linear_projection_separability(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]]
) -> None:
    """
    基于线性投影方向的A/B可分性分析（不使用平局样本）：

    方法：
    - 计算Δ_A均值与Δ_B均值，方向w = mean(Δ_A) - mean(Δ_B)
    - 对所有非平局样本投影s = Δ·w/||w||
    - 以A赢为正类，B赢为负类，给出ROC-AUC、KS与效应量
    """
    print("\n" + "=" * 60)
    print("线性投影可分性（A赢 vs B赢）")
    print("=" * 60)

    deltas_a: list[np.ndarray] = []
    deltas_b: list[np.ndarray] = []
    for a, b, y in rows:
        d = (a - b).numpy()
        if y == 0:
            deltas_a.append(d)
        elif y == 1:
            deltas_b.append(d)
    if not deltas_a or not deltas_b:
        print("  数据不足，跳过分析")
        return

    da = np.asarray(deltas_a)
    db = np.asarray(deltas_b)
    w = da.mean(axis=0) - db.mean(axis=0)
    w_norm = np.linalg.norm(w)
    if w_norm == 0:
        print("  投影方向零向量，无法分析")
        return
    w = w / w_norm

    scores_a = (da @ w).astype(float)
    scores_b = (db @ w).astype(float)

    auc = roc_auc_from_scores(scores_pos=scores_a, scores_neg=scores_b)
    ks = ks_statistic(scores_a, scores_b)
    d = cohen_d(scores_a, scores_b)
    cd = cliffs_delta_from_auc(auc)

    print(f"  ROC-AUC: {auc:.4f}")
    print(f"  KS: {ks:.4f}")
    print(f"  Cohen's d: {d:.3f}")
    print(f"  Cliff's delta≈ {cd:.3f}")


def analyze_feature_statistics(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]]
) -> None:
    """分析差分特征的基础统计特性（保留兼容性）。"""
    print("\n" + "="*60)
    print("差分特征基础统计")
    print("="*60)

    label_names = {0: "A赢", 1: "B赢", 2: "平局"}
    deltas = {0: [], 1: [], 2: []}

    for emb_a, emb_b, label in rows:
        delta = (emb_a - emb_b).numpy()
        deltas[label].append(delta)

    print(f"\n{'标签':<10} {'样本数':<10} {'|Δ|均值':<15} {'|Δ|标准差':<15}")
    print("-"*60)

    for label in [0, 1, 2]:
        if not deltas[label]:
            continue
        delta_array = np.array(deltas[label])  # [N, d]
        delta_norm = np.linalg.norm(delta_array, axis=1)  # [N]

        mean_norm = delta_norm.mean()
        std_norm = delta_norm.std()
        count = len(deltas[label])

        print(f"{label_names[label]:<10} {count:<10} {mean_norm:<15.4f} {std_norm:<15.4f}")

    print("\n关键观察：")
    tie_norm = np.linalg.norm(np.array(deltas[2]), axis=1).mean() if deltas[2] else 0
    non_tie_norm = (
        np.linalg.norm(np.concatenate([deltas[0], deltas[1]]), axis=1).mean()
        if deltas[0] and deltas[1] else 0
    )

    print(f"  平局的|Δ|均值: {tie_norm:.4f}")
    print(f"  非平局的|Δ|均值: {non_tie_norm:.4f}")
    diff_ratio = (non_tie_norm - tie_norm) / tie_norm if tie_norm > 0 else 0
    print(f"  相对差异: {diff_ratio:+.2%}")

    if diff_ratio > 0.1:
        print("    ✓ 平局的|Δ|明显小于非平局，embedding捕捉到了质量差异")
    elif diff_ratio > 0:
        print("    ⚠️  平局的|Δ|略小，但差异不明显")
    else:
        print("    ✗ 平局的|Δ|反而不小，违反预期")


def analyze_per_dimension_variance(
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]],
    top_k: int = 20
) -> None:
    """分析每个维度的类间方差（单因素ANOVA），找出Top-K维度。

    改进：
    - 提供F与p值（如scipy可用）；否则仅F
    - 对多维检验应用BH（FDR）校正，输出q值（如可用）
    """
    print("\n" + "="*60)
    print(f"维度方差分析（Top-{top_k}最有判别力的维度）")
    print("="*60)

    # 收集所有差分向量
    deltas_by_label = {0: [], 1: [], 2: []}

    for emb_a, emb_b, label in rows:
        delta = (emb_a - emb_b).numpy()
        deltas_by_label[label].append(delta)

    # 转为numpy数组
    deltas_a = np.array(deltas_by_label[0]) if deltas_by_label[0] else np.array([])
    deltas_b = np.array(deltas_by_label[1]) if deltas_by_label[1] else np.array([])
    deltas_tie = np.array(deltas_by_label[2]) if deltas_by_label[2] else np.array([])

    if deltas_a.size == 0 or deltas_b.size == 0:
        print("  数据不足，跳过分析")
        return

    d = deltas_a.shape[1]

    stats = _try_import_scipy_stats()
    f_list: list[tuple[int, float, float | None]] = []  # (dim, F, p or None)

    for dim in range(d):
        vals = [deltas_a[:, dim], deltas_b[:, dim]]
        if deltas_tie.size > 0:
            vals.append(deltas_tie[:, dim])
        # 仅当每组至少2个样本时计算
        if any(len(v) < 2 for v in vals):
            f_list.append((dim, 0.0, None))
            continue
        if stats is not None:
            F, p = stats.f_oneway(*vals)
            f_list.append((dim, float(F), float(p)))
        else:
            # 简化F计算（不输出p值）：
            groups = [np.asarray(v, dtype=float) for v in vals]
            n_list = [len(g) for g in groups]
            means = [g.mean() for g in groups]
            grand_mean = np.concatenate(groups).mean()
            k = len(groups)
            n_total = sum(n_list)
            ss_between = sum(n * (m - grand_mean) ** 2 for n, m in zip(n_list, means))
            ss_within = sum(((g - m) ** 2).sum() for g, m in zip(groups, means))
            ms_between = ss_between / (k - 1)
            ms_within = ss_within / (n_total - k)
            F = (ms_between / ms_within) if ms_within > 0 else 0.0
            f_list.append((dim, float(F), None))

    # 多重比较（BH）
    q_map: dict[int, float] = {}
    if any(p is not None for _, _, p in f_list):
        p_vals = [(dim, p) for dim, _, p in f_list if p is not None]
        p_vals.sort(key=lambda x: x[1])
        m = len(p_vals)
        # 计算q值
        prev = 1.0
        for rank, (dim, p) in enumerate(p_vals, start=1):
            q = min(prev, p * m / rank)
            q_map[dim] = q
            prev = q

    # 排序输出
    f_list.sort(key=lambda x: x[1], reverse=True)

    print(f"\nTop-{top_k}最有判别力的维度：")
    header = f"{'维度':<10} {'F':<10}"
    has_p = any(p is not None for _, _, p in f_list)
    if has_p:
        header += f" {'p':<12} {'q(BH)':<12}"
    print(header)
    print("-" * (len(header) + 2))

    for dim, f_stat, p in f_list[:top_k]:
        if has_p:
            q = q_map.get(dim, float('nan'))
            print(f"{dim:<10} {f_stat:<10.2f} {p if p is not None else float('nan'):<12.3e} {q:<12.3e}")
        else:
            print(f"{dim:<10} {f_stat:<10.2f}")

    # 判断
    top_f = f_list[0][1] if f_list else 0.0
    if top_f < 10:
        print(f"\n  ⚠️  警告：最大F-statistic={top_f:.2f} < 10")
        print("  → 各维度判别力普遍较弱，Embedding可能不适合此任务")
    elif top_f < 50:
        print(f"\n  ⚠️  注意：最大F-statistic={top_f:.2f} < 50")
        print("  → Embedding判别力一般，可能需要更强模型")
    else:
        print(f"\n  ✓ 最大F-statistic={top_f:.2f} > 50，判别力尚可")


def run_diagnosis(args: argparse.Namespace) -> None:
    """主诊断函数。"""
    csv_path = Path(args.input).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {csv_path}")

    print(f"加载数据: {csv_path}")
    rows = read_embedding_csv(csv_path, limit=args.limit)

    if not rows:
        raise RuntimeError("数据为空")

    # 统计标签分布
    label_counts = {0: 0, 1: 0, 2: 0}
    for _, _, label in rows:
        label_counts[label] += 1

    print(f"\n样本总数: {len(rows)}")
    print(f"标签分布: A赢={label_counts[0]}, B赢={label_counts[1]}, 平局={label_counts[2]}")
    print(f"嵌入维度: {rows[0][0].numel()}")

    # 可选L2归一化
    if args.normalize:
        print("\n进行L2归一化...")
        rows = maybe_normalize_rows(rows, normalize=True)
        # 简要输出范数统计以核对
        norms = []
        for i, (a, b, _) in enumerate(rows):
            if i >= 1000:
                break
            norms.append(float(torch.norm(a, p=2).item()))
            norms.append(float(torch.norm(b, p=2).item()))
        if norms:
            norms = np.array(norms)
            print(f"归一化后范数均值≈{norms.mean():.4f}, 标准差≈{norms.std():.4e}")

    # 运行各项分析
    analyze_cosine_similarity(rows)
    analyze_euclidean_distance(rows)
    analyze_feature_statistics(rows)
    if args.normalize:
        analyze_cosine_euclid_consistency(rows)
    analyze_linear_projection_separability(rows)
    analyze_per_dimension_variance(rows, top_k=args.top_k)

    print("\n" + "="*60)
    print("诊断完成")
    print("="*60)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    default_input = project_root / "dataset" / "train_embeddings.csv"

    parser = argparse.ArgumentParser(description="诊断Embedding质量")

    parser.add_argument("--input", type=str, default=str(default_input), help="嵌入CSV路径")
    parser.add_argument("--limit", type=int, default=5000, help="采样数量（加速分析）")
    parser.add_argument("--top-k", type=int, default=20, help="显示Top-K判别维度")
    # 归一化选项
    parser.add_argument("--normalize", dest="normalize", action="store_true", help="对嵌入做L2归一化（默认开启）")
    parser.add_argument("--no-normalize", dest="normalize", action="store_false", help="关闭L2归一化")
    parser.set_defaults(normalize=True)

    return parser.parse_args()


def main() -> None:
    """主函数。"""
    args = parse_args()
    run_diagnosis(args)


if __name__ == "__main__":
    main()
