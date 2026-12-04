"""Compose the ordered underfitting diagnosis from matched experiment results."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.diagnosis_v2.common import read
from scripts.underfit_diagnosis.common import OUT, SPLITS, actor_path


LABELS = {
    "current": "部署 checkpoint", "base": "128 隐藏宽度对照", "wide": "256 隐藏宽度",
    "initial_tcp": "绳端相对初始腕端", "with_tcp": "绳端相对腕端 + 腕端位移",
    "no_trajectory": "去掉轨迹", "slow_lr": "学习率 0.00015", "fast_lr": "学习率 0.0015",
    "warmup": "6 轮 warmup", "adam": "Adam", "xavier": "Xavier", "long": "长训的第 72 轮",
    "long@120": "延长至 120 轮", "no_decay": "去掉权重衰减", "mse": "MSE 改善量",
    "weighted": "成功辅助头加权"
}


def actor_table(data, only_seed=None):
    lines = ["| 设置 | 训练固定探针 Loss | 验证固定探针 Loss | 训练单步命中 | 验证单步命中 | 验证平均改善 (cm) |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, losses in data["fixed_probe_loss"].items():
        if only_seed is not None:
            losses = {k: v for k, v in losses.items() if k == str(only_seed)}
        train, val = [np.mean([r[split] for r in losses.values()]) for split in SPLITS]
        metrics = [[row for row in data["simulation"][name][split]
                    if only_seed is None or row["seed"] == only_seed] for split in SPLITS]
        hits = [f"{sum(r['hit'] for r in rows)}/{len(rows)}" for rows in metrics]
        lines.append(f"| {LABELS[name]} | {train:.4f} | {val:.4f} | {hits[0]} | {hits[1]} | "
                     f"{100*np.mean([r['gain_m'] for r in metrics[1]]):.2f} |")
    return lines


def critic_table(blob):
    lines = ["| 设置 | 参数量 | 训练 / 验证改善 MAE (cm) | 验证成功 AP | 验证首选命中（按改善量 / 成功分数） | 验证首选改善 (cm) | 验证距库内最优 (cm) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in blob.items():
        a, b = row["train"], row["val"]
        lines.append(f"| {LABELS[name]} | {row['parameters']:,} | "
                     f"{100*a['mean_abs_error_m']:.2f} / {100*b['mean_abs_error_m']:.2f} | "
                     f"{100*b['success_average_precision']:.1f}% | "
                     f"{round(b['contexts']*b['success_rate'])}/{b['contexts']} / "
                     f"{round(b['contexts']*b['success_head_top_hit_rate'])}/{b['contexts']} | "
                     f"{100*b['mean_improvement_m']:.2f} | {100*b['mean_oracle_regret_m']:.2f} |")
    return lines


def history(out, variant, seed):
    return read(actor_path(out, variant, seed).parent / "metrics.json")["history"]


def subset(data, *names):
    return {key: {name: values[name] for name in names} for key, values in data.items()}


def weights(out, variant, seed):
    return torch.load(actor_path(out, variant, seed), map_location="cpu", weights_only=True)["weights"]


def online_table(oracle, deployed):
    lines = ["| 数据 | 配对次数 | 可规划候选 | 实测命中候选 | 至少一条候选命中 | 首个可规划候选命中 | Critic 选中即命中 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for split in SPLITS:
        rows = oracle[split]
        assert [{key: row[key] for key in ("seed", "context", "hit", "gain_m")} for row in rows] == deployed[split]
        assert all(not row["hit"] or row["hit_candidates"] > 0 for row in rows)
        coverage = sum(row["hit_candidates"] > 0 for row in rows)
        lines.append(f"| {split} | {len(rows)} | {sum(r['feasible'] for r in rows):,} | "
                     f"{sum(r['hit_candidates'] for r in rows):,} | {coverage} | "
                     f"{sum(r['first_hit'] for r in rows)} | {sum(r['hit'] for r in rows)} |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    actor = {step: read(out / f"actor_phase{step}.json") for step in (1, 2, 3, 5)}
    critic = {step: read(out / f"critic_phase{step}.json") for step in (1, 3, 4)}
    data = read(out / "data_audit.json")
    oracle = read(out / "candidate_oracle.json")["simulation"]["current"]
    online_val = oracle["val"]
    val_possible = sum(row["hit_candidates"] > 0 for row in online_val)
    val_selected = sum(row["hit"] for row in online_val)
    val_missed = val_possible - val_selected
    val_without_hit = len(online_val) - val_possible
    small, wide = (sum(w.numel() for w in weights(out, name, 17).values()) for name in ("base", "wide"))
    lines = [
        "# 混合五关节 CFM 与 Critic 欠拟合排查", "",
        "**结论。** 增大容量能让 CFM 更好地拟合训练数据，验证损失随之上升。"
        f"部署模型在 {len(online_val)} 次验证配对中，有 {val_without_hit} 次候选里没有命中动作，"
        f"另外 {val_missed} 次有命中动作但 Critic 没选中。两处都影响单步命中，"
        "当前采样预算下，应先提高候选中出现命中动作的概率。", "",
        "CFM 统一使用扩量训练文件的 7,362 条正标签与沿用的 936 条验证正标签。"
        "Critic 和标签审计使用扩量候选库的全验证集，其中有 1,455 条正标签。"
        "初次特征对照误用了较大的验证集，最终结果已按统一口径重算。"
        "固定探针 Loss 对整份 CFM 数据复算，"
        "所有模型使用相同的四组噪声和流时间，动作增量使用同一物理尺度。"
        "单步 MuJoCo 实测在两个来源中各等量抽取训练、验证各 60 个失败状态，每个状态从 16 个 CFM 采样中"
        "筛选可规划的候选，再由该种子的固定部署 Critic 只选一条执行。"
        "容量、特征和正则化使用两个种子，训练设置扫描和 Critic 离线训练使用种子 17。"
        "同一状态跨种子重复，120 次执行来自 60 个状态。物理结果按绳端最短距离不超过 3 cm 判定命中，"
        "这些数字适用于单次修正。", "",
        "部署版在扩量后整份数据上的单步命中率为训练 181/2,823（6.41%），验证 23/561（4.10%）。"
        "本报告的子样本命中率用于成对比较。"
        "[整份数据结果](../mixed_refinement/evaluation/expanded_split_single_step.json)", "",
        "## 1. 模型容量", "",
        "固定 72 轮、批量 128、学习率 0.0005、相同目标和特征。CFM 只把速度场隐藏宽度从 128 增加到 256，"
        f"参数量由 {small:,} 增至 {wide:,}，轨迹编码器保持不变。"
        "部署模型由旧权重续训并使用余弦学习率，表中两种宽度从头训练。", "",
        *actor_table(actor[1]), "",
        "加宽后 CFM 训练探针损失下降约 10%，验证损失上升约 7%。验证命中由 4 次降到 2 次，"
        "平均改善距离增加约 0.67 cm。训练集存在容量收益，但两项验证指标的变化方向不同。", "",
        "Critic 则只加宽评分头，按每个历史状态预测改善量最大的候选来计算首选命中率。"
        "AP 评价辅助成功概率的排序。", "",
        *critic_table(critic[1]), "",
        "Critic 加宽后验证 MAE 从 5.43 cm 降至 5.03 cm，按改善量首选只多命中 1 个状态。", "",
        "## 2. 特征和归一化", "",
        "以下对照统一用宽度 128 与相同优化器。原模型使用 3 维目标、18 维上次动作、3 维最近点误差和"
        "64×3 的绳端相对当时腕端的轨迹。轨迹编码后为 64 维。初始腕端参考保留绳端在世界轴下的整体位移。"
        "加入实际腕端位移让模型看到负载端随动作移动的路径；去掉轨迹的一组仍保留目标、上次动作和当前误差。", "",
        *actor_table({key: {**base, **actor[2][key]} for key, base in subset(actor[1], "base").items()}), "",
        "加入腕端位移能降低训练 Loss，验证 Loss 上升。去掉轨迹后验证命中仍是 4/120，"
        "平均改善略高。现有轨迹编码在这组样本上没有显示出单步命中收益，三种表示的结果不足以判断轨迹信息本身是否有用。", "",
        "CFM 的目标坐标、上次动作和误差按训练统计量逐维标准化，轨迹以绳长缩放，18 维增量以各维搜索限幅缩放。"
        "下表复算部署 Critic 的验证输入，Critic 采用同类变换。误差项有少量长尾，未看到输入整体量级失衡。"
        "本轮没有单独更换归一化方式。", "",
        "| 特征 | 归一化尺度最小 / 最大 | 归一化后 P99 | 超过 6 的占比 |",
        "|---|---:|---:|---:|",
    ]
    for key, v in data["val"]["normalized"].items():
        lines.append(f"| {key} | {v['scale_min']:.4g} / {v['scale_max']:.4g} | {v['p99_abs']:.3f} | "
                     f"{100*v['over_6_fraction']:.3f}% |")
    lines.extend(["", "## 3. 学习率、优化器、初始化、轮数和损失", "",
                  "各行只替换表中的训练设置。基准是 AdamW、PyTorch Linear 默认初始化和固定 0.0005 学习率。"
                  "Adam 对照保留相同标称权重衰减。延长训练沿用同一随机序列和固定学习率。", ""])
    step3 = {"fixed_probe_loss": {"base": actor[1]["fixed_probe_loss"]["base"], **actor[3]["fixed_probe_loss"]},
             "simulation": {"base": actor[1]["simulation"]["base"], **actor[3]["simulation"]}}
    lines.extend(actor_table(step3, only_seed=17))
    track = history(out, "long", 17)
    minimum = min(track, key=lambda event: event["validation"])
    lines.extend(["", "| 固定学习率训练轮次 | 训练 Loss | 验证 Loss |",
                  "|---|---:|---:|"])
    for epoch in (1, 24, 48, 72, 120):
        event = track[epoch - 1]
        lines.append(f"| {epoch} | {event['train']:.4f} | {event['validation']:.4f} |")
    lines.extend(["", f"长训日志中验证 Loss 最低出现在第 {minimum['epoch']} 轮（{minimum['validation']:.4f}）。"
                  "72→120 轮后，固定探针训练 Loss 继续下降、验证 Loss 上升。提高学习率和换 Xavier 也出现类似现象。"
                  "较高学习率的验证命中是 4/60，对照为 1/60，只有一个种子，平均改善接近。"
                  "低学习率、warmup 和 Adam 没有提高单步命中。", "",
                  "CFM 的 Loss 是对 18 维动作残差的流速度回归。"
                  "Critic 损失对照更换改善量回归的 Smooth L1 为 MSE，辅助成功头保持一致。", "",
                  *critic_table({"base": critic[1]["base"], **critic[3]}), "",
                  "MSE 的验证 MAE 略高，首选多命中 1 个状态，平均改善少约 0.36 cm。", "",
                  "## 4. 标签、分布和不平衡", "",
                  "按分组各回放 32 个已命中、32 个未命中的有效候选。全库同时复算命中、改善量及正标签资格。"
                  "CFM 将真实命中或距离改善达到 1 mm 的动作纳入正样本候选，优先保留命中项，按动作距离去重，每个状态最多保留 8 条。", "",
                  "| 数据 | 有效候选 | 候选命中 | 库内 CFM 正标签中的命中 | 至少有一条命中候选的状态 | 上次最短距离 P50/P90 (cm) | 精确重放 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for split in SPLITS:
        row = data[split]
        lo, hi = row["previous_cost_m_p50_p90"]
        replay = row["replay"]
        lines.append(f"| {split} | {row['valid_candidates']:,} | {row['hits']:,}（{row['hits']/row['valid_candidates']:.2%}） | "
                     f"{row['positive_hits']:,}/{row['positive_labels']:,}（{row['positive_hits']/row['positive_labels']:.2%}） | "
                     f"{row['hit_contexts']}/{row['contexts']} | "
                     f"{100*lo:.1f}/{100*hi:.1f} | {replay['exact']}/{replay['total']} |")
    lo, hi = data["val"]["goal_nearest_train_m_p50_p90"]
    lines.extend(["", f"验证目标到最近训练目标的距离 P50/P90 为 {100*lo:.2f}/{100*hi:.2f} cm。"
                  "训练和验证执行链没有交叉，近远来源数量接近，验证的初始失败距离长尾略重。"
                  "重放未发现标签错误，抽样结果只覆盖已检查的物理响应。", "",
                  "| 来源 | 训练状态有命中 | 验证状态有命中 | 训练候选命中率 | 验证候选命中率 |",
                  "|---|---:|---:|---:|---:|"])
    for source in ("ordinary", "far"):
        a, b = (data[split]["source_stats"][source] for split in SPLITS)
        lines.append(f"| {source} | {a['hit_contexts']}/{data['train']['source_pools'][source]} | "
                     f"{b['hit_contexts']}/{data['val']['source_pools'][source]} | "
                     f"{a['hits']/a['valid']:.2%} | {b['hits']/b['valid']:.2%} |")
    lines.extend(["", "辅助成功头的正例权重按训练负正比例的平方根设置，约为 4.81。"
                  "部署仍按改善量排序，按成功分数首选是额外的库内回算。", "",
                  *critic_table({"base": critic[1]["base"], **critic[4]}), "",
                  "加权使验证成功 AP 从 8.23% 升到 8.88%，但按改善量首选的命中均为 8/187。"
                  "单用加权成功分数排序也没有超过对照的改善量排序。"
                  "候选库包含 CMA 探索动作，因此另对部署 CFM 实际采出的候选逐一重放。", "",
                  *online_table(oracle, actor[1]["simulation"]["current"]), "",
                  f"验证集在当前 16 样本预算下，理想选中命中候选可达 {val_possible}/{len(online_val)}。"
                  f"Critic 实际选中 {val_selected} 次，漏选 {val_missed} 次。"
                  "这是同一组候选的回放上界，候选中没有命中并不代表该状态无解。"
                  "[逐候选回放统计](candidate_oracle.json)", "",
                  "## 5. 正则化与选模", "",
                  "原网络没有 Dropout。以下只比较 AdamW 权重衰减 1e-5 和 0。"
                  "训练会跑满设定轮数。部署模型从第 24、48、72 轮的已保存快照中，"
                  "以首个可执行候选的实际命中数和平均改善量选权重。", ""])
    step5 = {"fixed_probe_loss": {"base": actor[1]["fixed_probe_loss"]["base"], **actor[5]["fixed_probe_loss"]},
             "simulation": {"base": actor[1]["simulation"]["base"], **actor[5]["simulation"]}}
    lines.extend(actor_table(step5))
    base, long = (weights(out, name, 17) for name in ("base", "long"))
    assert all(torch.equal(v, long[key]) for key, v in base.items())
    lines.extend(["", "去掉权重衰减后，两组种子的探针 Loss 和单步回放均一致，没有发现现有权重衰减压制拟合。"
                  "基线和长训在第 72 轮的参数逐项一致。", "",
                  "在五关节和近远场混合设定下，后续优先对照真实命中修正的采样权重，"
                  "同时补采缺少命中覆盖的失败状态。仍用固定的 16 候选预算，"
                  "分别记录候选覆盖率和 Critic 首选命中率，以判断收益来自哪一环。", "",
                  "[模型与逐例实测](actor_phase1.json) · [特征对照](actor_phase2.json) · "
                  "[训练过程对照](actor_phase3.json) · [标签审计](data_audit.json) · [正则化对照](actor_phase5.json)", "",
                  "[Critic 容量](critic_phase1.json) · [Critic 回归损失](critic_phase3.json) · [成功标签加权](critic_phase4.json)", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(out / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
