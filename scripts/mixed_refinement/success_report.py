"""Describe the audited successful paths and the controlled replay comparison."""

import argparse
from pathlib import Path

import numpy as np

from scripts.diagnosis_v2.common import read
from scripts.mixed_refinement.success_chains import OUT


NAMES = {"mixed_72": "原正标签对照，72 轮", "success_72": "成功链，72 轮",
         "success_matched": "成功链，匹配更新次数"}


def interval(rows, arm, baseline="mixed_72", max_steps=4):
    paired = {}
    for row in rows:
        if row["split"] == "val" and row["variant"] in (baseline, arm):
            key = (row["context"], row["seed"])
            paired.setdefault(key, {})[row["variant"]] = row["hit_step"] is not None and row["hit_step"] <= max_steps
    by_context = {}
    for (context, _), pair in paired.items():
        by_context.setdefault(context, []).append(int(pair[arm]) - int(pair[baseline]))
    values = np.array([np.mean(differences) for differences in by_context.values()])
    draws = np.random.default_rng(44317).choice(values, (5000, len(values)), replace=True)
    return values.mean() * 100, np.quantile(draws.mean(axis=1), [.025, .975]) * 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = read(args.out / "data.json")
    evals = read(args.out / "evaluation.json")
    lines = [
        "# 五关节混合训练的完整成功链实验", "",
        "CFM 的样本筛选以完整尝试链为单位。一条链从实际失败开始，在第一次达到 3 cm 命中阈值时结束。"
        "训练保留这条链上所有相邻的修正，包括中途仍未命中的步骤；最终未命中的整条链从训练集中剔除。"
        "CMA 在同一状态下探索的旁支没有拼接到实际路径里。每次甩绳从统一的仿真复位状态执行，"
        "连续性体现在相邻动作仍满足原搜索限幅，关节角参数每维最多变化 0.12 rad，时长参数每维最多变化 0.08 s。", "",
        "成功路径来自五关节 CMA 归档的实际采纳序列，以及扩量库中从初始失败一步命中的修正。"
        "扩量库同一初始失败有多条直接命中时，本轮选绳端最接近目标的一条。"
        "近远来源混合，统一按绳端最短距离评分。每个状态都重放核对距离，原轨迹在第一次几何命中处截断。"
        "CFM 在训练时从上次动作和反馈预测 18 维修正，链编号和步号用于保留来源和顺序。"
        "训练与验证按原目标划分，已核对两个划分无相同目标。"
        "Critic 沿用现有权重，它的任务是给候选打分，训练时仍需要知道候选执行失败的结果。", "",
        "| 划分 | 完整命中链 | 修正标签 | 中间未命中标签 | 多步链 | ordinary / far |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "val"):
        row = data[split]
        lines.append(f"| {split} | {row['chains']} | {row['steps']} | {row['intermediate_misses']} | "
                     f"{row['chains'] - row['lengths']['1']} | {row['sources']['ordinary']} / {row['sources']['far']} |")
    lines.extend(["", "## MuJoCo 对照", "",
                  "两种数据从头训练同一个宽度 128 的 CFM。原正标签对照使用 7,362 条训练动作；"
                  "成功链设置单列等轮数和等优化器更新次数，以区分训练样本量和训练步数。"
                  "两种子每个使用同一旧 Critic、同一组初始失败和每轮 16 个动作候选。"
                  "训练评估抽 60 个失败状态，验证评估使用扩量候选库全部 187 个失败状态。"
                  "四次修正指已知初始失败之后最多再执行四次，实际反馈递推到下一轮。"
                  "回放中的 MuJoCo 数值告警按无效动作处理。", "",
                  "| 设置 | 优化器更新次数 | 训练一修 / 四修累计命中 | 验证一修 / 四修累计命中 | 验证平均最佳距离改善 (cm) |",
                  "|---|---:|---:|---:|---:|"])
    for arm, name in NAMES.items():
        train, val = (evals["summary"][split][arm] for split in ("train", "val"))
        hits = [f"{r['first_hits']}/{r['attempts']} / {r['hits_within_four']}/{r['attempts']}" for r in (train, val)]
        lines.append(f"| {name} | {evals['updates'][arm]:,} | {hits[0]} | {hits[1]} | "
                     f"{100*val['mean_best_gain_m']:.2f} |")
    lines.extend(["", f"匹配更新次数的成功链模型训练了 {evals['matched_epochs']} 轮。"
                  "以下为相对原正标签对照的验证四修累计命中率差值。区间按失败状态配对重采样，同一状态的两个种子一起重采样。", ""])
    for arm in ("success_72", "success_matched"):
        delta, (lo, hi) = interval(evals["rows"], arm)
        lines.append(f"- {NAMES[arm]}改变 {delta:+.2f} 个百分点，95% 区间 [{lo:+.2f}, {hi:+.2f}] 个百分点。")
    lines.extend(["", "这轮改变也减少了训练标签总量并改变了样本的来源比例，因此测量的是当前成功链数据方案的净效果。"
                  "实验权重保存在本目录下的 `cfm`。", "",
                  "[数据统计](data.json) · [训练文件](labels.h5) · [逐状态回放](evaluation.json)", "",
                  "## 复现", "",
                  "从项目根目录运行以下命令。对照权重取自上一轮诊断的 72 轮宽度 128 实验。", "",
                  "```bash",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.success_chains",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.success_experiment",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.success_report",
                  "```", ""])
    (args.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
