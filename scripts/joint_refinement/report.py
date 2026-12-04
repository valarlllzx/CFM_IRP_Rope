"""Check the 18-D transition data and summarize held-out policy performance."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from datasets.build_workspace import region_mask
from envs.config import config
from scripts.joint_experiment.common import EVALUATIONS, SEEDS, TASKS
from scripts.joint_refinement.common import ACTION_DIM, ACTIVE_JOINTS, INITIAL_OUT, LIMITS, OUT, SEARCH


LABEL = {"ordinary": "普通", "far": "原远场", "far_shared": "共享可达远场",
         "A": "标称 A", "tip_2g": "末端 +2 g"}


def audit_data(out, task):
    measures = {split: Counter() for split in ("train", "val")}
    with gzip.open(out / f"{task}_episodes.json.gz", "rt", encoding="utf-8") as file:
        rows = json.load(file)
    data = config("dataset")
    for row in rows:
        split = row["split"]
        counts = measures[split]
        assert region_mask(np.array([row["goal"]]), split, data).item()
        counts["starts"] += 1
        counts[row["start"]] += 1
        if row["start"] == "miss":
            counts["progress"] += len(row["chain"]) >= 2
            counts["hits"] += row["chain"][-1]["success"]
            counts["hits_within_5"] += row["chain"][-1]["success"] and len(row["chain"]) <= 5
            counts["search_executions"] += row["search_executions"]
            assert row["search_executions"] <= SEARCH["offline_max_executions"]
            counts["edges"] += len(row["chain"]) - 1
    with h5py.File(out / f"{task}_refinement.h5") as file:
        assert file.attrs["active_joints"] == ACTIVE_JOINTS and file.attrs["action_dim"] == ACTION_DIM
        for split, counts in measures.items():
            total = 0
            for physics, group in file[split].items():
                n = len(group["goal"])
                for key in ("previous", "action", "next_action"):
                    assert group[key].shape == (n, ACTION_DIM)
                for key in ("trajectory", "next_trajectory"):
                    assert group[key].shape == (n, 64, 3)
                np.testing.assert_allclose(group["previous"][:] + group["action"][:], group["next_action"][:], atol=3e-7)
                assert np.all(abs(group["action"][:]) <= LIMITS + 1e-7)
                for j, (episode_id, step) in enumerate(zip(group["episode_id"][:], group["step"][:])):
                    row = rows[episode_id]
                    assert row["split"] == split and row["physics"] == physics
                    left, right = row["chain"][step:step + 2]
                    assert left["valid"] and right["valid"] and not left["success"]
                    assert right["cost"] < left["cost"]
                    np.testing.assert_allclose(group["previous"][j], left["action"], atol=2e-7)
                    np.testing.assert_allclose(group["next_action"][j], right["action"], atol=2e-7)
                total += n
            assert total == counts["edges"]
    for seed in SEEDS:
        folder = out / task / f"seed{seed}"
        stored = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        assert stored["kind"] == "refine" and stored["feedback"] == "full" and stored["action_dim"] == ACTION_DIM
        assert stored["normalizer"]["previous"][0].shape == (ACTION_DIM,)
        assert stored["normalizer"]["action"][0].shape == (ACTION_DIM,)
        assert tuple(stored["weights"]["field.output.0.weight"].shape) == (128, 138)
    return {split: dict(c) for split, c in measures.items()}


def audit_evaluation(out):
    checked = 0
    for task, scenarios in EVALUATIONS.items():
        for physics in scenarios:
            path = f"{task}_{physics}_trials.json.gz"
            with (gzip.open(out / path, "rt", encoding="utf-8") as output,
                  gzip.open(INITIAL_OUT / path, "rt", encoding="utf-8") as original):
                rows, refs = json.load(output), json.load(original)
            assert len(rows) == len(refs)
            for row, reference in zip(rows, refs):
                assert row["goal"] == reference["goal"] and row["goal_id"] == reference["goal_id"]
                assert row["seed"] == reference["seed"] and row["resampling"] == reference["methods"]["5"]
                assert 1 <= len(row["refinement"]) <= 5
                previous = None
                for step, trial in enumerate(row["refinement"]):
                    if step == 0:
                        start = row["resampling"][0]
                        assert start["executed"] == trial["executed"] and start["valid"] == trial["valid"]
                        assert start.get("success", False) == trial.get("success", False)
                        if trial["valid"]:
                            assert start["action"] == trial["action"]
                    if "action" in trial:
                        assert len(trial["action"]) == ACTION_DIM
                        if trial["source"] == "refinement":
                            assert np.all(abs(np.asarray(trial["action"]) - previous) <= LIMITS + 1e-8)
                    if trial["valid"]:
                        previous = trial["action"]
                checked += 1
    return checked


def show_ci(row):
    lo, hi = row["ci95"]
    return f"{100 * row['effect']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def p(value):
    return f"{100 * value:.1f}%"


def render(counts, summary, checked):
    lines = [
        "# 五关节 Refinement CFM 训练与对照", "",
        "UR5e 控制 J1–J5，J6 固定在复位角。动作向量为 3 个关键点 × 5 个关节角及 3 段时长。"
        "Refinement CFM 的条件为 3 维目标、18 维上次动作、64 × 3 绳端相对腕端轨迹，以及 3 维误差。"
        "轨迹编码为 64 维，拼接后的条件是 88 维。速度场输入为 18 维当前增量状态、32 维积分时间特征和"
        " 88 维条件，输出 18 维速度。积分得到 18 维动作增量，与上次动作相加后执行。", "",
        "固定每组目标、绳索参数和复位状态，从真实失败动作开始用 CMA-ES 搜索。"
        "每步在关键点角度 ±0.12 rad、段时长 ±0.08 s 内。只把真实执行后接受的相邻状态配成监督样本。"
        "HDF5 同时保存上次动作、上次轨迹、实际下一动作和下一轨迹，训练标签为两次动作之差。"
        "整体尚未命中的链仍可贡献已有改善步骤。训练和验证按空间区域划分目标并独立采集整条链。", "",
        "## 轨迹与 checkpoint", "",
        "| 任务 | 分组 | 首轮执行计划数 | 有效首轮失败 | 有改善的链 | 最终命中的链 | 五轮内命中的链 | 18 维训练或验证边 | 离线候选执行 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task, splits in counts.items():
        for split, row in splits.items():
            name = "训练" if split == "train" else "验证"
            lines.append(f"| {LABEL[task]} | {name} | {row['starts']} | {row['miss']} | {row['progress']} | "
                         f"{row['hits']} | {row['hits_within_5']} | {row['edges']} | {row['search_executions']:,} |")
    lines.extend([
        "", "普通和远场分别训练三个种子的 checkpoint。按验证集 CFM 损失保存权重。"
        "测试固定相同的首轮动作和最多五次的执行预算。反馈政策后续使用最近有效的实测反馈，"
        "增量按离线局部搜索的范围裁剪，再检查运动约束。重采样使用原五关节 Initial CFM 的已验证执行记录。"
        "远场仍要求命中同一帧满足速度与绳索伸展条件。", "",
        "## 留出测试结果", "",
        "| 任务 | 环境 | 重采样 SR@1 / SR@5 | 18 维反馈 SR@1 / SR@5 | 反馈减重采样 SR@5，百分点 |",
        "|---|---|---:|---:|---:|",
    ])
    for task, sections in summary.items():
        for env, row in sections.items():
            base, feedback = (row[m]["sr"] for m in ("resampling", "refinement"))
            lines.append(f"| {LABEL[task]} | {LABEL[env]} | {p(base[0])} / {p(base[-1])} | "
                         f"{p(feedback[0])} / {p(feedback[-1])} | {show_ci(row['delta'])} |")
    lines.extend(["", f"逐任务核验了 {checked} 个目标–种子–环境配对。"
                  "区间在目标层面重采样，保留同一目标的种子配对。", "",
                  "| 任务 | 环境 | 共同首轮失败案例 | 失败后的后续命中差值，百分点 |",
                  "|---|---|---:|---:|"])
    for task, sections in summary.items():
        for env, row in sections.items():
            failure = row["delta_after_first_failure"]
            lines.append(f"| {LABEL[task]} | {LABEL[env]} | {failure['tasks']} | {show_ci(failure)} |")
    lines.extend(["", "## 结果判断", ""])
    for task, sections in summary.items():
        for env, row in sections.items():
            lo, hi = row["delta"]["ci95"]
            if hi < 0:
                conclusion = "五次命中率的配对区间支持重采样更高。"
            elif lo > 0:
                conclusion = "五次命中率的配对区间支持反馈更高。"
            else:
                conclusion = "五次命中率差值的配对区间包含零。"
            lines.append(f"{LABEL[task]}（{LABEL[env]}）的{conclusion}")
    lines.extend(["", "## 复现", "", "```bash",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.collect ordinary --workers 4",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.collect far --workers 4",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.fit --jobs 4",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.evaluate --workers 6",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.report",
                  "```", "",
                  "[评估数据](summary.json) · [数据与维度审计](audit.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    counts = {task: audit_data(out, task) for task in TASKS}
    checked = audit_evaluation(out)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    (out / "audit.json").write_text(json.dumps({"data": counts, "paired_test_cases": checked}, indent=2),
                                    encoding="utf-8")
    (out / "REPORT.md").write_text(render(counts, summary, checked), encoding="utf-8")
    print({"counts": counts, "paired_test_cases": checked}, flush=True)


if __name__ == "__main__":
    main()
