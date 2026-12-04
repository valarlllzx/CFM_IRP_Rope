"""Verify matched actions, goals and budgets, then summarize the comparison."""

import argparse
import gzip
import json
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import region_mask
from envs.config import config
from scripts.chain_experiment.prepare import Library
from scripts.joint_experiment.common import COUNTS, EVALUATIONS, OUT, SEEDS, TASKS, five_file, reference_group, source_for


TASK_LABEL = {"ordinary": "普通", "far": "原远场", "far_shared": "共享可达远场"}
PHYSICS_LABEL = {"A": "标称 A", "tip_2g": "末端 +2 g"}


def check(out):
    checked_parents = checked_labels = checked_cases = 0
    for split in COUNTS:
        with h5py.File(source_for(split)) as prior, h5py.File(five_file(out, split)) as expanded:
            assert expanded.attrs["split"] == split
            for name, group in expanded.items():
                controls = group["action"][:]
                sources = prior[name]["action"][group["source_id"][:]]
                np.testing.assert_array_equal(controls[:, :15].reshape(-1, 3, 5)[..., :3].reshape(-1, 9),
                                              sources[:, :9])
                np.testing.assert_array_equal(controls[:, -3:], sources[:, -3:])
                assert np.max(group["j6_error"][:]) < .001
                checked_parents += len(controls)
    for task in TASKS:
        with (h5py.File(out / f"{task}_3_labels.h5") as first,
              h5py.File(out / f"{task}_5_labels.h5") as second):
            for split in ("train", "val"):
                assert set(first[split]) == set(second[split])
                for name, group in first[split].items():
                    other = second[split][name]
                    np.testing.assert_array_equal(group["goal"][:], other["goal"][:])
                    assert group["action"].shape == (len(group["goal"]), 12)
                    assert other["action"].shape == (len(group["goal"]), 18)
                    assert region_mask(group["goal"][:], split, config("dataset")).all()
                    checked_labels += len(group["goal"])
    for task, configurations in EVALUATIONS.items():
        goals = np.load(out / f"{task}_goals.npy")
        assert region_mask(goals, "test", config("dataset")).all()
        for physics in configurations:
            with gzip.open(out / f"{task}_{physics}_trials.json.gz", "rt", encoding="utf-8") as file:
                rows = json.load(file)
            assert len(rows) == len(goals) * len(SEEDS)
            assert {(row["seed"], row["goal_id"]) for row in rows} == {
                (seed, i) for seed in SEEDS for i in range(len(goals))}
            for row in rows:
                np.testing.assert_array_equal(row["goal"], goals[row["goal_id"]])
                for width in (3, 5):
                    history = row["methods"][str(width)]
                    assert 1 <= len(history) <= 5
                    for trial in history:
                        if "action" in trial:
                            assert len(trial["action"]) == 3 * (width + 1)
                        if trial["valid"]:
                            assert trial["j6_deviation_rad"] < .001
                        if task.startswith("far") and trial.get("success", False):
                            assert trial["far_success"] and trial["horizontal_m"] >= .48
            checked_cases += len(rows)
    with h5py.File(source_for("test")) as raw, h5py.File(five_file(out, "test")) as expanded:
        group = expanded["A"]
        libraries = [Library(source, expanded.attrs["control_dt"], "far")
                     for source in (reference_group(raw["A"], group), group)]
        goals = np.load(out / "far_shared_goals.npy")
        support = [[len(lib.neighbors(goal)) for lib in libraries] for goal in goals]
        assert min(min(row) for row in support) >= 2
        assert support == json.loads((out / "far_shared_support.json").read_text(encoding="utf-8"))
    return {"matched_rollout_parents": checked_parents, "matched_label_rows": checked_labels,
            "paired_test_cases": checked_cases}


def p(value):
    return f"{100 * value:.1f}%"


def ci(value):
    lo, hi = value["ci95"]
    return f"{100 * value['effect']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def render(data, results, audit, benchmark, shared_support):
    lines = [
        "# 三关节与五关节甩绳对照", "",
        "三关节组控制 J1–J3、锁定 J4–J6。五关节组控制 J1–J5，J6 锁在复位角。"
        "两组均用三个关节空间关键点及三段时长，动作维度分别为 12 和 18。"
        "新增两轴保留 28 N·m 执行器限矩，并采用 450 N·m/rad 的比例增益与 15 N·m·s/rad 的速度反馈。", "",
        f"从已有轨迹筛选出 {audit['matched_rollout_parents']:,} 个配对动作。"
        "每对使用相同的前三关节关键点和时长，五关节组额外采样 J4、J5。"
        "重标记仅保留两组训练轨迹库都能命中的目标，为每个目标在两组抽取同样数量的成功动作。"
        "Initial CFM 使用相同宽度、批量、70 轮训练和三个种子，"
        "测试沿用上轮普通和远场各 60 个目标，每组最多重采样五次。", "",
        "远场要求同一帧距目标 ≤3 cm、水平伸出 ≥48 cm、弦长 ≥54 cm、"
        "绳端速度 ≥0.8 m/s、离初始绳端 ≥12 cm。标称和末端 +2 g 使用同一组目标。", "",
        f"另取 {len(shared_support)} 个标称远场目标作为共享可达对照。目标选自独立测试库，"
        "两组各至少有两条参考动作，优先匹配成功动作数接近的目标，复用同一组远场 checkpoint。", "",
        "## 数据与仿真", "",
        "| 任务 | 每组训练标签 | 每组验证标签 | 三关节 / 五关节有测试库支持的目标 |",
        "|---|---:|---:|---:|",
    ]
    for task, split in data["labels"].items():
        support = data["workspace"][task]["goals_with_support"]
        lines.append(f"| {TASK_LABEL[task]} | {sum(split['train'].values()):,} | {sum(split['val'].values()):,} | "
                     f"{support[0]} / {support[1]} |")
    raw = data["raw"]["test"]["A"]
    wrist = raw["median_wrist_span_rad"]
    lines.extend(["", f"配对标称测试轨迹中，五关节组实际 J4、J5 的运动范围中位数分别为 "
                  f"{wrist[0]:.3f} 和 {wrist[1]:.3f} rad，J6 最大偏差为 "
                  f"{raw['j6_max_deviation_rad']:.2e} rad。"
                  f"五关节独立基准获得 {benchmark['valid']}/{benchmark['attempts']} 次有效动作，"
                  f"同动作复位重跑的绳端最大偏差为 {benchmark['max_repeat_error_m']:.2e} m。", "",
                  "| 空间覆盖 | 三关节 5 cm 体素 | 五关节 5 cm 体素 | 三关节独有 / 五关节独有 |",
                  "|---|---:|---:|---:|"])
    for task, row in data["workspace"].items():
        a, b = row["voxel_5cm"]
        left, right = row["only"]
        lines.append(f"| {TASK_LABEL[task]} | {a} | {b} | {left} / {right} |")
    lines.extend(["", "体素来自独立标称测试轨迹在空间留出区的活动帧。远场只统计符合形态和速度条件的帧。", "",
                  "## 策略命中率", "",
                  "| 任务 | 环境 | 三关节 SR@1 → SR@5 | 五关节 SR@1 → SR@5 | 五关节减三关节 SR@5，百分点 |",
                  "|---|---|---:|---:|---:|"])
    for task, groups in results.items():
        for name, entry in groups.items():
            ar, br = (entry["pooled"][j]["sr"] for j in ("3", "5"))
            lines.append(f"| {TASK_LABEL[task]} | {PHYSICS_LABEL[name]} | {p(ar[0])} → {p(ar[2])} | "
                         f"{p(br[0])} → {p(br[2])} | {ci(entry['delta_sr5'])} |")
    lines.extend(["", "五次差值的 95% 区间按目标成组重采样，保留同目标下三个种子的配对。"
                  "此表比较相同采样算法下的动作空间。两组训练目标取可达交集，实验之外的独有可达区域另由体素覆盖统计。", "",
                  "| 任务 | 环境 | 三关节候选合规率 | 五关节候选合规率 | 五关节 J4 / J5 运动范围中位数 (rad) |",
                  "|---|---|---:|---:|---:|"])
    for task, groups in results.items():
        for name, entry in groups.items():
            a, b = (entry["pooled"][j] for j in ("3", "5"))
            wrist = b["median_wrist_span_rad"]
            lines.append(f"| {TASK_LABEL[task]} | {PHYSICS_LABEL[name]} | {p(a['valid_proposal_rate'])} | "
                         f"{p(b['valid_proposal_rate'])} | {wrist[0]:.3f} / {wrist[1]:.3f} |")
    negative, positive, uncertain = [], [], []
    for task, groups in results.items():
        for name, entry in groups.items():
            lo, hi = entry["delta_sr5"]["ci95"]
            target = negative if hi < 0 else positive if lo > 0 else uncertain
            target.append(f"{TASK_LABEL[task]}（{PHYSICS_LABEL[name]}）")
    lines.extend(["", "## 结论", ""])
    for cases, statement in (
        (negative, "五次命中率的配对区间支持三关节组更高。"),
        (positive, "五次命中率的配对区间支持五关节组更高。"),
        (uncertain, "五次命中率差值的配对区间包含零。"),
    ):
        if cases:
            lines.extend([f"{'、'.join(cases)}，{statement}", ""])
    lines.append("两组均使用 Initial CFM 重采样。结果对应当前腕部采样范围、18 维关键点表示和配对训练规模。")
    lines.extend(["", "## 复现", "", "```bash",
                  ".venv/Scripts/python.exe -m scripts.benchmark_sim --active-joints 5 --count 100 --out runs/joint_experiment/benchmark5.json",
                  ".venv/Scripts/python.exe -m scripts.joint_experiment.collect --workers 6",
                  ".venv/Scripts/python.exe -m scripts.joint_experiment.prepare",
                  ".venv/Scripts/python.exe -m scripts.joint_experiment.fit --jobs 4",
                  ".venv/Scripts/python.exe -m scripts.joint_experiment.evaluate --workers 6",
                  ".venv/Scripts/python.exe -m scripts.joint_experiment.report",
                  "```", "", "[完整结果](summary.json) · [配对数据统计](data_summary.json) · [审计](audit.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    audit = check(out)
    data, summary, benchmark = [json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
                                for name in ("data_summary", "summary", "benchmark5")]
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    shared = json.loads((out / "far_shared_support.json").read_text(encoding="utf-8"))
    (out / "REPORT.md").write_text(render(data, summary, audit, benchmark["A"], shared), encoding="utf-8")
    print(audit, flush=True)


if __name__ == "__main__":
    main()
