"""Verify the paired experiment and render its Markdown results."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.distance import pdist

from datasets.build_workspace import region_mask
from envs.config import config
from scripts.chain_experiment.evaluate import METHODS, PHYSICS, test_goals
from scripts.chain_experiment.prepare import Library
from scripts.chain_experiment.task import LIMITS, OUT, SETTINGS, THRESHOLD, VARIANTS


NAMES = {"resampling": "Initial CFM 重采样", "paired": "单跳配对 CFM",
         "chain": "CMA 修正链 CFM", "chain_bounded": "CMA 修正链 CFM + 在线限幅"}
DISPLAY_PHYSICS = {"A": "标称 A", "tip_2g": "末端 +2 g"}
DISPLAY_TASK = {"ordinary": "普通", "far": "远场"}
DISPLAY_SPLIT = {"train": "训练", "val": "验证"}


def audit_data(out, task):
    with gzip.open(out / f"{task}_search.json.gz", "rt", encoding="utf-8") as source:
        trials = json.load(source)
    counts = {split: Counter() for split in ("train", "val")}
    for trial in trials:
        ct = counts[trial["split"]]
        ct["starts"] += 1
        ct[trial["start"]] += 1
        assert region_mask(np.array([trial["goal"]]), trial["split"], config("dataset")).item()
        if trial["start"] != "miss":
            continue
        chain = trial["teacher"]
        assert not chain[0]["success"] and len(chain) - 1 == len(trial["paired"])
        assert trial["search_executions"] <= SETTINGS["offline_max_executions"]
        ct["search_executions"] += trial["search_executions"]
        ct["control_executions"] += trial["control_executions"]
        ct["hit_chains"] += chain[-1]["success"]
        ct["hit_chains_within_online_horizon"] += chain[-1]["success"] and len(chain) <= SETTINGS["online_trials"]
        ct["progress_chains"] += len(chain) > 1
        for left, right, control in zip(chain, chain[1:], trial["paired"]):
            assert not left["success"] and right["cost"] < left["cost"]
            assert np.all(np.abs(np.asarray(left["action"]) - right["action"]) <= LIMITS + 1e-9)
            if control is not None:
                assert control["success"]
                ct["edges"] += 1
    with (h5py.File(out / f"{task}_chain.h5") as chain,
          h5py.File(out / f"{task}_paired.h5") as paired):
        for split, ct in counts.items():
            assert set(chain[split]) == set(paired[split])
            packed = 0
            for name in chain[split]:
                first, second = chain[split][name], paired[split][name]
                for key in ("goal", "previous", "trajectory", "error"):
                    np.testing.assert_array_equal(first[key][:], second[key][:])
                assert np.all(np.abs(first["action"][:]) <= LIMITS + 1e-7)
                packed += len(first["action"])
            assert ct["edges"] == packed
    return {split: dict(ct) for split, ct in counts.items()}


def audit_evaluation(out, task):
    goals = test_goals(task, out)
    assert region_mask(goals, "test", config("dataset")).all()
    assert pdist(goals).min() >= .05 - 2e-7
    if task == "far":
        with (np.load(out / "far_test_goals.npz") as test,
              h5py.File(out / "far_test_raw.h5") as raw):
            library = Library(raw["A"], raw.attrs["control_dt"], task)
            assert raw.attrs["split"] == "test"
            support = np.array([len(library.neighbors(goal)) for goal in goals])
            np.testing.assert_array_equal(test["support"], support)
            assert min(support) >= 2 and len(library.actions) == test["reference_actions"].item()
    for physics in PHYSICS:
        with gzip.open(out / f"{task}_{physics}_trials.json.gz", "rt", encoding="utf-8") as source:
            rows = json.load(source)
        assert len(rows) == len(goals) * len(SETTINGS["refinement_seeds"])
        assert len({(r["seed"], r["goal_id"]) for r in rows}) == len(rows)
        for row in rows:
            np.testing.assert_array_equal(row["goal"], goals[row["goal_id"]])
            for method in METHODS:
                series = row["history"][method]
                assert len(series) <= SETTINGS["online_trials"]
                assert series[0] == row["history"]["resampling"][0]
                for trial in series:
                    if task == "far" and trial.get("success"):
                        assert trial["far_success"] and trial["strict_error_m"] <= THRESHOLD
                        assert trial["horizontal_m"] >= SETTINGS["far_horizontal_m"]
                        assert trial["chord_m"] >= SETTINGS["far_chord_m"]
                        assert trial["speed_m_s"] >= SETTINGS["far_speed_m_s"]
                if method == "chain_bounded":
                    assert all(t.get("within_local_bounds", True) for t in series)


def p(value):
    return f"{100 * value:.1f}%"


def ci(result):
    lo, hi = result["ci95"]
    return f"{100 * result['effect']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def mr(value, scale):
    return "—" if value is None else f"{value * scale:.1f}"


def render(data, summaries):
    lines = [
        "# CMA-ES 连续修正链与远场甩绳实验", "",
        "比较两种监督数据。CMA 组使用逐轮实际执行并接受的相邻动作，单跳组从相同的失败状态出发，"
        "在同一物理配置的训练轨迹库中查找动作参数最近且能命中的动作。"
        "两组逐样本共享目标、上次动作、反馈轨迹和误差，差别在于下一个动作的标注方式。"
        "两个 CFM 都输出 12 维动作增量，使用相同架构、训练步数和种子。"
        "两组的反馈轨迹均以腕端为原点、保留世界坐标轴方向。", "",
        f"普通任务按绳端距目标 ≤{100 * THRESHOLD:.0f} cm 判定。远场任务还要求在同一帧满足"
        f"水平伸出 ≥{100 * SETTINGS['far_horizontal_m']:.0f} cm、弦长 ≥{100 * SETTINGS['far_chord_m']:.0f} cm、"
        f"绳端速度 ≥{SETTINGS['far_speed_m_s']:.1f} m/s、离初始绳端位置 ≥{100 * SETTINGS['far_displacement_m']:.0f} cm。"
        "远场目标从 1,000 条独立名义测试轨迹筛选，每个目标至少有两条满足全部条件的参考轨迹。"
        "远场首轮模型单独用远场重标记训练。四种迭代方法在同一任务中共享首轮动作。"
        "首轮消融另对比原模型和远场模型。", "",
        "## 离线搜索和数据", "",
        "| 任务 | 分组 | 初始动作 | 首轮失败 | 有改善的链 | 最终命中的链 | 五轮内命中的链 | 两组配平标签 | CMA 搜索执行 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task in VARIANTS:
        for split, row in data[task].items():
            lines.append(f"| {DISPLAY_TASK[task]} | {DISPLAY_SPLIT[split]} | {row['starts']} | {row['miss']} | {row.get('progress_chains', 0)} | "
                         f"{row.get('hit_chains', 0)} | {row.get('hit_chains_within_online_horizon', 0)} | "
                         f"{row['edges']} | {row['search_executions']:,} |")
    lines.extend(["", "离线 CMA 每步限制关键点关节角变动 ≤0.12 rad、每段时长变动 ≤0.08 s。"
                  "达到预算仍未命中的链保留其已接受的改善步骤。CMA 的仿真调用只用于生成训练资料，"
                  "单跳标签另用训练库轨迹重放验证。在线实验最多五轮，只按运动约束筛选候选。",
                  "", "## 在线效果", "",
                  "各行汇总三个种子，每个种子使用同一组 60 个目标。"
                  "远场的位置命中允许姿态条件不成立，因此可与严格命中率并列看。",
                  "", "| 任务 | 环境 | 方法 | SR@1 | SR@5 | 五轮位置命中 | 局部步长合规 | 命中水平伸出中位数 (cm) |",
                  "|---|---|---|---:|---:|---:|---:|---:|"])
    for task in VARIANTS:
        for physics, section in summaries[task].items():
            for method in METHODS:
                row = section["pooled"][method]
                step = row["measured_steps"]
                lines.append(f"| {DISPLAY_TASK[task]} | {DISPLAY_PHYSICS[physics]} | {NAMES[method]} | {p(row['sr'][0])} | "
                             f"{p(row['sr'][-1])} | {p(row['geometric_hit_at_5'])} | "
                             f"{p(row['within_local_bounds']/step) if step else '—'} | {mr(row['median_hit_horizontal_m'], 100)} |")
    lines.extend(["", "## 配对差值", "",
                  "差值按同一目标和种子计算。区间按目标成组 bootstrap，保留同目标下三个种子的配对。",
                  "", "| 任务 | 环境 | CMA 链减单跳 SR@5 | CMA 链减重采样 SR@5 | CMA 限幅减不限幅 SR@5 |",
                  "|---|---|---:|---:|---:|"])
    for task in VARIANTS:
        for name, row in summaries[task].items():
            pairs = row["paired_effects"]
            lines.append(f"| {DISPLAY_TASK[task]} | {DISPLAY_PHYSICS[name]} | {ci(pairs['chain_vs_paired'])} | "
                         f"{ci(pairs['chain_vs_resampling'])} | {ci(pairs['bounded_chain_vs_unbounded'])} |")
    lines.extend(["", "单位为百分点，括号为 95% 区间。", "",
                  "| 任务 | 环境 | 共同首轮失败且仿真有效的案例数 | CMA 链减单跳的后续命中差值 |",
                  "|---|---|---:|---:|"])
    for task in VARIANTS:
        for name, row in summaries[task].items():
            missed = row["paired_effects"]["chain_vs_paired_after_initial_miss"]
            lines.append(f"| {DISPLAY_TASK[task]} | {DISPLAY_PHYSICS[name]} | {missed['tasks']} | {ci(missed)} |")
    lines.extend(["",
                  "| 远场首轮对照 | 原 Initial CFM 严格 SR@1 | 远场 Initial CFM 严格 SR@1 | 差值及区间 |",
                  "|---|---:|---:|---:|"])
    for name, row in summaries["far"].items():
        lines.append(f"| {DISPLAY_PHYSICS[name]} | {p(row['pooled']['ordinary_initializer']['sr'][0])} | "
                     f"{p(row['pooled']['resampling']['sr'][0])} | "
                     f"{ci(row['paired_effects']['far_initializer_vs_ordinary_sr1'])} |")
    lines.extend(["", "## 结论", ""])
    for task, label in (("ordinary", "普通任务"), ("far", "远场任务")):
        for name, row in summaries[task].items():
            effect = row["paired_effects"]["chain_vs_paired"]
            lo, hi = effect["ci95"]
            statement = ("区间支持 CMA 修正链优于单跳配对。" if lo > 0 else
                         "区间支持单跳配对优于 CMA 修正链。" if hi < 0 else
                         "区间包含零，现有样本无法确认哪种标签的命中率更高。")
            lines.append(f"{label}（{DISPLAY_PHYSICS[name]}）的{statement}")
    negative = [row["paired_effects"]["chain_vs_resampling"]["ci95"][1] < 0
                for groups in summaries.values() for row in groups.values()]
    if all(negative):
        lines.extend(["", "四组条件中，CMA 修正链相对重采样的差值区间均低于零。"])
    a = summaries["ordinary"]["A"]["pooled"]
    f = summaries["far"]["A"]["pooled"]
    lines.extend(["", f"标称条件下，CMA 链模型的相邻最大关节角变化中位数为 "
                  f"{a['chain']['median_joint_step_rad']:.3f} rad，单跳模型为 "
                  f"{a['paired']['median_joint_step_rad']:.3f} rad。"
                  f"同一 CMA 链方法在普通命中和严格远场命中时，水平伸出量中位数分别为 "
                  f"{mr(a['chain']['median_hit_horizontal_m'], 100)} cm 和 "
                  f"{mr(f['chain']['median_hit_horizontal_m'], 100)} cm。"])
    lines.extend(["",
                  "本轮 CMA 标签与单跳标签使用相同反馈，因而可检验数据轨迹连续性及其伴随的局部标签分布。"
                  "它们分别由局部搜索和可达库检索获得，实验没有独立控制标签的目标距离与生成机制。"
                  "普通与远场使用不同目标集和首轮模型，任务间成功率用于描述各自难度。"
                  "末端配重环境使用同一批标称参考目标，未逐个以独立轨迹库确认加重后的可达性。", "",
                  "## 复现", "",
                  "CMA 搜索使用本机已有的 pycma 4.6.0（Python 包 `cma`）。", "",
                  "```bash",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.prepare",
                  ".venv/Scripts/python.exe -m datasets.collect_rollouts --split test --physics A --per-physics 1000 --workers 4 --out runs/chain_experiment/far_test_raw.h5",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.prepare --far-test-raw runs/chain_experiment/far_test_raw.h5",
                  ".venv/Scripts/python.exe -m scripts.train_initial --dataset runs/chain_experiment/far_initial.h5 --out runs/chain_experiment/far_initial --epochs 45 --batch-size 256 --threads 2",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.collect ordinary --workers 4",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.collect far --workers 4",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.fit ordinary",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.fit far",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.evaluate ordinary",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.evaluate far",
                  ".venv/Scripts/python.exe -m scripts.chain_experiment.report",
                  "```", "",
                  "[普通任务汇总](ordinary_summary.json) · [远场任务汇总](far_summary.json) · [数据和评估审计](audit.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    audits, summaries = {}, {}
    for task in VARIANTS:
        audits[task] = audit_data(args.out, task)
        audit_evaluation(args.out, task)
        summaries[task] = json.loads((args.out / f"{task}_summary.json").read_text(encoding="utf-8"))
    (args.out / "audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    (args.out / "REPORT.md").write_text(render(audits, summaries), encoding="utf-8")
    print("Matched training edges, far scoring and held-out trial budgets verified.", flush=True)


if __name__ == "__main__":
    main()
