"""Produce the v3 report from completed measurements."""

import argparse
from pathlib import Path

from scripts.diagnosis_v3.common import OUT, read
from scripts.diagnosis_v3.phase1 import METHODS


DISPLAY = dict(zip(METHODS, ("均匀残差", "高斯残差", "扩量增量 CFM", "成功链增量 CFM",
                            "完整动作 CFM 有局部限幅", "完整动作 CFM 无局部限幅", "CMA-ES"), strict=True))


def cm(value):
    return "—" if value is None else f"{100*value:.2f}"


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def phase1(folder):
    metrics = read(folder / "phase1/metrics.json")
    methods = metrics["methods"]
    lines = [
        "## Phase 1 · 候选生成、排序和越界", "",
        "使用 100 个不同目标的首次甩绳失败状态，普通和远场来源各 50 个。"
        "目标从已有的空间验证划分中抽取，并与扩量库中的目标去重。"
        "各 CFM 采用种子 17 的现成权重，成功链增量与完整动作均取 522 轮。"
        "随机残差和 CFM 每个状态生成 32 条候选；CMA-ES 的预算是每个状态实际执行 32 次。"
        "已核对 100 个目标与默认增量及成功链 CFM 的训练、验证标签均无重合。"
        "所有候选都逐个尝试规划，规划通过后执行 MuJoCo。", "",
        "Critic 从实际提交的动作减去上次动作得到残差，用自身 checkpoint 的条件统计量和固定物理限幅归一化。"
        "随机选择和 Critic 选择都基于可规划集合。Oracle 用真实回放选最小距离的动作，"
        "排序相关与 MAE 仅使用有有效物理响应的候选，Regret 是 Oracle 改善减实际选中动作改善。"
        "随机对照同时报告固定种子抽取结果和对候选均匀抽取的期望。", "",
        "| 生成器 | 合规执行 / 提案 | 越界 / 提案 | 实际随机命中 | 随机命中期望 | Critic 命中 | Oracle 命中 | Oracle 改善 (cm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in methods.items():
        lines.append(f"| {DISPLAY[key]} | {row['executions']}/{row['attempts']} | {row['out']}/{row['attempts']} | "
                     f"{row['random_hit']}/100 | {percent(row['random_hit_expected'])} | {row['critic_hit']}/100 | "
                     f"{row['oracle_hit']}/100 | {cm(row['oracle_gain_m'])} |")
    lines.extend(["", "| 生成器 | 改善 MAE (cm) | 界内 / 界外 MAE (cm) | 平均 Spearman | Critic 实际改善 (cm) |"
                  " Regret (cm) | Critic 严格优于随机 | Critic 越界首选 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for key, row in methods.items():
        spearman = f"{row['spearman']:.3f}" if row["spearman"] is not None else "—"
        lines.append(f"| {DISPLAY[key]} | {cm(row['mae_m'])} | {cm(row['mae_in_m'])} / {cm(row['mae_out_m'])} | "
                     f"{spearman} | {cm(row['critic_gain_m'])} | {cm(row['regret_m'])} | "
                     f"{percent(row['critic_beats_random'])} | {row['critic_selected_out']}/100 |")
    global_actions = methods["G6_absolute_global"]
    lines.extend(["", f"完整无局部限幅组有 {global_actions['empirical_out']}/{global_actions['attempts']} 条"
                  "超过扩量 Critic 训练候选的逐维最小值或最大值。表中越界统计同时使用约定的物理限幅。"])
    lines.extend(["", "Oracle 命中率相对高斯残差的配对变化，区间按失败状态重采样。", ""])
    for key, row in metrics["oracle_vs_gaussian"].items():
        low, high = row["ci95"]
        lines.append(f"- {DISPLAY[key]} {100*row['mean']:+.1f} 个百分点，95% 区间 [{100*low:+.1f}, {100*high:+.1f}]。")
    chains = folder / "phase1/archived_chains.json"
    if chains.exists():
        audit = read(chains)
        lines.extend(["", f"原 CMA-ES 训练归档中，{audit['failure_chains']} 条链最终未命中。"
                      f"其中 {audit['failure_chains_with_improvement']} 条至少有一步改善 1 mm，"
                      f"共 {audit['failure_improving_steps']} 个有效改善步骤，中位改善 {cm(audit['failure_median_improvement_m'])} cm。"
                      "筛选最终命中链时会舍弃这些步骤。[归档链审计](phase1/archived_chains.json)"])
    lines.extend(["", "[固定失败状态](phase1/contexts.json.gz) · [逐候选回放](phase1/replay.json.gz) · [统计](phase1/metrics.json)", ""])
    return lines


def conclusions(folder):
    p1 = read(folder / "phase1/metrics.json")["methods"]
    native, gaussian, expert = (p1[key] for key in ("G3_expanded_delta", "G2_gaussian", "G7_cma"))
    global_actions = p1["G6_absolute_global"]
    lines = ["## 实测结论", "",
             f"- 100 个独立失败状态上，扩量增量 CFM 和高斯随机的 Oracle 分别命中 "
             f"{native['oracle_hit']} 和 {gaussian['oracle_hit']} 次，CMA-ES 命中 {expert['oracle_hit']} 次。"
             f"原 Critic 在扩量 CFM 候选中选中 {native['critic_hit']} 次。",
             f"- 完整动作放开局部限幅后，{global_actions['out']}/{global_actions['attempts']} 条候选越界。"
             f"越界候选的物理改善预测 MAE 为 {cm(global_actions['mae_out_m'])} cm，"
             f"界内为 {cm(global_actions['mae_in_m'])} cm。"]
    path = folder / "phase3/closed_loop.json"
    if path.exists():
        section = read(path)["methods"]
        lines.append(f"- 使用策略到达的失手数据重训 CFM 和 Critic 后，验证四修累计命中为 "
                     f"{section['both']['four_hits']}/100，聚合前为 {section['before']['four_hits']}/100。")
    path = folder / "phase4/evaluation_summary.json"
    if path.exists():
        data = read(path)
        for name, label in (("A", "标称绳"), ("tip_2g", "末端加 2 g")):
            rows = data[name]["methods"]
            baseline, cfm, cem, wrong = (rows[key] for key in ("deployed", "cfm", "cem", "wrong"))
            lines.append(f"- {label}的 SR@5 分别为原部署 {baseline['five_hits']}/{baseline['cases']}，"
                         f"聚合后 {cfm['five_hits']}/{cfm['cases']}，CEM {cem['five_hits']}/{cem['cases']}，"
                         f"替换轨迹反馈 {wrong['five_hits']}/{wrong['cases']}。")
    return [*lines, ""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    lines = ["# 五关节甩绳诊断 v3 实测", "", *conclusions(args.out), *phase1(args.out)]
    for name in ("phase2", "phase3", "phase4"):
        section = args.out / name / "RESULTS.md"
        if section.exists():
            lines.extend(section.read_text(encoding="utf-8").splitlines())
            lines.append("")
        if name == "phase3" and section.exists() and (args.out / name / "state_shift.json").exists():
            shift = read(args.out / name / "state_shift.json")
            values = shift["complete_miss_mean_cost_m"]
            lines.extend(["### 策略到达的状态", "",
                          f"在 {shift['complete_miss_paths']} 个有效执行五次且全失败的目标上，"
                          f"同一批目标首轮平均距离为 {100*values[0]:.2f} cm，第五轮为 {100*values[-1]:.2f} cm。"
                          f"其中 {shift['complete_miss_final_worse_than_start']} 个目标第五轮比首轮更远。"
                          "这组统计只描述五次均失败的轨迹。[逐轮状态分布](phase3/state_shift.json)", ""])
            comparison = read(args.out / "phase3/closed_loop.json")["choices"]
            previous_runs = read(args.out / "phase2/critics/selection.json")["results"]
            updated_runs = read(args.out / "phase3/ranked/selection.json")["results"]
            old = next(row["metrics"]["G6_absolute_global"] for row in previous_runs
                       if row["path"] == comparison["before"][1])
            new = next(row["metrics"]["G6_absolute_global"] for row in updated_runs
                       if row["path"] == comparison["both"][1])
            lines.extend([f"对 Phase 1 同一批完整无局部限幅候选，加入策略候选后，排序 Critic 的首选命中从 "
                          f"{old['hits']}/100 变为 {new['hits']}/100，Spearman 从 {old['spearman']:.3f} "
                          f"变为 {new['spearman']:.3f}，Regret 从 {cm(old['regret_m'])} 变为 "
                          f"{cm(new['regret_m'])} cm。[聚合 Critic 候选评估](phase3/ranked/selection.json)", ""])
    if (args.out / "phase4/RESULTS.md").exists():
        lines.extend(["## 复现", "", "在项目根目录使用已有的虚拟环境。续跑时复用已经写入的回放、数据和权重。", "",
                      "```bash",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.phase1",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.label_audit",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.data",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.fit",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.ranking",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.phase2",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.phase3",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.state_shift",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.phase4",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v3.report",
                      "```", ""])
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
