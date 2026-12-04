"""Generate the experiment report from verified local artifacts."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


LABELS = {"random": "随机动作", "mlp": "MLP Regression", "initial": "Initial CFM",
          "resampling": "CFM Resampling", "mlp_refine": "MLP Refinement",
          "refine": "CFM Refinement", "ablate_goal": "目标", "ablate_previous": "目标 + 上次动作",
          "ablate_error": "目标 + 上次动作 + 误差", "shuffled": "完整反馈，轨迹打乱"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _percent(value):
    return f"{value * 100:.1f}%"


def _cm(value):
    return "—" if value is None else f"{value * 100:.2f}"


def _range(effect, unit):
    if effect is None:
        return "—"
    lo, hi = [100 * x for x in effect["ci95"]]
    return f"{100 * effect['estimate']:+.2f} [{lo:+.2f}, {hi:+.2f}] {unit}"


def _mean(metrics, field, index=None):
    values = [row[field] if index is None else row[field][index] for row in metrics]
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def rollout_details(folder, seeds, names, threshold):
    measurement = {name: [] for name in names if name != "A"}
    executions_to_success = {}
    for seed in seeds:
        def load_trials(name):
            path = folder / f"seed{seed}_{name}_trials.json.gz"
            if not path.is_file():
                return {}
            with gzip.open(path, "rt", encoding="utf-8") as file:
                return {row["goal_id"]: row["methods"] for row in json.load(file)}
        def count_executions(name, rows):
            totals = executions_to_success.setdefault(str(seed), {}).setdefault(name, {})
            for methods in rows.values():
                for key, trials in methods.items():
                    counts = totals.setdefault(key, [])
                    for i, trial in enumerate(trials):
                        if trial["error"] is not None and trial["error"] <= threshold:
                            counts.append(sum(row["executed"] for row in trials[:i + 1]))
                            break
        nominal = load_trials("A")
        count_executions("A", nominal)
        for name, samples in measurement.items():
            rows = load_trials(name)
            count_executions(name, rows)
            for i, methods in rows.items():
                trial = methods["initial"][0]
                other = nominal[i]["initial"][0] if i in nominal else None
                if (other is None or other["error"] is None or trial["error"] is None
                        or other["action"] != trial["action"]):
                    continue
                delta = np.asarray(trial["trajectory"]) - np.asarray(other["trajectory"])
                rms = np.sqrt(np.mean(np.sum(delta * delta, axis=1)))
                samples.append((rms, abs(trial["error"] - other["error"])))
    dynamics = {name: (len(samples), *np.median(samples, axis=0)) for name, samples in measurement.items() if samples}
    return dynamics, executions_to_success


def render(summary, audit, benchmark, pilot, overfit=None, validation=None, sensitivity=None,
           augmentation=None):
    seeds = summary["by_seed"]
    test_names = list(next(iter(seeds.values())))
    all_pairs = summary["paired_by_physics"]
    out = [
        "# CFM-IRP 第一阶段仿真实验报告", "",
        f"使用 {len(seeds)} 个训练与评估种子，在每个环境评估 {summary['goal_count']} 个相同的独立测试目标。"
        f"每次动作的最小绳端距离 ≤ {summary['threshold_m']*100:.0f} cm 记为成功。"
        "A 为标称环境，B、C 为训练倍率范围内的独立组合，D、E 为范围外组合。", "",
        "## 仿真和数据", "",
        "| 项目 | 结果 |", "|---|---:|",
        f"| 标称环境有效甩动 | {benchmark['valid']}/{benchmark['attempts']} |",
        f"| 标称环境单进程吞吐量 | {benchmark['rollouts_per_second']:.2f} 条/s |",
        f"| 同一动作复位重跑最大绳端坐标差 | {benchmark['max_repeat_error_m']:.3g} m |",
        f"| 标称环境腕部最大偏差 | {benchmark['max_wrist_error_rad']:.3g} rad |",
        f"| 每个测试目标的最少标称动作支持 | {audit['tests']['minimum_nominal_goal_support']} |",
        f"| 每个测试目标的标称动作支持中位数 | {audit['tests']['median_nominal_goal_support']:.1f} |",
    ]
    for split, field in audit["rollouts"].items():
        good = sum(row["valid"] for row in field.values())
        bad = sum(row["numerical_rejections"] for row in field.values())
        out.append(f"| {split} 有效采集与数值异常 | {good:,} 条有效，{bad:,} 条异常 |")
    for model in ("initial", "refinement"):
        counts = audit[model]
        training = sum(counts["train"].values())
        validation_labels = sum(counts["val"].values())
        out.append(f"| {model} 标签 | {training:,} 条训练，{validation_labels:,} 条验证 |")
    if pilot:
        results = next(iter(pilot["by_seed"].values()))["A"]
        out.extend(["", f"500 条标称调试轨迹上训练的模型，在 {pilot['goal_count']} 个独立验证目标中，"
                    f"随机动作 SR@1 为 {_percent(results['random']['SR'][0])}，"
                    f"Initial CFM 为 {_percent(results['initial']['SR'][0])}。"])
    if overfit:
        out.extend(["", f"小样本拟合使用 6 个真实重标记动作。固定探针噪声下的 CFM 损失"
                    f"从 {overfit['loss_before']:.3f} 降至 {overfit['loss_after']:.3f}，"
                    f"生成的首个有效动作达到 {overfit['hit_3cm']}/6 个训练目标。"])
    if validation:
        initial, random = validation["initial"], validation["random"]
        out.extend(["", f"正式训练后的种子 17 在 {initial['tasks']} 个留出的验证目标上，"
                    f"Initial CFM 的 SR@1 为 {_percent(initial['SR'][0])}，"
                    f"随机有效动作为 {_percent(random['SR'][0])}。"])
    out.extend(["", "## 标称环境基线", "",
                "下表为各训练种子平均值。单次方法各列的累计成功率沿用首轮结果。"
                "误差仅统计至少完成一次有效执行的任务。", "",
                "| 方法 | SR@1 | SR@3 | SR@5 | 首轮平均误差 (cm) | 第 5 轮最佳误差 (cm) | 生成动作有效率 | 成功平均执行次数 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for method, label in list(LABELS.items())[:6]:
        metrics = [by_name["A"][method] for by_name in seeds.values() if "A" in by_name]
        if metrics:
            sr1, sr3, sr5 = [_percent(_mean(metrics, "SR", i)) for i in (0, 2, 4)]
            counts = _mean(metrics, "mean_executions_to_success")
            out.append(f"| {label} | {sr1} | {sr3} | {sr5} | {_cm(_mean(metrics, 'mean_error_m', 0))} | "
                       f"{_cm(_mean(metrics, 'mean_best_error_m', 4))} | "
                       f"{_percent(_mean(metrics, 'valid_action_rate'))} | "
                       f"{f'{counts:.2f}' if counts is not None else '—'} |")
    nominal = [by_name["A"] for by_name in seeds.values() if "A" in by_name]
    if nominal:
        sr1 = _mean([row["initial"] for row in nominal], "SR", 0)
        sr5 = _mean([row["refine"] for row in nominal], "SR", 4)
        rate = _mean([row["initial"] for row in nominal], "valid_action_rate")
        out.extend(["", "方案的工程目标分别为生成动作有效率 90%、标称 SR@1 60%、标称 SR@5 85%。"
                    f"本轮实测分别为 {_percent(rate)}、{_percent(sr1)}、{_percent(sr5)}。"])
    if "A" in summary.get("paired_initial_vs_random_by_physics", {}):
        difference = summary["paired_initial_vs_random_by_physics"]["A"]["sr1_delta"]
        out.extend(["", f"标称环境 Initial CFM 相对随机动作的 SR@1 差值和 95% 区间为 "
                    f"{_range(difference, '百分点')}。"])
    out.extend(["", "## 跨试次反馈与未知动力学", "",
                "Δ 定义为 CFM Refinement 减 CFM Resampling。95% 区间按目标成组重采样，保留同一目标下各训练种子的配对。"
                "最佳误差差值小于零对应 Refinement 的误差更小。"])
    coverage = audit["tests"].get("empirical_coverage_by_physics")
    if coverage:
        counts = "，".join(f"{name} 为 {n}" for name, n in coverage.items())
        out.extend(["", f"每个物理环境各采集 260 条独立随机测试轨迹。被至少一条轨迹到达的测试目标数，{counts}。"])
    out.extend(["",
                "| 环境 | Initial SR@1 | Resampling SR@5 | Refinement SR@5 | Δ SR@5 与 95% CI | Δ 最佳误差与 95% CI |",
                "|---|---:|---:|---:|---:|---:|"])
    for name in test_names:
        groups = [group[name] for group in seeds.values() if name in group]
        rates = [_percent(float(np.mean([g[method]["SR"][k] for g in groups])))
                 for method, k in (("initial", 0), ("resampling", 4), ("refine", 4))]
        sr = _range(all_pairs[name]["sr5_delta"], "百分点")
        err = _range(all_pairs[name]["best_error_delta_m"], "cm")
        out.append(f"| {name} | " + " | ".join(rates) + f" | {sr} | {err} |")
    positive = [n for n in test_names if all_pairs[n]["sr5_delta"]["ci95"][0] > 0]
    negative = [n for n in test_names if all_pairs[n]["sr5_delta"]["ci95"][1] < 0]
    uncertain = [n for n in test_names if n not in positive + negative]
    for names, sentence in ((positive, "配对区间支持 Refinement 的 SR@5 更高。"),
                            (negative, "配对区间支持 Resampling 的 SR@5 更高。"),
                            (uncertain, "配对区间包含零，反馈的独立收益仍待验证。")):
        if names:
            out.extend(["", f"{'、'.join(names)} 环境的{sentence}"])
    if sensitivity:
        out.extend(["", "用相同的首轮动作比较 A 与其余环境，统计轨迹差异和距离变化。", "",
                    "| 环境 | 有效配对 | 绳端轨迹 RMS 差异中位数 (cm) | 目标误差绝对变化中位数 (cm) |",
                    "|---|---:|---:|---:|"])
        for name, (count, trajectory, error) in sensitivity.items():
            out.append(f"| {name} | {count} | {_cm(trajectory)} | {_cm(error)} |")
    out.extend(["", "## 按种子复核 SR@5", "",
                "| 种子 | 环境 | CFM Resampling | CFM Refinement | Refinement 相邻两次误差下降比例 |",
                "|---|---|---:|---:|---:|"])
    for seed, by_name in seeds.items():
        for name, metrics in by_name.items():
            first, second = metrics["resampling"], metrics["refine"]
            improvement = second["improvement_rate"]
            out.append(f"| {seed} | {name} | {_percent(first['SR'][4])} | {_percent(second['SR'][4])} | "
                       f"{_percent(improvement) if improvement is not None else '—'} |")
    out.extend(["", "## 反馈消融", "",
                "| 种子 | 环境 | 条件 | SR@5 | 第 5 轮最佳误差 (cm) |",
                "|---|---|---|---:|---:|"])
    for seed, by_name in seeds.items():
        for name, metrics in by_name.items():
            if "shuffled" not in metrics:
                continue
            for key in ("ablate_goal", "ablate_previous", "ablate_error", "refine", "shuffled"):
                method = metrics[key]
                label = "完整反馈" if key == "refine" else LABELS[key]
                out.append(f"| {seed} | {name} | {label} | {_percent(method['SR'][4])} | "
                           f"{_cm(method['mean_best_error_m'][4])} |")
    out.extend(["", "## 多模态动作", "",
                "每个目标单独生成 50 个动作。路径差异为两两成功动作在 64 帧归一化时间网格上的"
                "三关节角 RMS 差异的平均值。", "",
                "| 种子 | 目标序号 | 通过约束 | 成功 | 路径差异 (rad) |",
                "|---|---:|---:|---:|---:|"])
    for seed, goals in summary["multimodal"].items():
        for i, row in enumerate(goals):
            difference = row["joint_path_pairwise_rms_rad"]
            out.append(f"| {seed} | {i} | {row['valid']}/{row['proposals']} | "
                       f"{row['successes']}/{row['proposals']} | "
                       f"{f'{difference:.3f}' if difference is not None else '—'} |")
    if augmentation:
        out.extend(["", "## 使用 Initial CFM 失败样本继续训练", "",
                    f"种子 17 在训练区域采集 Initial CFM 失败，按相同物理参数在训练轨迹库匹配更优动作。"
                    f"下表使用 {augmentation['goals']} 个留出验证目标。", "",
                    "| 方法 | SR@5 | 第 5 轮最佳误差 (cm) |", "|---|---:|---:|"])
        for method, label in (("resampling", "CFM Resampling"), ("refine", "原离线反馈模型"),
                              ("augmented", "失败样本增强反馈模型")):
            metrics = augmentation["metrics"][method]
            out.append(f"| {label} | {_percent(metrics['SR'][-1])} | {_cm(metrics['mean_best_error_m'][-1])} |")
        delta = augmentation["paired_vs_resampling"]["sr5_delta"]
        out.extend(["", f"增强模型相对重采样的 SR@5 差值和 95% 区间为 {_range(delta, '百分点')}。"])
    out.extend(["", "逐次误差、动作生成耗时、测试目标和生成动作见同目录的 JSON 汇总及压缩轨迹记录。"
                "模型目录包含按验证集损失选择的 checkpoint、训练记录和 TensorBoard 事件。", ""])
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    folder = args.evaluation or args.runs / "evaluation"
    pilot_path = args.runs / "pilot/evaluation/summary.json"
    pilot = _read(pilot_path) if pilot_path.exists() else None
    overfit_path = args.runs / "pilot/overfit_real.json"
    overfit = _read(overfit_path) if overfit_path.exists() else None
    validation_path = args.runs / "seed17/initial/validation_rollouts.json"
    validation = _read(validation_path) if validation_path.exists() else None
    summary_path = folder / "summary.json"
    summary = _read(summary_path)
    dynamics, counts = rollout_details(folder, summary["seeds"], summary["paired_by_physics"], summary["threshold_m"])
    for seed, names in counts.items():
        for name, methods in names.items():
            for method, samples in methods.items():
                summary["by_seed"][seed][name][method]["mean_executions_to_success"] = (
                    float(np.mean(samples)) if samples else None)
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(summary_path)
    augmented_path = args.runs / "seed17/augmented/validation.json"
    augmentation = _read(augmented_path) if augmented_path.exists() else None
    report = render(summary, _read(args.runs / "data_audit.json"),
                    _read(args.runs / "benchmark_nominal.json")["A"], pilot, overfit, validation,
                    dynamics, augmentation)
    (folder / "REPORT.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
