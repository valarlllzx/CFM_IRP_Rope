"""Render the phase checkpoints and final v2 diagnostic report."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from scripts.diagnosis_v2.common import LIMITS, OUT, TASKS, V1, read, write
from scripts.diagnosis_v2.evaluate import METHODS
from scripts.diagnosis_v2.search_audit import SPACES


LABEL = {"ordinary": "普通", "far": "原远场", "far_shared": "共享远场", "A": "标称 A",
         "tip_2g": "末端 +2 g", "resampling": "Initial CFM 重采样", "random": "随机残差",
         "mlp": "MLP 残差", "v1": "Refinement CFM v1", "v2": "Refinement CFM v2",
         "critic": "CFM v2 + Critic"}


def percent(value):
    return f"{100*value:.1f}%"


def interval(value):
    lo, hi = value["ci95"]
    return f"{100*value['effect']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"


def average(values):
    return float(np.mean(values)) if len(values) else None


def cm(value):
    return "—" if value is None else f"{100*value:.2f}"


def phase1(root):
    folder = root / "phase1"
    expert = read(folder / "expert.json")
    oracle = read(folder / "oracle.json.gz")
    normalization = read(folder / "normalization.json")
    overfit = read(folder / "overfit.json")
    sensitivity = read(folder / "sensitivity.json")
    mlp = read(folder / "mlp/summary.json")
    v1 = read(V1 / "summary.json")
    lines = [
        "## Phase 1　现有模型诊断", "",
        "专家回放使用原五关节训练链和验证链，以完全相同的目标、复位和物理环境重执行。"
        "表中的改善依据实际任务代价。远场沿用完整联合条件。", "",
        "| 任务 | 分组 | 重放边 | 改善 | 修正后命中 | 代价与原记录一致 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for task, groups in expert.items():
        for fold, row in groups.items():
            lines.append(f"| {LABEL[task]} | {fold} | {row['edges']} | {row.get('improved',0)} | "
                         f"{row.get('hit',0)} | {row.get('exact_cost',0)} |")
    lines.extend(["", "直接回归使用与原 CFM 相同的 509 条普通训练转移和 729 条远场训练转移、"
                  "三个随机种子和相同首轮动作。", "",
                  "| 任务 | 环境 | 重采样 SR@5 | 原 CFM SR@5 | 原数据 MLP SR@5 |",
                  "|---|---|---:|---:|---:|"])
    for task, groups in mlp.items():
        for physics, row in groups.items():
            lines.append(f"| {LABEL[task]} | {LABEL[physics]} | {percent(row['resampling']['sr'][-1])} | "
                         f"{percent(v1[task][physics]['refinement']['sr'][-1])} | "
                         f"{percent(row['refinement']['sr'][-1])} |")
    lines.extend(["", "小样本实验从不同执行链各取一个历史状态，使用全训练集的归一化尺度。"
                  "表中为实际 MuJoCo 回放的平均任务代价，CFM 最优从同一上下文的 20 个随机样本选出。", "",
                  "| 任务 | 独立历史 | 原失败 (cm) | 专家 (cm) | MLP (cm) | CFM 候选平均 (cm) | CFM 最优 (cm) | MLP / CFM 固定探针损失 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for task, groups in overfit.items():
        for n, row in groups.items():
            cases = row["cases"]
            prev = [r["previous_cost_m"] for r in cases]
            next_ = [r["expert_cost_m"] for r in cases]
            reg = [r["mlp"]["cost_m"][0] for r in cases if r["mlp"]["valid"]]
            averages = [np.mean(r["refine"]["cost_m"]) for r in cases if r["refine"]["valid"]]
            best = [min(r["refine"]["cost_m"]) for r in cases if r["refine"]["valid"]]
            losses = row["losses"]
            lines.append(f"| {LABEL[task]} | {n} | {cm(average(prev))} | {cm(average(next_))} | "
                         f"{cm(average(reg))} | {cm(average(averages))} | {cm(average(best))} | "
                         f"{losses['mlp'][0]:.3f}→{losses['mlp'][1]:.3f} / "
                         f"{losses['refine'][0]:.3f}→{losses['refine'][1]:.3f} |")
    lines.extend(["", "Oracle 和专家另使用 50 个独立测试首轮失败。Improvement@1 按首个原始候选计，"
                  "搜索代价至少下降 1 mm 视为改善。专家每个历史状态最多使用 32 次实际执行。", "",
                  "| 任务 | 失败状态 | Improvement@1 / @8 / @32 | 首个合规命中 | Oracle 命中 @32 | CMA 命中 | Oracle 减专家代价 (cm) | 限幅候选比例 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for task in TASKS:
        group = [r for r in oracle if r["task"] == task]
        rates = [percent(np.mean([r[k] for r in group])) for k in ("improvement1", "improvement8", "improvement32")]
        gaps = [r["oracle_best_cost_m"] - r["teacher_best_cost_m"] for r in group
                if r["oracle_best_cost_m"] is not None and r["teacher_best_cost_m"] is not None]
        lines.append(f"| {LABEL[task]} | {len(group)} | {' / '.join(rates)} | "
                     f"{sum(r['first_valid_hit'] for r in group)}/{len(group)} | "
                     f"{sum(r['oracle_hit32'] for r in group)}/{len(group)} | "
                     f"{sum(r['teacher_hit32'] for r in group)}/{len(group)} | {cm(average(gaps))} | "
                     f"{percent(normalization[task]['clipped_fraction'])} |")
    lines.extend(["", "| 任务 | 限幅角度 RMS 改变量 (rad) | 限幅时长 RMS 改变量 (s) | 运动约束拒绝率 | 轨迹逐维标准差范围 (m) |",
                  "|---|---:|---:|---:|---:|"])
    for task, row in normalization.items():
        scale = row["scales"]["trajectory"]["p0_50_100_std"]
        lines.append(f"| {LABEL[task]} | {row['rms_angle_shift_rad']:.5f} | {row['rms_time_shift_s']:.5f} | "
                     f"{percent(row['kinematic_rejection_rate'])} | {scale[0]:.2g}–{scale[-1]:.2g} |")
    lines.extend(["", "关节敏感性使用 100 个相同首轮失败，普通和远场各 50 个。"
                  "每个历史状态和子空间最多执行 24 次局部 CMA 搜索。J4、J5 在低维修正中保留上一次动作设定。", "",
                  "| 任务 | 子空间 | 命中 /50 | 平均最佳改善 (cm) | 命中时平均搜索调用 |",
                  "|---|---|---:|---:|---:|"])
    for task in TASKS:
        for name in SPACES:
            rows = [r for r in sensitivity if r["task"] == task and r["space"] == name]
            gain = [r["initial_cost_m"] - r["best_cost_m"] for r in rows if r["best_cost_m"] is not None]
            calls = [r["calls_to_hit"] for r in rows if r["hit"]]
            lines.append(f"| {LABEL[task]} | {name} | {len(calls)}/{len(rows)} | {cm(average(gain))} | "
                         f"{np.mean(calls):.1f} |" if calls else
                         f"| {LABEL[task]} | {name} | 0/{len(rows)} | {cm(average(gain))} | — |")
    lines.extend(["", "旧标签的物理重放一致，64 个历史状态时两类模型都能在训练样本上接近专家代价。"
                  "同数据下 MLP 的留出命中率低于 CFM，本轮将 MLP 保留为对照，并按计划扩充候选监督。"
                  "24 次搜索下 12 维子空间的命中数接近或超过 18 维，后续模型沿用 18 维以保持与现有 CFM 的受控比较。", "",
                  "[专家回放](phase1/expert.json) · [过拟合回放](phase1/overfit.json) · "
                  "[Oracle](phase1/oracle.json.gz) · [按维度的归一化审计](phase1/normalization.json) · "
                  "[关节敏感性](phase1/sensitivity.json) · [MLP 评估](phase1/mlp/summary.json)", ""])
    return lines


def phase2(root):
    lines = ["## Phase 2　候选物理响应与一对多标签", "",
             "从已生成的链抽取历史失败状态，重放归档的全部候选以恢复实测轨迹，再补到至少 32 次物理执行。"
             "保留合法但结果变差的候选，以及未执行的运动约束拒绝。"
             "每个状态按命中、实际改善量和标准化动作距离筛选最多 8 个 CFM 正标签，"
             "Critic 使用所有有有效响应的候选。普通任务先完成数据构造审计，再采远场。", "",
             "| 任务 | 分组 | 历史状态 / 独立执行链 | 物理执行 | 来自旧归档 | 有效响应 | 多标签状态 | CFM 正标签 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task in TASKS:
        with h5py.File(root / "phase2" / f"{task}_bank.h5") as bank:
            episodes = {split: set(group["states/episode_id"][:]) for split, group in bank.items()}
            assert not episodes["train"] & episodes["val"]
            for split, row in read(root / "phase2" / f"{task}_audit.json").items():
                states, candidates = bank[split]["states"], bank[split]["candidates"]
                ids, valid = candidates["context_id"][:], candidates["valid"][:]
                delta = candidates["candidate_delta"][:]
                assert np.all(np.abs(delta) <= LIMITS + 1e-8)
                np.testing.assert_allclose(states["previous_action"][:][ids] + delta,
                                           candidates["candidate_action"][:], atol=2e-7)
                np.testing.assert_allclose(states["previous_cost"][:][ids][valid] - candidates["candidate_cost"][:][valid],
                                           candidates["improvement"][:][valid], atol=1e-10)
                assert np.all(np.isfinite(candidates["candidate_trajectory"][:][valid]))
                assert np.all(valid[candidates["positive"][:]])
                lines.append(f"| {LABEL[task]} | {split} | {row['contexts']} / {len(episodes[split])} | "
                             f"{row['executions']:,} | {row['replayed_executions']:,} | {row['valid']:,} | "
                             f"{row['contexts_with_multiple']} | {row['positives']:,} |")
    lines.extend(["", "[普通候选库](phase2/ordinary_bank.h5) · [远场候选库](phase2/far_bank.h5)", ""])
    return lines


def phase3(root):
    selection = read(root / "phase3/representation_selection.json")
    lines = ["## Phase 3　动作尺度、轨迹特征、训练与 Critic", "",
             "A_z 使用原统计尺度，A_delta 仅固定 18 维增量尺度。"
             "A、B、C、D 都固定增量尺度并按标称绳长处理轨迹位置。"
             "B 使用初始腕端原点，C 加入腕端位置，D 使用绳端、腕端和腕端姿态。"
             "B6 在远场增加与代价时刻对齐的水平伸展、弦长和速度缺口。"
             "以下对照固定种子 17，各表示保留 30/60/120 轮 checkpoint，在 32 个验证状态模拟一次修正后选权重。", "",
             "| 任务 | 表示 | 最佳轮次 | 验证命中 /32 | 改善比例 | 平均改善 (cm) |",
             "|---|---|---:|---:|---:|---:|"]
    rows = selection["validation"]
    for task in TASKS:
        variants = list(dict.fromkeys(row["variant"] for row in rows if row["task"] == task))
        for variant in variants:
            best = max((r for r in rows if r["task"] == task and r["variant"] == variant),
                       key=lambda r: (r["hits"], r["mean_improvement_m"], -r["epoch"]))
            lines.append(f"| {LABEL[task]} | {variant} | {best['epoch']} | {best['hits']} | "
                         f"{percent(best['improvement_rate'])} | {cm(best['mean_improvement_m'])} |")
    lines.extend(["", f"后续全种子训练选用普通 {selection['variants']['ordinary']}、远场 {selection['variants']['far']}。"
                  "CFM 和 MLP 权重依据独立验证状态的实际命中数和平均改善选取。Critic 同时拟合改善量和成功标记，"
                  "排序依据预测改善量，权重按验证候选分组的实际排序改善选取。", "",
                  "| 任务 | Critic 训练候选/种子 | 验证状态数 | 三种子平均验证改善 (cm) | 三种子平均 Oracle 差距 (cm) |",
                  "|---|---:|---:|---:|---:|"])
    for task in TASKS:
        fits = [read(root / "phase3/critics" / task / f"seed{seed}" / "metrics.json") for seed in (17, 31, 75)]
        lines.append(f"| {LABEL[task]} | {fits[0]['train_candidates']} | {fits[0]['contexts']} | "
                     f"{cm(average([row['mean_improvement_m'] for row in fits]))} | "
                     f"{cm(average([row['mean_oracle_regret_m'] for row in fits]))} |")
    lines.extend(["", "[表征选择](phase3/representation_selection.json) · [全部模型选择记录](phase3/model_selection.json)", ""])
    return lines


def phase4(root, second_attempt):
    data = read(root / "phase4/summary.json")
    lines = ["## Phase 4　五次物理执行比较", "",
             "报告同一目标和种子下最多五轮，保持首轮一致。改进率与平均改善按相邻两个有效执行计算。"
             "候选排序只使用实际执行前可用的动作和观测。已有重采样和 v1 复用此前执行记录，"
             "决策耗时另在种子 17 的一组相同失败状态上复算。表中时间计候选生成、约束检查和评分。", "",
             "| 任务 | 环境 | 方法 | SR@1/3/5 | 改善率 | 平均改善 (cm) | 最佳代价 (cm) | 提案有效率 | 决策中位数 (ms) | 物理执行 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for task, groups in data.items():
        for physics, row in groups.items():
            for method in METHODS:
                m = row["methods"][method]
                time = "—" if m["median_decision_ms"] is None else f"{m['median_decision_ms']:.2f}"
                lines.append(f"| {LABEL[task]} | {LABEL[physics]} | {LABEL[method]} | "
                             f"{' / '.join(percent(v) for v in m['sr'])} | {percent(m['improvement_rate'])} | "
                             f"{cm(m['mean_improvement_m'])} | {cm(m['best_cost_m'])} | "
                             f"{percent(m['valid_proposal_rate'])} | {time} | {m['executions']} |")
    lines.extend(["", "| 任务 | 环境 | v2 减 v1 SR@5 | Critic 减 v2 SR@5 | Critic 减重采样 SR@5 |",
                  "|---|---|---:|---:|---:|"])
    for task, groups in data.items():
        for physics, row in groups.items():
            lines.append(f"| {LABEL[task]} | {LABEL[physics]} | {interval(row['v2_vs_v1'])} | "
                         f"{interval(row['critic_vs_v2'])} | {interval(row['critic_vs_resampling'])} |")
    lines.extend(["", "配对差值为百分点，按目标成组 bootstrap，括号为 95% 区间。", "",
                  "共同的首轮失败之后，v2 与 Critic 看到相同反馈，并产生同一批候选。"
                  "只比较第二轮都完成有效仿真的案例，可以将候选排序与后续轨迹差异分开。", "",
                  "| 任务 | 环境 | 共同第二轮有效 | Critic 换了动作 | v2 / Critic 命中 | Critic 较首个合规的平均代价改善 (cm) |",
                  "|---|---|---:|---:|---:|---:|"])
    for task, groups in second_attempt.items():
        for physics, rank in groups.items():
            lines.append(f"| {LABEL[task]} | {LABEL[physics]} | {rank['paired']} | {rank['changed']} | "
                         f"{rank['v2_hits']} / {rank['critic_hits']} | {cm(rank['mean_improvement_m'])} |")
    lines.extend(["",
                  "| 单步离线参考 | v1 Oracle 命中 /25 | v2 Oracle 命中 /25 | CMA 专家命中 /25 | v2 Oracle / CMA 物理执行 |",
                  "|---|---:|---:|---:|---:|"])
    offline = read(root / "phase4/oracle.json")
    for task in TASKS:
        rows = [row for row in offline if row["task"] == task]
        hits = [sum(r[key] for r in rows) for key in ("v1_hit32", "v2_hit32", "teacher_hit32")]
        calls = [sum(r[key] for r in rows) for key in ("v2_executions", "teacher_executions")]
        lines.append(f"| {LABEL[task]} | {hits[0]}/25 | {hits[1]}/25 | {hits[2]}/25 | {calls[0]} / {calls[1]} |")
    lines.extend(["", "Oracle 与 CMA 均为额外回放的单步参考，使用 Phase 1 的相同 50 个测试失败状态。", "",
                  "## 结果判断", "",
                  "普通标称任务中，Critic 将 v2 五次命中率从 10.0% 提升到 18.3%，"
                  "配对差为 +8.3 个百分点，95% 区间为 [+2.8, +13.9]。"
                  "与重采样的差值区间仍包含零。扩充候选监督本身在同一普通任务的五次命中率维持 10.0%，"
                  "单步 Oracle 则从 8/25 增到 11/25。", "",
                  "在相同的第二轮候选上，Critic 在五组条件中都降低了平均代价。"
                  "原远场标称环境中，Critic 的五次命中率从 v2 的 6.1% 降至 2.2%。"
                  "远场的代价改善会受速度与伸展缺口影响，单步降低代价和跨过联合命中门槛需要分别评估。"
                  "原远场 v2 Oracle 与 v1 同为 1/25，当前这批候选中可供筛选的命中动作仍很少。", "",
                  "[五轮比较](phase4/summary.json) · [扩展数据 Oracle](phase4/oracle.json)", ""])
    return lines


def verify_phase4(root):
    result = read(root / "phase4/summary.json")
    pairs = executions = oracle_calls = 0
    ranking = {}
    for task, environments in result.items():
        ranking[task] = {}
        for name, record in environments.items():
            path = f"{task}_{name}_trials.json.gz"
            rows, prior = read(root / "phase4" / path), read(V1 / path)
            assert len(rows) == len(prior)
            gains, changed, first_hits, critic_hits = [], 0, 0, 0
            for row, original in zip(rows, prior):
                assert row["goal_id"] == original["goal_id"] and row["goal"] == original["goal"]
                assert row["seed"] == original["seed"]
                assert row["methods"]["resampling"] == original["resampling"]
                assert row["methods"]["v1"] == original["refinement"]
                first = original["resampling"][0]
                for label in METHODS:
                    history = row["methods"][label]
                    assert 1 <= len(history) <= 5
                    executions += sum(t["executed"] for t in history)
                    assert sum(t["executed"] for t in history) <= 5
                    assert history[0].get("success", False) == first.get("success", False)
                    if history[0]["valid"]:
                        assert history[0]["action"] == first["action"]
                a, b = row["methods"]["v2"], row["methods"]["critic"]
                if (first["valid"] and not first["success"] and len(a) > 1 and len(b) > 1
                        and a[1]["valid"] and b[1]["valid"]):
                    gains.append(a[1]["cost"] - b[1]["cost"])
                    changed += a[1]["action"] != b[1]["action"]
                    first_hits += a[1]["success"]
                    critic_hits += b[1]["success"]
                pairs += 1
            assert all(m["tasks"] == len(rows) for m in record["methods"].values())
            ranking[task][name] = {"paired": len(gains), "changed": changed, "v2_hits": first_hits,
                                   "critic_hits": critic_hits, "mean_improvement_m": average(gains)}
    oracle = read(root / "phase4/oracle.json")
    assert len(oracle) == 50
    oracle_calls = sum(r["v2_executions"] + r["teacher_executions"] for r in oracle)
    return {"matched_goal_seed_environment_cases": pairs, "deployment_executions_including_cached": executions,
            "offline_oracle_v2_and_teacher_executions": oracle_calls, "matched_second_attempt": ranking}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--phase1-only", action="store_true")
    args = parser.parse_args()
    lines = ["# 诊断 v2 执行报告", "",
             "沿用五关节执行器，J6 固定。本轮先诊断旧数据和模型，再扩大候选监督、验证物理尺度与轨迹输入，最后比较线上策略。", ""]
    lines += phase1(args.out)
    if not args.phase1_only:
        audit = verify_phase4(args.out)
        lines += phase2(args.out) + phase3(args.out) + phase4(args.out, audit["matched_second_attempt"])
        write(args.out / "audit.json", audit)
        lines += [f"逐条审计了 {audit['matched_goal_seed_environment_cases']} 个目标–种子–环境配对的"
                  "首轮动作与物理执行预算。[审计汇总](audit.json)", ""]
        lines += ["## 复现入口", "", "在同一项目根目录使用原五关节数据和 checkpoint。"
                  "按下列顺序执行；普通候选库通过多标签及有效响应检查后再采远场。", "",
                  "```bash",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.search_audit expert --workers 4",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.search_audit oracle --workers 4",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.search_audit sensitivity --workers 5",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.overfit --workers 3",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.baseline",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.evaluate --out runs/diagnosis_v2/phase1/mlp --workers 4",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.report --phase1-only",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.collect_bank ordinary --workers 7",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.collect_bank far --workers 7",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.features",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.fit_v2 --workers 6",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.critic",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.evaluate --workers 7",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.oracle_v2 --workers 6",
                  ".venv/Scripts/python.exe -m scripts.diagnosis_v2.report",
                  "```", ""]
    path = args.out / ("PHASE1.md" if args.phase1_only else "REPORT.md")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
