"""Audit the unified labeling and compare pooled against expanded continuation."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import region_mask
from envs.config import config
from scripts.chain_experiment.task import THRESHOLD
from scripts.diagnosis_v2.common import paired_interval, read, write
from scripts.mixed_refinement.common import JOINT_OUT, OUT, SEEDS, STAGES
from scripts.mixed_refinement.evaluate import METHODS, metrics


METHOD_LABEL = {"resampling": "共享 Initial CFM 重采样", "pooled": "混合数据 + Critic",
                "expanded_first": "扩量后首个合规候选", "expanded": "扩量后 + Critic"}
LABEL = {"ordinary": "原普通目标", "far": "原远场目标", "far_shared": "共享可达远场",
         "A": "标称 A", "tip_2g": "末端 +2 g"}


def audit(out):
    bank_checks = {}
    data = config("dataset")
    for stage in STAGES:
        with h5py.File(out / f"{stage}_bank.h5") as file:
            assert not set(file["train/states/episode_id"][:]) & set(file["val/states/episode_id"][:])
            bank_checks[stage] = {}
            for split, fold in file.items():
                states, candidates = fold["states"], fold["candidates"]
                ids, valid = candidates["context_id"][:], candidates["valid"][:]
                positive = candidates["positive"][:]
                assert region_mask(states["goal"][:], split, data).all()
                np.testing.assert_array_equal(states["context_id"][:], np.arange(len(states["goal"])))
                np.testing.assert_allclose(states["previous_cost"][:][ids][valid] - candidates["candidate_cost"][:][valid],
                                           candidates["improvement"][:][valid], atol=1e-10)
                np.testing.assert_array_equal(candidates["success"][:][valid],
                                              candidates["candidate_cost"][:][valid] <= THRESHOLD)
                assert valid[positive].all()
                assert ((candidates["improvement"][:][positive] >= .001 - 1e-10)
                        | candidates["success"][:][positive]).all()
                bank_checks[stage][split] = {"states": len(states["goal"]), "valid": int(valid.sum()),
                                             "positives": int(positive.sum())}
    with h5py.File(out / "pooled_bank.h5") as base, h5py.File(out / "expanded_bank.h5") as expanded:
        for split in base:
            for key in ("states", "candidates"):
                for name, dataset in base[f"{split}/{key}"].items():
                    np.testing.assert_array_equal(dataset[:], expanded[f"{split}/{key}/{name}"][:len(dataset)])
    selections = {stage: read(out / stage / "selection.json")["selected"] for stage in STAGES}
    for seed in SEEDS:
        choice = selections["expanded"][str(seed)]
        history = read(Path(choice["cfm"]).parent / "metrics.json")
        assert Path(history["settings"]["init_checkpoint"]) == Path(selections["pooled"][str(seed)]["cfm"])
        stats = read(Path(choice["critic"]).parent / "metrics.json")
        assert Path(stats["initial_checkpoint"]) == Path(selections["pooled"][str(seed)]["critic"])
    return bank_checks


def checked_test(out, results):
    all_rows = []
    grouped = {}
    for source, scenarios in results.items():
        goals = np.load(JOINT_OUT / f"{source}_goals.npy")
        for name in scenarios:
            rows = read(out / "evaluation" / f"{source}_{name}_trials.json.gz")
            assert len(rows) == len(goals) * len(SEEDS)
            assert len({(row["seed"], row["goal_id"]) for row in rows}) == len(rows)
            for row in rows:
                np.testing.assert_array_equal(row["goal"], goals[row["goal_id"]])
                common = row["methods"]["resampling"][0]
                for method in METHODS:
                    history = row["methods"][method]
                    assert len(history) <= 5 and history[0] == common
                    for trial in history:
                        if trial["valid"]:
                            assert len(trial["action"]) == 18
                            assert trial["success"] == (trial["geometric_error_m"] <= THRESHOLD)
                all_rows.append(row)
                value = [int(any(t.get("success", False) for t in row["methods"][method]))
                         for method in ("pooled", "expanded")]
                grouped.setdefault((source, row["goal_id"]), []).append(value[1] - value[0])
    aggregates = {method: metrics([row["methods"][method] for row in all_rows]) for method in METHODS}
    # Keep the same spatial goal together across seeds and across environments.
    pairs = np.array([(sum(values), len(values)) for values in grouped.values()])
    totals = pairs[np.random.default_rng(51342).integers(len(pairs), size=(5000, len(pairs)))].sum(axis=1)
    interval = {"effect": float(pairs[:, 0].sum() / pairs[:, 1].sum()),
                "ci95": np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]).tolist()}
    return aggregates, len(all_rows), interval


def p(value):
    return f"{100*value:.1f}%"


def ci(value):
    lo, hi = value["ci95"]
    return f"{100*value['effect']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    banks = audit(out)
    by_source = read(out / "evaluation/summary.json")
    overall, checked, overall_interval = checked_test(out, by_source)
    initial = read(out / "initial_data.json")
    fresh = read(out / "fresh_bank.json")
    lines = [
        "# 五关节混合训练与扩量续训", "",
        "目标范围合并后，Initial CFM、Refinement CFM 和 Critic 各使用一套场景共享权重。"
        "训练不传入目标来源标签，改善量统一按绳端到目标的最小三维距离计算。"
        "五关节反馈输入仍为目标、18 维上次动作、绳端相对腕端轨迹和三维位置误差。"
        "位置命中采用 3 cm 阈值，原远场的联合伸展和速度条件作为附加评估指标。"
        "原先按远场综合代价训练的模型与这轮的统一位置指标属于不同实验口径。", "",
        "## 数据与续训", "",
        f"共享 Initial CFM 含 {initial['train']['ordinary']:,} 条普通来源和 {initial['train']['far']:,} 条远场来源的去重标签，"
        f"来源间重复 {initial['train']['overlap']:,} 条。训练提高了远场来源标签的采样频次，"
        f"形成 {initial['train']['training_rows']:,} 个训练行，扩量前后复用同一套 Initial CFM。", "",
        "| 阶段 | 数据 | 训练状态 | 训练有效候选 | 训练 CFM 正标签 | 验证状态 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for stage, label in (("pooled", "混合旧响应"), ("expanded", "加入新增响应后")):
        train, val = banks[stage]["train"], banks[stage]["val"]
        lines.append(f"| {stage} | {label} | {train['states']:,} | {train['valid']:,} | "
                     f"{train['positives']:,} | {val['states']:,} |")
    lines.extend([
        "", f"新增训练库含 {fresh['train']['states']} 个真实失败状态。"
        "每个失败状态附近用 CMA-ES 评估候选，保存实际响应；初始已命中的状态跳过修正采集。"
        "混合阶段从诊断 v2 的普通反馈 CFM 和 Critic 权重继续训练，扩量阶段再从混合阶段对应种子的权重继续训练。"
        "两次保留归一化尺度并重新初始化优化器，反馈 CFM 在同一批混合验证状态上按实际单步命中和改善选择权重。", "",
        "| 阶段 | 三种子验证单步总命中 | 三种子验证平均改善 (cm) |",
        "|---|---:|---:|",
    ])
    for stage, label in (("pooled", "混合"), ("expanded", "扩量续训")):
        rows = list(read(out / stage / "selection.json")["selected"].values())
        lines.append(f"| {label} | {sum(r['hits'] for r in rows)}/{sum(r['contexts'] for r in rows)} | "
                     f"{100*np.mean([r['mean_improvement_m'] for r in rows]):.2f} |")
    lines.extend(["",
        "## 同一首轮、五次执行预算下的结果", "",
        f"汇总 {checked} 个目标–种子–环境案例。组别仅用于统计。位置达标即结束，"
        "所以原远场联合命中率统计的是本策略停止之前实际满足联合条件的次数。", "",
        "| 方法 | 首轮位置命中 | 五次位置命中 | 五次联合命中 | 平均历史最小距离 (cm) |",
        "|---|---:|---:|---:|---:|",
    ])
    for method, row in overall.items():
        lines.append(f"| {METHOD_LABEL[method]} | {p(row['sr1'])} | {p(row['sr5'])} | "
                     f"{p(row['strict_sr5'])} | {100*row['mean_best_cost_m']:.2f} |")
    lines.extend(["", f"扩量续训减混合阶段的五次位置命中率差值为 {ci(overall_interval)} 个百分点，"
                  "括号为按目标成组重采样的 95% 区间。两阶段的差值包含新增数据和额外训练的共同影响。", "",
                  "| 目标来源 | 环境 | 重采样 | 混合 | 扩量 | 扩量减混合，百分点（95% 区间） |",
                  "|---|---|---:|---:|---:|---:|"])
    for pool, environments in by_source.items():
        for name, values in environments.items():
            m = values["methods"]
            lines.append(f"| {LABEL[pool]} | {LABEL[name]} | {p(m['resampling']['sr5'])} | "
                         f"{p(m['pooled']['sr5'])} | {p(m['expanded']['sr5'])} | {ci(values['expanded_minus_pooled'])} |")
    lines.extend(["", "## 复现", "", "```bash",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.initial",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.data pooled --workers 6",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.fit pooled",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.data expanded --workers 8",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.fit expanded",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.evaluate --workers 7",
                  ".venv/Scripts/python.exe -m scripts.mixed_refinement.report",
                  "```", "", "[完整分组数据](evaluation/summary.json) · [审计与汇总](audit.json)", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    write(out / "audit.json", {"banks": banks, "matched_cases": checked, "overall": overall, "delta": overall_interval})
    print("Verified common first actions, new data prefix, and checkpoint continuation.", flush=True)


if __name__ == "__main__":
    main()
