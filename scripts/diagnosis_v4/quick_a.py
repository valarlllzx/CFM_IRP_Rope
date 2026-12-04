"""Paired Best-So-Far and Delta Dynamics-CEM experiment on the frozen v3 benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.diagnosis_v3.common import (
    JOINT_OUT, LIMITS, OUT as V3, environment, episode, feasible_indices, hit_interval, initial_action, read,
    stable_seed, write,
)
from scripts.diagnosis_v3.control import cem_search, gaussian_moves
from scripts.diagnosis_v3.dynamics import dynamics_cost


OUT = Path("runs/diagnosis_v4/quick_a")
SETTINGS = {
    "baseline": (False, False, "v3 高斯残差＋Delta Dynamics"),
    "best": (True, False, "仅 Best-So-Far"),
    "cem": (False, True, "仅 Delta Dynamics-CEM"),
    "best_cem": (True, True, "Best-So-Far＋Delta Dynamics-CEM"),
}
PHYSICS = ("A", "tip_2g")
TRIAL_FIELDS = ("valid", "executed", "cost", "success", "far_success")
CEM_ROUNDS = 2
CEM_BATCH = 64
START_COUNT = 16


def score_and_choose(env, prior, goal, seed, dynamics, use_cem):
    anchor = np.asarray(prior["action"])
    proposed = gaussian_moves(anchor, seed, START_COUNT)
    counts = {"proposed": 0, "scored": 0}

    def rank(candidates):
        feasible = candidates[feasible_indices(env, candidates)]
        counts["proposed"] += len(candidates)
        counts["scored"] += len(feasible)
        scores = -dynamics_cost(dynamics, prior, feasible, goal) if len(feasible) else np.empty(0)
        return feasible, scores

    if use_cem:
        action = cem_search(proposed, anchor, rank, stable_seed(seed, 711),
                            rounds=CEM_ROUNDS, batch_size=CEM_BATCH)
    else:
        feasible, scores = rank(proposed)
        action = feasible[int(scores.argmax())] if len(feasible) else None
    if action is not None and np.any(np.abs(action - anchor) > LIMITS + 1e-8):
        raise ValueError("Refinement action exceeded the v3 local bounds")
    return action, counts


def episode_comparison(job):
    index, source, physics, goal, dynamics = job
    env = environment(physics)
    cache, initial, outcomes = {}, {}, {}
    for name, (protect, use_cem, _) in SETTINGS.items():
        anchor, anchor_step = None, None
        trials = []
        for step in range(1, 6):
            seed = stable_seed(70451, index, step - 1)
            if anchor is None:
                if step not in initial:
                    initial[step] = initial_action(physics, goal, seed)
                action = initial[step]
                counts = {"proposed": 0, "scored": 0}
            else:
                action, counts = score_and_choose(env, anchor, goal, seed, dynamics, use_cem)
            if action is None:
                trial = {"valid": False, "executed": False}
            else:
                key = np.asarray(action, dtype=float).tobytes()
                if key not in cache:
                    cache[key] = episode(env, goal, action, "ordinary", record_motion=True)
                trial = cache[key]
            replace = trial["valid"] and (not protect or anchor is None or trial["cost"] < anchor["cost"])
            trials.append({**{k: trial.get(k) for k in TRIAL_FIELDS}, **counts,
                           "anchor_step": anchor_step, "anchor_cost": anchor["cost"] if anchor is not None else None,
                           "action": action.tolist() if action is not None else None, "updated_anchor": replace})
            if replace:
                anchor, anchor_step = trial, step
            if trial.get("success", False):
                break
        outcomes[name] = trials
    return {"id": index, "source": source, "physics": physics, "methods": outcomes}


def check_replay(rows, v3_rows):
    old = {(row["id"], row["physics"]): row for row in v3_rows}
    assert len(old) == len(rows) == 240
    for row in rows:
        prior = old[(row["id"], row["physics"])]
        assert row["source"] == prior["source"]
        baseline = row["methods"]["baseline"]
        assert baseline[0]["action"] == prior["initial_action"]
        for actual, expected in zip(baseline, prior["methods"]["gaussian_ddn"], strict=True):
            for field in TRIAL_FIELDS:
                if field != "cost" or expected[field] is None:
                    assert actual[field] == expected[field], (row["id"], row["physics"], field)
                else:
                    np.testing.assert_allclose(actual[field], expected[field], rtol=0, atol=1e-10)
        for name, (protect, use_cem, _) in SETTINGS.items():
            best, last = None, None
            for step, trial in enumerate(row["methods"][name], 1):
                expected_anchor = best if protect else last
                assert trial["anchor_step"] == (expected_anchor[0] if expected_anchor else None)
                if trial["valid"]:
                    last = (step, trial["cost"])
                    if best is None or trial["cost"] < best[1]:
                        best = last
                assert trial["scored"] <= trial["proposed"] <= (START_COUNT + CEM_ROUNDS * CEM_BATCH
                                                                if use_cem else START_COUNT)
            assert sum(r["executed"] for r in row["methods"][name]) <= 5


def hit(rows, name):
    return [any(trial["success"] for trial in row["methods"][name]) for row in rows]


def summarize(rows):
    output = {}
    for physics in (*PHYSICS, "all"):
        cohort = [r for r in rows if r["physics"] == physics or physics == "all"]
        methods = {}
        for name in SETTINGS:
            history = [r["methods"][name] for r in cohort]
            best = [min((r["cost"] for r in trials if r["valid"]), default=np.nan) for trials in history]
            refine = [r for trials in history for r in trials if r["anchor_step"] is not None]
            worsen = [r for r in refine if r["valid"] and r["cost"] > r["anchor_cost"]]
            methods[name] = {"hits": sum(hit(cohort, name)), "cases": len(cohort),
                             "best_cm": float(100 * np.nanmean(best)),
                             "executions": sum(r["executed"] for trials in history for r in trials),
                             "numerical": sum(r["executed"] and not r["valid"] for trials in history for r in trials),
                             "mean_refine_scored": float(np.mean([r["scored"] for r in refine])),
                             "worsening_trials": len(worsen),
                             "kept_anchor_after_worsening": sum(not r["updated_anchor"] for r in worsen)}
        deltas = {}
        for left, right in (("best", "baseline"), ("cem", "baseline"), ("best_cem", "baseline"),
                            ("best_cem", "best"), ("best_cem", "cem")):
            differences = np.subtract(hit(cohort, left), hit(cohort, right), dtype=float)
            if physics == "all":
                per_goal = {}
                for row, value in zip(cohort, differences, strict=True):
                    per_goal.setdefault(row["id"], []).append(value)
                differences = np.asarray([np.mean(value) for value in per_goal.values()])
            deltas[f"{left}_vs_{right}"] = hit_interval(differences, np.zeros_like(differences))
        output[physics] = {"methods": methods, "paired": deltas}
    return output


def report(out, stats):
    lines = [
        "# 诊断 v4 · 快速验证 A", "",
        "使用 v3 原有 Initial CFM 和 Delta Dynamics 权重、相同目标、环境和随机种子。"
        "每个环境 120 个目标，普通和远场来源各 60 个。首轮最多执行一个初始动作，"
        "之后最多四次修正。绳端到目标最小距离不超过 3 cm 计作命中。"
        "逐目标复跑的基线与 v3 已存回放一致，包含尝试数、命中、有效性和实测距离。", "",
        "Best-So-Far 同时保留历史最低误差的真实动作和绳端轨迹。"
        "Delta Dynamics-CEM 从 16 个原始高斯候选开始，取预测距离最小的 4 条作为精英，"
        "再搜索两轮，每轮 64 条。候选仍受原局部限幅和全轨迹规划约束。"
        "每轮只对选出的一个动作执行 MuJoCo，内部搜索只调用网络代理。", "",
        "| 设置 | 标称绳 SR@5 | 绳端 +2 g SR@5 | 合计 SR@5 | 平均历史最小距离 (cm) | 每修正轮代理评分数 | 物理执行合计 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, (_, _, label) in SETTINGS.items():
        results = [stats[x]["methods"][name] for x in (*PHYSICS, "all")]
        cells = [f"{r['hits']}/{r['cases']}（{r['hits']/r['cases']:.2%}）" for r in results]
        joined = " | ".join(cells)
        total = results[-1]
        lines.append(f"| {label} | {joined} | {total['best_cm']:.2f} | {total['mean_refine_scored']:.1f} | "
                     f"{total['executions']} |")
    lines.extend(["", "差值以百分点计，95% 区间按目标配对重采样，两种环境中的同一目标在合计时成组抽取。", "",
                  "| 比较 | 标称绳 | 绳端 +2 g | 合计 |", "|---|---:|---:|---:|"])
    comparisons = {"best_vs_baseline": "仅锚点保护相对基线", "cem_vs_baseline": "仅 CEM 相对基线",
                   "best_cem_vs_baseline": "两者叠加相对基线", "best_cem_vs_best": "叠加相对仅锚点保护",
                   "best_cem_vs_cem": "叠加相对仅 CEM"}
    for key, label in comparisons.items():
        cells = []
        for physics in (*PHYSICS, "all"):
            effect = stats[physics]["paired"][key]
            low, high = effect["ci95"]
            cells.append(f"{effect['mean']*100:+.1f} [{low*100:+.1f}, {high*100:+.1f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.extend(["", "CEM 对照同时增加了候选代理评分次数，这些结果反映整套搜索设置的效果。"
                  "逐目标记录包含锚点轮次、动作、次数及有效性。", "",
                  "[逐目标回放](evaluation.json.gz) · [汇总统计](summary.json)", "",
                  "复现命令为 `.venv/Scripts/python.exe -m scripts.diagnosis_v4.quick_a`。", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dynamics = V3 / "phase4/dynamics.pt"
    old = read(V3 / "phase4/evaluation.json.gz")
    raw = args.out / "evaluation.json.gz"
    if raw.exists():
        rows = read(raw)
    else:
        tasks = [(source, goal) for source in ("ordinary", "far")
                 for goal in np.load(JOINT_OUT / f"{source}_goals.npy")]
        jobs = [(index, source, physics, goal, dynamics)
                for index, (source, goal) in enumerate(tasks) for physics in PHYSICS]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, row in enumerate(pool.map(episode_comparison, jobs, chunksize=1), 1):
                rows.append(row)
                if index % 30 == 0:
                    print(f"Quick A: {index}/{len(jobs)} goal-environment cases", flush=True)
        check_replay(rows, old)
        write(raw, rows)
    check_replay(rows, old)
    stats = summarize(rows)
    write(args.out / "summary.json", stats)
    report(args.out, stats)
    print({key: {name: row["hits"] for name, row in value["methods"].items()}
           for key, value in stats.items()}, flush=True)


if __name__ == "__main__":
    main()
