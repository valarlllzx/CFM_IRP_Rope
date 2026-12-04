"""Compare matched-budget closed-loop control and physical feedback ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.diagnosis_v3.common import (
    JOINT_OUT, LIMITS, OUT, environment, episode, feasible_indices, hit_interval, initial_action,
    read, selected, stable_seed, write,
)
from scripts.diagnosis_v3.control import actor_at, actor_moves, cem_search, gaussian_moves, rank_moves
from scripts.diagnosis_v3.dynamics import build_world_labels, dynamics_cost, fit_dynamics
from scripts.diagnosis_v3.fit import ARMS, fit_actors
from scripts.diagnosis_v3.phase2 import evaluate_variants


DISPLAY = {"deployed": "原部署流程", "before": "聚合前 CFM＋Critic", "cfm": "聚合后 CFM＋Critic",
           "cem": "聚合后 CFM＋Critic-CEM", "gaussian_critic": "高斯残差＋Critic",
           "gaussian_ddn": "高斯残差＋Delta Dynamics", "cfm_ddn": "CFM＋Delta Dynamics",
           "previous": "目标＋上次动作", "error": "目标＋动作＋误差", "wrong": "替换为另一环境的轨迹"}


def optim_cem(env, proposed, prior, goal, critic, noise):
    def rank(moves):
        return rank_moves(env, moves, prior, goal, critic, with_scores=True)

    return cem_search(proposed, np.asarray(prior["action"]), rank, noise, rounds=2, batch_size=32)


def choose_move(env, method, actor, critic, dynamics, prior, goal, seed, *, actor_prior):
    if method.startswith("gaussian"):
        moves = gaussian_moves(prior["action"], seed, 16)
    else:
        moves = actor_moves(actor, goal, actor_prior, seed, 16)
    if method == "cem":
        return optim_cem(env, moves, prior, goal, critic, stable_seed(seed, 711))
    if method.endswith("ddn"):
        feasible = moves[feasible_indices(env, moves)]
        if not len(feasible):
            return None
        return feasible[int(dynamics_cost(dynamics, prior, feasible, goal).argmin())]
    return rank_moves(env, moves, prior, goal, critic)


def evaluate_goal(job):
    index, source, physics, goal, actors, dynamics = job
    opposite = "tip_2g" if physics == "A" else "A"
    goal = np.asarray(goal)
    env = environment(physics)
    actions_cache, other_cache = {}, {}

    def perform(action):
        if action is None:
            return {"valid": False, "executed": False}
        key = np.asarray(action, dtype=float).tobytes()
        if key not in actions_cache:
            actions_cache[key] = episode(env, goal, action, "ordinary", record_motion=True)
        return actions_cache[key]

    history = {}
    initial_cache = {}
    for name, (actor, critic) in actors.items():
        latest = None
        rows = []
        for step in range(5):
            seed = stable_seed(70451, index, step)
            counterfactual = None
            if latest is None:
                if step not in initial_cache:
                    initial_cache[step] = initial_action(physics, goal, seed)
                action = initial_cache[step]
            else:
                conditioned = latest
                if name == "wrong":
                    key = tuple(latest["action"])
                    if key not in other_cache:
                        other_cache[key] = episode(environment(opposite), goal, latest["action"], "ordinary")
                    alt = other_cache[key]
                    counterfactual = bool(alt["valid"])
                    if counterfactual:
                        conditioned = {**latest, "trajectory": alt["trajectory"]}
                action = choose_move(env, name, actor, critic, dynamics, latest, goal, seed, actor_prior=conditioned)
            trial = perform(action)
            row = {key: trial.get(key) for key in ("valid", "executed", "cost", "success", "far_success")}
            row["counterfactual"] = counterfactual
            rows.append(row)
            if trial["valid"]:
                latest = trial
                if trial["success"]:
                    break
        history[name] = rows
    initial = initial_cache[0]
    return {"id": index, "physics": physics, "source": source, "methods": history,
            "initial_action": initial.tolist() if initial is not None else None,
            "initial_trajectory": perform(initial).get("trajectory"),
            "offline_counterfactual_executions": sum(r["executed"] for r in other_cache.values())}


def fit_feedback(root, folder, previous):
    phase3 = read(root / "phase3/closed_loop.json")
    variant = phase3["arm"]
    mode, feedback, extra = ARMS[variant]
    prefix = "quality_" if feedback.startswith("quality_") else ""
    configs = {name: (mode, prefix + name, extra) for name in ("previous", "error")}
    learned = fit_actors(folder / "feedback", root / "phase3/data", configs, workers=2)
    candidates = [(name, epoch, actor_at(config, epoch)) for name, config in learned.items()
                  for epoch in config["checkpoints"]]
    path = folder / "feedback_selection.json"
    if path.exists():
        result = read(path)
    else:
        contexts = read(root / "phase1/contexts.json.gz")
        if prefix:
            fixed = previous[0]["quality_targets"][1]
            candidates = [(name, epoch, {**config, "fixed_quality": fixed}) for name, epoch, config in candidates]
        result = evaluate_variants(contexts, candidates, previous[1], 8)
        write(path, result)
    return {name: (result["best"][name]["config"], previous[1]) for name in configs}


def summarize(rows):
    result = {}
    names = rows[0]["methods"]
    for physics in ("A", "tip_2g"):
        selected_rows = [r for r in rows if r["physics"] == physics]
        metrics, paired = {}, {}
        for name in names:
            histories = [r["methods"][name] for r in selected_rows]
            events = [any(r["success"] for r in history) for history in histories]
            paired[name] = events
            best = [min([r["cost"] for r in history if r["valid"]], default=np.nan) for history in histories]
            metrics[name] = {"cases": len(histories), "first_hits": sum(h[0]["success"] is True for h in histories),
                             "five_hits": sum(events), "strict_five_hits": sum(any(r["far_success"] for r in h) for h in histories),
                             "best_cm": float(100 * np.nanmean(best)), "executions": sum(r["executed"] for h in histories for r in h),
                             "numerical": sum(r["executed"] and not r["valid"] for h in histories for r in h)}
        swapped = [trial["counterfactual"] for row in selected_rows for trial in row["methods"]["wrong"]
                   if trial["counterfactual"] is not None]
        result[physics] = {"methods": metrics, "compare_with_cfm": {
            name: hit_interval(paired[name], paired["cfm"]) for name in names if name != "cfm"},
            "gaussian_ddn_vs_critic": hit_interval(paired["gaussian_ddn"], paired["gaussian_critic"]),
            "ddn_cfm_vs_gaussian": hit_interval(paired["cfm_ddn"], paired["gaussian_ddn"]),
            "wrong_feedback": {"replaced": sum(swapped), "attempts": len(swapped),
                               "offline_executions": sum(row["offline_counterfactual_executions"] for row in selected_rows)}}
    return result


def trajectory_difference(rows):
    deltas = []
    for nominal, loaded in zip(rows[::2], rows[1::2], strict=True):
        first = nominal["methods"]["cfm"][0]
        second = loaded["methods"]["cfm"][0]
        if first["valid"] and second["valid"] and not (first["success"] or second["success"]):
            difference = np.asarray(nominal["initial_trajectory"]) - np.asarray(loaded["initial_trajectory"])
            deltas.append(100 * np.sqrt((difference ** 2).sum(axis=1).mean()))
    return {"same_initial_failures": len(deltas), "median_rms_cm": float(np.median(deltas))}


def report(folder, metrics, trajectory):
    data, fit = read(folder / "world_data.json"), read(folder / "dynamics_fit.json")
    lines = [
        "## Phase 4 · CEM、Delta Dynamics 与反馈消融", "",
        f"Delta Dynamics 使用原库全部 {data['train']['rows']:,} 条有效训练候选。"
        f"其中 {data['train']['archive']:,} 条从旧归档恢复世界坐标轨迹，"
        f"{data['train']['replayed']:,} 条按原候选动作重放并核对代价后恢复。"
        "模型输入上次动作、世界坐标绳端轨迹和候选增量，预测 64×3 世界坐标绳端轨迹变化。"
        f"验证轨迹坐标 RMSE 为 {100*fit['coordinate_rmse_m']:.2f} cm，"
        f"直接沿用旧轨迹为 {100*fit['zero_delta_trajectory_rmse_m']:.2f} cm。", "",
        "使用共同的测试目标，在标称绳和末端加 2 g 下分别执行，每个目标最多一次首次甩绳加四次修正。"
        "直接筛选每轮生成 16 个候选。CEM 从同样的 16 个候选出发，保留预测最优的 4 个，"
        "再做两轮各 32 个局部候选的 Critic 内部搜索，实际只执行一个。"
        "错误反馈消融用同一动作在另一绳索环境的轨迹替换 CFM 轨迹输入，保留实际误差。"
        "各反馈消融的 Critic 都接收实际反馈。质量条件模型在反馈对照中使用相同的固定期望改善率，"
        "取完整模型训练集中中间误差区间的两个分位。反事实回放属于离线诊断。", "",
        "| 方法 | 标称绳 SR@5 | 末端加 2 g SR@5 | 标称 / 加载历史最小距离 (cm) | 标称 / 加载物理执行次数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in DISPLAY.items():
        a, b = (metrics[physics]["methods"][name] for physics in ("A", "tip_2g"))
        lines.append(f"| {label} | {a['five_hits']}/{a['cases']} | {b['five_hits']}/{b['cases']} | "
                     f"{a['best_cm']:.2f} / {b['best_cm']:.2f} | {a['executions']} / {b['executions']} |")
    lines.extend(["", "相对聚合后 CFM＋Critic 的 SR@5 差值，95% 区间按目标配对重采样。", "",
                  "| 方法 | 标称绳差值（百分点） | 末端加 2 g 差值（百分点） |",
                  "|---|---:|---:|"])
    for name in ("cem", "gaussian_ddn", "cfm_ddn", "previous", "error", "wrong"):
        values = []
        for physics in ("A", "tip_2g"):
            item = metrics[physics]["compare_with_cfm"][name]
            low, high = item["ci95"]
            values.append(f"{100*item['mean']:+.1f} [{100*low:+.1f}, {100*high:+.1f}]")
        lines.append(f"| {DISPLAY[name]} | {values[0]} | {values[1]} |")
    lines.extend(["", "| 受控配对比较 | 标称绳差值（百分点） | 末端加 2 g 差值（百分点） |",
                  "|---|---:|---:|"])
    for key, label in (("gaussian_ddn_vs_critic", "固定高斯生成器，改用 Delta Dynamics 评分"),
                       ("ddn_cfm_vs_gaussian", "固定 Delta Dynamics，改用 CFM 生成")):
        effects = []
        for physics in ("A", "tip_2g"):
            item = metrics[physics][key]
            low, high = item["ci95"]
            effects.append(f"{100*item['mean']:+.1f} [{100*low:+.1f}, {100*high:+.1f}]")
        lines.append(f"| {label} | {effects[0]} | {effects[1]} |")
    a, b = [metrics[physics]["wrong_feedback"] for physics in ("A", "tip_2g")]
    lines.extend(["", f"同一初始动作在两个环境中都有效且都失败的目标有 {trajectory['same_initial_failures']} 个。"
                  f"这些目标跨环境的相对绳端轨迹逐帧三维 RMS 差异中位数为 {trajectory['median_rms_cm']:.2f} cm。"
                  f"错误轨迹成功替换次数为标称 {a['replaced']}/{a['attempts']}、加载 {b['replaced']}/{b['attempts']}。"
                  "反事实执行有效时替换，其他情况使用原反馈。", "",
                  "[Delta Dynamics 训练记录](phase4/dynamics_fit.json) · "
                  "[闭环逐目标物理结果](phase4/evaluation.json.gz)", ""])
    (folder / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    root, folder = args.out, args.out / "phase4"
    dataset = build_world_labels(folder, args.workers)
    dynamics = fit_dynamics(folder, dataset)
    phase3 = read(root / "phase3/closed_loop.json")
    original = read(root / "phase2/labels.json")
    if phase3["original_label_counts"] != {mode: values["train"]["original"] for mode, values in original.items()}:
        raise ValueError("Phase 3 aggregation does not preserve the original labels")
    before, after = (phase3["choices"][k] for k in ("before", "both"))
    baseline, legacy_critic = selected()
    feedback = fit_feedback(root, folder, after)
    methods = {"deployed": ({"path": str(baseline)}, str(legacy_critic)), "before": before, "cfm": after,
               "cem": after, "gaussian_critic": after, "gaussian_ddn": after, "cfm_ddn": after, **feedback, "wrong": after}
    if after[0].get("feedback", "").startswith("quality_"):
        fixed = after[0]["quality_targets"][1]
        methods = {k: ({**actor, "fixed_quality": fixed}, path) if k not in ("deployed", "before") else (actor, path)
                   for k, (actor, path) in methods.items()}
    raw = folder / "evaluation.json.gz"
    if raw.exists():
        rows = read(raw)
    else:
        tasks = [(source, goal) for source in ("ordinary", "far")
                 for goal in np.load(JOINT_OUT / f"{source}_goals.npy")]
        jobs = [(index, source, physics, goal, methods, dynamics)
                for index, (source, goal) in enumerate(tasks) for physics in ("A", "tip_2g")]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, row in enumerate(pool.map(evaluate_goal, jobs, chunksize=1), 1):
                rows.append(row)
                if index % 25 == 0:
                    print(f"Phase 4 held-out control {index}/{len(jobs)}", flush=True)
        for nominal, loaded in zip(rows[::2], rows[1::2], strict=True):
            assert nominal["id"] == loaded["id"] and nominal["initial_action"] == loaded["initial_action"]
        write(raw, rows)
    stats = summarize(rows)
    trajectory = trajectory_difference(rows)
    write(folder / "evaluation_summary.json", {**stats, "paired_world_feedback": trajectory})
    report(folder, stats, trajectory)
    print({key: {name: row["five_hits"] for name, row in value["methods"].items()}
           for key, value in stats.items()}, flush=True)


if __name__ == "__main__":
    main()
