"""Aggregate policy-visited data, retrain, and compare four-step recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.diagnosis_v3.aggregation import collect
from scripts.diagnosis_v3.common import OUT, environment, episode, hit_interval, read, selected, stable_seed, write
from scripts.diagnosis_v3.control import actor_at, actor_moves, rank_moves
from scripts.diagnosis_v3.data import pack
from scripts.diagnosis_v3.fit import ARMS, fit_actors
from scripts.diagnosis_v3.phase2 import NAMES, evaluate_variants
from scripts.diagnosis_v3.ranking import fit_critic, select_critic


def actor_after(folder, bank, arm, refresh):
    data_folder = folder / "data"
    if refresh:
        pack(data_folder, extra=bank)
    return fit_actors(folder, data_folder, {arm: ARMS[arm]}, workers=1)[arm]


def best_ranked_original(root):
    rows = read(root / "phase2/critics/selection.json")["results"]
    options = [r for r in rows if "with_ranking" in r["path"]]
    best = max(options, key=lambda row: (row["metrics"]["G3_expanded_delta"]["hits"],
                                          row["metrics"]["G3_expanded_delta"]["critic_gain_m"]))
    return best["path"]


def closed_loop(job):
    context, methods = job
    goal = np.asarray(context["goal"], dtype=np.float32)
    env = environment(context["physics"])
    output = {}
    for name, (actor, critic) in methods.items():
        prior = context["previous"]
        finished = []
        for step in range(4):
            proposals = actor_moves(actor, goal, prior, stable_seed(70421, context["id"], step), 16)
            action = rank_moves(env, proposals, prior, goal, critic)
            trial = episode(env, goal, action, "ordinary", record_motion=True) if action is not None else {
                "valid": False, "executed": False}
            finished.append({k: trial.get(k) for k in ("valid", "executed", "cost", "success")})
            if trial["valid"]:
                prior = trial
                if trial["success"]:
                    break
        output[name] = finished
    return {"id": context["id"], "initial_cost": context["previous"]["cost"], "methods": output}


def summarize(rows):
    names = tuple(rows[0]["methods"])
    result, events = {}, {}
    for name in names:
        histories = [row["methods"][name] for row in rows]
        events[name] = [any(trial["success"] for trial in history) for history in histories]
        gains = [row["initial_cost"] - min([row["initial_cost"]] + [r["cost"] for r in history if r["valid"]])
                 for row, history in zip(rows, histories, strict=True)]
        result[name] = {"first_hits": sum(history[0]["success"] is True for history in histories),
                        "four_hits": sum(events[name]), "best_gain_m": float(np.mean(gains)),
                        "executions": sum(r["executed"] for history in histories for r in history)}
    return {"methods": result,
            "four_vs_before": {name: hit_interval(events[name], events["before"]) for name in names if name != "before"}}


def report(folder, collected, evaluation, name):
    lines = [
        "## Phase 3 · 从策略自己到达的失败状态聚合数据", "",
        f"原部署策略在 {collected['tasks']} 个训练区域新目标上最多执行五次。"
        f"有 {collected['closed_loop'].get('hit', 0)} 个目标命中。从实际到达的失手状态按轮次和来源抽取 "
        f"{collected['states']} 个做专家重标注，其中 {collected['worsened_states']} 个由上次误差增大产生。"
        f"CMA-ES 共实际执行 {collected['expert_executions']} 次，选出 {collected['expert_positives']} 个正标签。", "",
        f"新库保留了 {collected['valid_candidates']} 个有效候选响应，还包括高斯残差、原增量 CFM、"
        "不限制相邻动作差值的完整动作 CFM 和零残差。CFM 训练保留原数据并对新增的局部动作重复抽样一次，"
        "Critic 同时使用可规划的局部与大幅动作的有效响应。", "",
        f"聚合前后的 CFM 采用「{NAMES[name]}」方案，Critic 均使用同状态排序损失。"
        "使用同一批独立验证初始失败和每轮 16 个候选，最多修正四次。", "",
        "| 使用聚合数据重新训练 | 第一修命中 | 四修累计 | 平均最佳改善 (cm) |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (("before", "两者均用聚合前权重"), ("actor_only", "仅 CFM"),
                       ("critic_only", "仅 Critic"), ("both", "CFM 与 Critic")):
        row = evaluation["methods"][key]
        lines.append(f"| {label} | {row['first_hits']}/100 | {row['four_hits']}/100 | {100*row['best_gain_m']:.2f} |")
    change = evaluation["four_vs_before"]["both"]
    low, high = change["ci95"]
    lines.extend(["", f"两者同时聚合相对原对照的命中率差为 {100*change['mean']:+.1f} 个百分点，"
                  f"95% 区间 [{100*low:+.1f}, {100*high:+.1f}]。", "",
                  "[采集统计](phase3/collection.json) · [物理响应库](phase3/on_policy_bank.h5) · "
                  "[闭环验证](phase3/closed_loop.json)", ""])
    (folder / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    root = args.out
    folder = root / "phase3"
    diagnosis = read(root / "phase2/actor_evaluation.json")
    arm = diagnosis["aggregation_base"]
    before = diagnosis["best"][arm]["config"]
    old_critic = best_ranked_original(root)
    bank = collect(folder, args.workers)
    fixed = read(root / "phase2/labels.json")
    label_path = folder / "data/labels.json"
    previous_labels = read(label_path) if label_path.exists() else {}
    refresh = any(previous_labels.get(mode, {}).get("train", {}).get("original") !=
                  record["train"]["original"] for mode, record in fixed.items())
    with ThreadPoolExecutor(max_workers=2) as pool:
        actor_job = pool.submit(actor_after, folder, bank, arm, refresh)
        critic_job = pool.submit(fit_critic, folder / "ranked", ranked=True, extra=bank)
        after_fit, critic_paths = actor_job.result(), critic_job.result()
    selection_path = folder / "ranked/selection.json"
    if selection_path.exists():
        new_critic = read(selection_path)["selected"]
    else:
        new_critic = select_critic(root, folder / "ranked", critic_paths.values())
    contexts = read(root / "phase1/contexts.json.gz")
    selection_path = folder / "actor_selection.json"
    previous_eval = read(selection_path) if selection_path.exists() else {}
    cached_sample_count = previous_eval.get("best", {}).get(arm, {}).get("config", {}).get("sample_count")
    if refresh or cached_sample_count != after_fit["sample_count"]:
        choices = [(arm, e, actor_at(after_fit, e)) for e in after_fit["checkpoints"]]
        actor_eval = evaluate_variants(contexts, choices, new_critic, args.workers)
        write(selection_path, actor_eval)
    else:
        actor_eval = previous_eval
    after = actor_eval["best"][arm]["config"]
    methods = {"before": (before, old_critic), "actor_only": (after, old_critic),
               "critic_only": (before, new_critic), "both": (after, new_critic)}
    path = folder / "closed_loop.json"
    counts = {mode: record["train"]["original"] for mode, record in fixed.items()}
    result = read(path) if path.exists() else {}
    if (result.get("original_label_counts") != counts
            or result.get("choices") != {name: list(pair) for name, pair in methods.items()}):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(closed_loop, [(c, methods) for c in contexts], chunksize=2))
        result = {**summarize(rows), "rows": rows, "choices": methods, "arm": arm,
                  "original_label_counts": counts}
        write(path, result)
    report(folder, read(folder / "collection.json"), result, arm)
    print(result["methods"], flush=True)


if __name__ == "__main__":
    main()
