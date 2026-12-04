"""Select v3 actor checkpoints on physical validation outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.diagnosis_v3.common import OUT, environment, episode, read, selected, stable_seed, write
from scripts.diagnosis_v3.control import actor_at, actor_moves, rank_moves


NAMES = {
    "deployed": "原扩量部署增量", "delta": "完整旧标签增量", "absolute": "等标签完整动作（局部限幅）",
    "absolute_global": "等标签完整动作（无局部限幅）", "weighted": "质量加权增量",
    "quality_positive": "质量条件化＋正标签", "quality_nonnegative": "质量条件化＋非负改善",
    "quality_all": "质量条件化＋含负改善",
}


def evaluate_state(job):
    context, variants, critic = job
    previous = context["previous"]
    goal = np.asarray(context["goal"], dtype=np.float32)
    env = environment(context["physics"])
    seed = stable_seed(70391, context["id"])
    results = []
    for name, epoch, config in variants:
        proposed = actor_moves(config, goal, previous, seed, 16)
        choice = rank_moves(env, proposed, previous, goal, critic)
        trial = episode(env, goal, choice, "ordinary") if choice is not None else {"valid": False, "executed": False}
        results.append({"id": context["id"], "arm": name, "epoch": epoch, "hit": trial.get("success", False),
                        "executed": trial["executed"], "valid": trial["valid"],
                        "gain_m": previous["cost"] - trial["cost"] if trial["valid"] else 0.})
    return results


def evaluate_variants(contexts, variants, critic, workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(context, variants, critic) for context in contexts]
        for index, rows in enumerate(pool.map(evaluate_state, jobs, chunksize=1), start=1):
            results.extend(rows)
            if index % 25 == 0:
                print(f"Actor physical checkpoint selection {index}/{len(jobs)}", flush=True)
    table = {}
    for name, epoch, config in variants:
        trials = [row for row in results if row["arm"] == name and row["epoch"] == epoch]
        table.setdefault(name, []).append({"epoch": epoch, "hits": sum(r["hit"] for r in trials),
                                            "mean_gain_m": float(np.mean([r["gain_m"] for r in trials])),
                                            "config": config})
    winners = {name: max(rows, key=lambda row: (row["hits"], row["mean_gain_m"], -row["epoch"]))
               for name, rows in table.items()}
    return {"all": table, "best": winners, "trials": results, "contexts": len(contexts)}


def candidates(training):
    old_path, _ = selected()
    variants = [("deployed", 0, {"path": str(old_path)})]
    for name, config in training.items():
        for epoch in config["checkpoints"]:
            policy = actor_at(config, epoch)
            variants.append((name, epoch, policy))
            if name == "absolute":
                variants.append(("absolute_global", epoch, {**policy, "bounded": False}))
    return variants


def report(folder, training, actor, critic):
    lines = [
        "## Phase 2 · 同标签输出与质量监督", "",
        "保留原 7,362 条训练正标签，逐项复核输入和增量标签与旧文件一致。"
        "完整动作版对相同的行读取实际下一动作。归档中可追溯的链终点与剩余步数作为元数据，"
        "来源未知的分支标为未知。质量权重按相对改善率的指数函数计算，上限为 exp(1.8)。"
        "可证实属于完整成功链的动作再乘 1.5，最后按训练集平均权重归一。"
        "质量条件化增加一维相对改善率，推理按当前误差所在训练区间取正改善率的 65% 和 85% 分位。", "",
        "每个训练设置比较三个快照，在同一批 100 个验证失败状态上由原 Critic 选择候选，"
        "按实际单修命中、平均改善依次选快照。种子为 17。样本规模不同的设置近似匹配优化器更新次数。", "",
        "| 设置 | 训练标签 | 选中轮次 | 实际单修命中 | 平均改善 (cm) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in actor["best"].items():
        origin = "absolute" if name == "absolute_global" else name
        labels = training[origin]["sample_count"] if origin in training else 7362
        lines.append(f"| {NAMES[name]} | {labels} | {row['epoch'] or '已有'} | {row['hits']}/{actor['contexts']} | "
                     f"{100*row['mean_gain_m']:.2f} |")
    lines.extend(["", "同一个模型内，验证流匹配损失选出的快照与物理回放对照如下。", "",
                  "| 设置 | 最低 Loss 快照 / 实测命中 | 物理选中快照 / 实测命中 |",
                  "|---|---:|---:|"])
    for name, settings in training.items():
        history = read(Path(settings["directory"]) / "metrics.json")["history"]
        by_epoch = {entry["epoch"]: entry["validation"] for entry in history}
        lowest = min(actor["all"][name], key=lambda row: by_epoch[row["epoch"]])
        chosen = actor["best"][name]
        lines.append(f"| {NAMES[name]} | {lowest['epoch']} 轮 / {lowest['hits']}/100 | "
                     f"{chosen['epoch']} 轮 / {chosen['hits']}/100 |")
    lines.extend(["", "下表在 Phase 1 的真实候选物理回放上复算排序。无排序对照和排序组使用相同训练行、"
                  "成对采样和网络；排序组另外对相同状态下的改善量顺序施加损失。"
                  "每一组展示按扩量增量候选首选命中、平均改善选出的快照。", "",
                  "| Critic | 扩量增量命中 / Spearman / Regret (cm) | 完整无局部限幅命中 / Spearman / Regret (cm) |",
                  "|---|---:|---:|"])
    for name, choices in (("原部署 Critic", [critic["results"][-1]]),
                          ("回归＋命中 BCE", [r for r in critic["results"] if "regression_bce" in r["path"]]),
                          ("回归＋BCE＋排序", [r for r in critic["results"] if "with_ranking" in r["path"]])):
        best = max(choices, key=lambda r: (r["metrics"]["G3_expanded_delta"]["hits"],
                                            r["metrics"]["G3_expanded_delta"]["critic_gain_m"]))
        display = []
        for m in ("G3_expanded_delta", "G6_absolute_global"):
            row = best["metrics"][m]
            display.append(f"{row['hits']}/100 / {row['spearman']:.3f} / {100*row['regret_m']:.2f}")
        lines.append(f"| {name} | {display[0]} | {display[1]} |")
    lines.extend(["", f"后续聚合的 CFM 对照采用「{NAMES[actor['aggregation_base']]}」。", "",
                  "[数据元信息](phase2/labels.json) · [CFM 快照回放](phase2/actor_evaluation.json) · "
                  "[Critic 快照比较](phase2/critics/selection.json)", ""])
    (folder / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    folder = args.out / "phase2"
    training = read(folder / "actor_training.json")
    path = folder / "actor_evaluation.json"
    if path.exists():
        result = read(path)
    else:
        contexts = read(args.out / "phase1/contexts.json.gz")
        result = evaluate_variants(contexts, candidates(training), str(selected()[1]), args.workers)
        eligible = ("delta", "weighted", "quality_positive", "quality_nonnegative", "quality_all")
        result["aggregation_base"] = max(
            eligible, key=lambda name: (result["best"][name]["hits"], result["best"][name]["mean_gain_m"]))
        write(path, result)
    print({k: (v["epoch"], v["hits"], round(100*v["mean_gain_m"], 2)) for k, v in result["best"].items()}, flush=True)
    critic = folder / "critics/selection.json"
    if critic.exists():
        report(folder, training, result, read(critic))


if __name__ == "__main__":
    main()
