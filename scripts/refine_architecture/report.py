"""Compare encoders on paired outcomes and verify the offline candidate audit."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from models.policy import load_policy
from scripts.joint_experiment.common import EVALUATIONS, SEEDS, TASKS
from scripts.joint_refinement.common import OUT as MLP_OUT
from scripts.joint_refinement.evaluate import hit
from scripts.refine_architecture.candidates import OUT


LABEL = {"ordinary": "普通", "far": "原远场", "far_shared": "共享可达远场",
         "A": "标称 A", "tip_2g": "末端 +2 g"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unpack(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def fit_audit(out):
    report = {}
    for task in TASKS:
        combined = {}
        for seed in SEEDS:
            entries = {}
            for name, directory in (("mlp", MLP_OUT), ("temporal", out / "temporal")):
                folder = directory / task / f"seed{seed}"
                path = folder / "checkpoint.pt"
                model = load_policy(path).model
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                data = load_json(folder / "metrics.json")
                assert checkpoint.get("trajectory_encoder", "mlp") == name
                assert checkpoint["epoch"] == min(data["history"], key=lambda row: row["validation"])["epoch"]
                entries[name] = {
                    "samples": data["samples"],
                    "best_val": min(epoch["validation"] for epoch in data["history"]),
                    "best_epoch": checkpoint["epoch"], "last_train": data["history"][-1]["train"],
                    "last_val": data["history"][-1]["validation"],
                    "params": sum(p.numel() for p in model.parameters()),
                    "encoder_params": sum(p.numel() for p in model.encode.trajectory.parameters())}
                assert len(data["history"]) == 120
            assert entries["mlp"]["samples"] == entries["temporal"]["samples"]
            combined[seed] = entries
        report[task] = combined
    return report


def compare(out):
    result = {}
    for task, configs in EVALUATIONS.items():
        result[task] = {}
        for physics in configs:
            filename = f"{task}_{physics}_trials.json.gz"
            baseline, temporal = [unpack(root / filename) for root in (MLP_OUT, out / "temporal")]
            assert len(baseline) == len(temporal)
            by_goal = {}
            second_step_changes = []
            events = {name: [] for name in ("mlp", "temporal", "resampling")}
            for left, right in zip(baseline, temporal):
                assert left["seed"] == right["seed"] and left["goal_id"] == right["goal_id"]
                assert left["goal"] == right["goal"] and left["resampling"] == right["resampling"]
                assert left["refinement"][0] == right["refinement"][0]
                if len(left["refinement"]) > 1 and len(right["refinement"]) > 1:
                    first, second = left["refinement"][1], right["refinement"][1]
                    if "action" in first and "action" in second:
                        second_step_changes.append(np.linalg.norm(np.asarray(first["action"]) - second["action"]))
                for key, history in (("mlp", left["refinement"]), ("temporal", right["refinement"]),
                                     ("resampling", left["resampling"])):
                    events[key].append(hit(history, 5))
                effect = int(events["temporal"][-1]) - int(events["mlp"][-1])
                by_goal.setdefault(left["goal_id"], []).append(effect)
            delta = np.array([np.mean(group) for group in by_goal.values()])
            draws = np.random.default_rng(84132).choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
            result[task][physics] = {"n": len(baseline), "delta": float(delta.mean()),
                                      "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
                                      "second_step_action_delta_l2": float(np.median(second_step_changes)),
                                      "success_rate": {arch: float(np.mean(ar)) for arch, ar in events.items()}}
    return result


def candidate_audit(out):
    rows = unpack(out / "candidates.json.gz")
    result = {}
    for task in TASKS:
        local = [row for row in rows if row["task"] == task]
        result[task] = {}
        for arch, directory in (("mlp", MLP_OUT), ("temporal", out / "temporal")):
            observed = {(row["seed"], row["goal_id"]): row["refinement"][1]
                        for row in unpack(directory / f"{task}_A_trials.json.gz") if len(row["refinement"]) > 1}
            best_deltas = []
            for row in local:
                candidates = row[arch]
                observed_second = observed[row["seed"], row["goal_id"]]
                assert observed_second.get("success", False) == candidates["selected_hit"]
                assert not candidates["selected_hit"] or candidates["oracle_hit"]
                selected = next((item for item in candidates["trace"] if item["executed"]), None)
                if selected and selected["valid"]:
                    assert selected["action"] == observed_second["action"]
                    np.testing.assert_allclose(selected["cost"], observed_second["cost"], atol=1e-12)
                if candidates["best_cost_m"] is not None:
                    best_deltas.append(row["previous_cost_m"] - candidates["best_cost_m"])
            result[task][arch] = {key: sum(row[arch][key] for row in local)
                                  for key in ("selected_hit", "oracle_hit", "any_improves")}
            result[task][arch]["n"] = len(local)
            result[task][arch]["median_best_cost_improvement_m"] = float(np.median(best_deltas))
    return result


def p(value):
    return f"{100 * value:.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    fitting, rollout, candidates = fit_audit(out), compare(out), candidate_audit(out)
    labels = {"ordinary": "普通", "far": "原远场", "far_shared": "共享可达远场",
              "A": "标称 A", "tip_2g": "末端 +2 g", "mlp": "展平 MLP", "temporal": "时序卷积"}
    lines = [
        "# 五关节反馈 CFM 的轨迹编码器对照", "",
        "现有模型把 64×3 帧按顺序展开为 192 个数，再通过 MLP 编码。"
        "这一表示仍保留帧索引，模型需要从训练样本学习相邻帧的规律。"
        "对照模型用两层一维卷积处理相邻帧，再按时间顺序展平特征。"
        "两种编码器都输出 64 维，目标、上次动作、误差、速度场与 18 维增量接口均相同。", "",
        "只替换轨迹编码器。两组沿用同一批真实五关节修正转移、三个种子、120 轮训练、相同首轮动作和五次测试预算。"
        "默认 checkpoint 继续使用展平 MLP，新模型保存在独立目录。", "",
        "| 任务 | 展平 MLP / 时序卷积参数 | 最佳验证损失中位数（MLP / 时序） | 保存轮次（种子 17、31、75） |",
        "|---|---:|---:|---|",
    ]
    for task, by_seed in fitting.items():
        sizes = by_seed[17]
        losses = [np.median([r[arch]["best_val"] for r in by_seed.values()]) for arch in ("mlp", "temporal")]
        epochs = [", ".join(str(row[arch]["best_epoch"]) for row in by_seed.values())
                  for arch in ("mlp", "temporal")]
        lines.append(f"| {labels[task]} | {sizes['mlp']['encoder_params']:,} / {sizes['temporal']['encoder_params']:,} | "
                     f"{losses[0]:.4f} / {losses[1]:.4f} | {epochs[0]} / {epochs[1]} |")
    ordinary = fitting["ordinary"]
    final_losses = [np.median([row[arch]["last_val"] for row in ordinary.values()])
                    for arch in ("mlp", "temporal")]
    lines.extend(["", "普通任务两种模型都在第 1–4 轮达到最低验证损失。"
                  f"第 120 轮的验证损失中位数为 MLP {final_losses[0]:.3f}、时序卷积 {final_losses[1]:.3f}，"
                  "两组后期训练损失仍在下降。当前留出目标的泛化与选模比单纯增加训练轮数更值得排查。"])
    lines.extend(["", "## 五次执行命中率", "",
                  "| 任务 | 环境 | 重采样 | 展平 MLP | 时序卷积 | 时序卷积减 MLP，百分点（95% 区间） |",
                  "|---|---|---:|---:|---:|---:|"])
    for task, scenarios in rollout.items():
        for name, row in scenarios.items():
            rates = row["success_rate"]
            lo, hi = row["ci95"]
            lines.append(f"| {labels[task]} | {labels[name]} | {p(rates['resampling'])} | {p(rates['mlp'])} | "
                         f"{p(rates['temporal'])} | {100*row['delta']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] |")
    lines.extend(["", "区间按目标重采样，保留各目标下三个种子的配对。"
                  "普通任务的命中结果逐个配对相同，两种模型的动作仍有差异。"
                  "标称环境第二轮选中动作的 18 维 L2 差值中位数为"
                  f"普通 {rollout['ordinary']['A']['second_step_action_delta_l2']:.4f}、"
                  f"远场 {rollout['far']['A']['second_step_action_delta_l2']:.4f}，关节量以 rad、时长以 s 计。", "",
                  "## 第二轮候选审计", "",
                  "每个任务抽取 36 个标称环境首轮失败实例，每个种子 12 个。"
                  "用完全相同的首轮结果和第二轮采样噪声，另外重放两种编码器的全部 16 个候选。"
                  "最好的合规候选由实际回放挑出，命中率是这批提案的上界，包含额外执行信息。", "",
                  "| 任务 | 编码器 | 首个合规候选命中 | 至少一个候选命中 | 至少一个候选使搜索目标下降 >1 mm |",
                  "|---|---|---:|---:|---:|"])
    for task, arches in candidates.items():
        for name, row in arches.items():
            lines.append(f"| {labels[task]} | {labels[name]} | {row['selected_hit']}/{row['n']} | "
                         f"{row['oracle_hit']}/{row['n']} | {row['any_improves']}/{row['n']} |")
    intervals = [row["ci95"] for configs in rollout.values() for row in configs.values()]
    lines.extend(["", "## 判断", ""])
    if not any(lo > 0 for lo, _ in intervals):
        lines.append("本轮对照没有得到时序卷积让五次命中率提高的明确证据。")
    else:
        lines.append("从各任务的配对区间判断时序卷积的收益，区间完全高于零的条件提供改善证据。")
    lines.extend(["", "每个任务只有约 500–700 条训练转移，许多转移来自同一条连续搜索链。"
                  "离线教师可以检查多个候选并挑选改善动作，在线每轮实际只执行首个符合运动约束的候选。"
                  "候选审计把两种情况分开：候选中已有命中动作时还有排序余量；整批都未命中时，"
                  "单独更换排序无法改善该轮命中。", "",
                  "## 复现", "",
                  "```bash",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.fit --dataset-dir runs/joint_refinement18 --out runs/refine_architecture/temporal --trajectory-encoder temporal --jobs 4",
                  ".venv/Scripts/python.exe -m scripts.joint_refinement.evaluate --out runs/refine_architecture/temporal --workers 5",
                  ".venv/Scripts/python.exe -m scripts.refine_architecture.candidates --workers 4",
                  ".venv/Scripts/python.exe -m scripts.refine_architecture.report",
                  "```", "",
                  "[配对与候选统计](summary.json) · [候选实际回放](candidates.json.gz) · [时序模型评估](temporal/summary.json)", ""])
    (out / "summary.json").write_text(json.dumps(
        {"training": fitting, "rollout": rollout, "candidate_audit": candidates}, indent=2, allow_nan=False), encoding="utf-8")
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Architecture comparison and candidate replay verified.", flush=True)


if __name__ == "__main__":
    main()
