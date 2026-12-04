"""Test complete 18-D next actions against the success-chain residual baseline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from models.policy import ABSOLUTE_ACTION
from scripts.diagnosis_v2.common import model, read, write
from scripts.mixed_refinement.success_chains import MIXED, OUT as SUCCESS
from scripts.mixed_refinement.success_experiment import comparison_states, evaluate, summarize, train
from scripts.mixed_refinement.success_report import interval
from scripts.underfit_diagnosis.actor_audit import cases
from scripts.underfit_diagnosis.common import SEEDS


OUT = Path("runs/mixed_absolute_action")
NAMES = {"delta": "输出残差，局部限幅", "absolute_local": "输出完整动作，局部限幅",
         "absolute_global": "输出完整动作，无局部限幅"}


def hit(row, key):
    return f"{row[key]}/{row['attempts']}（{row[key]/row['attempts']:.2%}）"


def report(out, epoch, results, summary):
    lines = [
        "# 五关节 CFM 输出完整动作对照", "",
        "输入仍为目标、上次 18 维动作、上次绳端反馈轨迹和误差。"
        "完整动作模型直接生成下一次甩绳的三组五关节角和三个时长，训练目标取成功链中的实际下一动作。"
        "目标按训练集均值和标准差逐维标准化，输出反标准化后进入动作规划。", "",
        "训练和验证继续使用同一批成功链的 919 和 245 条相邻动作。"
        f"残差和完整动作模型均从头训练，比较第 {epoch} 轮。"
        "两种模型的隐藏宽度均为 128，训练批量为 128，固定学习率为 0.0005，种子为 17 和 31。"
        "残差仍按原物理限幅缩放，二者的训练 Loss 量纲不同。"
        "完整动作两个实测设置共用一套权重。两种设置都检查关节位置、速度、加速度和三个时长；"
        "局部限幅组额外把相对上一次的变化投影到原限幅。Critic 保持原权重，输入候选与上次动作之差。"
        "成功链的示范动作全是局部修正。无局部限幅组虽能执行跨度更大的动作，CFM 和 Critic 的训练都没有覆盖这类跳转。", "",
        "## MuJoCo 回放", "",
        "每轮生成 16 个候选，由固定 Critic 从可规划候选中选一个执行。"
        "训练抽 60 个失败状态，验证使用 187 个失败状态，每个状态用两个种子。"
        "累计命中从已知失败开始，最多再修正四次，命中阈值为 3 cm。", "",
        "| 输出和约束 | 训练单修命中 | 训练四修累计 | 验证单修命中 | 验证四修累计 | 验证可规划候选比例 | 验证越出局部范围的已选动作 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, name in NAMES.items():
        train_row, val_row = (summary[split][arm] for split in ("train", "val"))
        lines.append(f"| {name} | {hit(train_row, 'first_hits')} | {hit(train_row, 'hits_within_four')} "
                     f"| {hit(val_row, 'first_hits')} | {hit(val_row, 'hits_within_four')} "
                     f"| {val_row['feasible']/val_row['proposals']:.2%} | {val_row['outside_local']}/{val_row['executions']} |")
    lines.extend(["", "相对残差基线的验证命中率差值。95% 区间按失败状态配对重采样。", "",
                  "| 输出和约束 | 单修差值和 95% 区间（百分点） | 四修差值和 95% 区间（百分点） |",
                  "|---|---:|---:|"])
    for arm in ("absolute_local", "absolute_global"):
        values = []
        for steps in (1, 4):
            delta, (lo, hi) = interval(results, arm, baseline="delta", max_steps=steps)
            values.append(f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {NAMES[arm]} | {values[0]} | {values[1]} |")
    if "oracle" in summary["val"]["delta"]:
        lines.extend(["", "## 候选覆盖和排序", "",
                      "抽取 30 个验证失败状态，每个用两个种子，将第一轮的可规划候选逐一重放。"
                      "至少一条候选命中衡量这组候选的回放上界。", "",
                      "| 输出和约束 | 至少一条命中 | 第一个可规划候选命中 | Critic 选中即命中 |",
                      "|---|---:|---:|---:|"])
        for arm, name in NAMES.items():
            row = summary["val"][arm]["oracle"]
            lines.append(f"| {name} | {row['any_hit']}/{row['cases']} | {row['first_hit']}/{row['cases']} "
                         f"| {row['ranked_hit']}/{row['cases']} |")
    lines.extend(["", f"[逐状态回放](evaluation_epoch{epoch:03}.json) · "
                  "[完整动作模型训练记录](cfm/seed17/metrics.json)"])
    (out / f"REPORT_epoch{epoch:03}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--epoch", type=int, choices=(72, 522), default=72)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    epoch = args.epoch
    paths = {seed: args.out / "cfm" / f"seed{seed}" / f"epoch{epoch:03}.pt" for seed in SEEDS}
    missing = [(args.out, seed, 522) for seed, path in paths.items() if not path.is_file()]
    if missing:
        fit = partial(train, dataset=SUCCESS / "labels.h5", absolute=True)
        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            list(pool.map(fit, missing))
    for path in paths.values():
        if model(path).action_representation != ABSOLUTE_ACTION:
            raise ValueError(f"Expected complete next actions from {path}")
    current = read(MIXED / "expanded/selection.json")["selected"]
    states = comparison_states()
    jobs = []
    for seed in SEEDS:
        delta = SUCCESS / "cfm" / f"seed{seed}" / f"epoch{epoch:03}.pt"
        variants = {"delta": delta, "absolute_local": paths[seed], "absolute_global": paths[seed]}
        jobs.extend((*row, seed, current[str(seed)]["critic"], variants) for row in states)
    val_contexts = [row[1] for row in cases() if row[0] == "val"]
    probes = set(val_contexts[::2]) if epoch == 72 else set()
    results = evaluate(jobs, args.workers, unbounded={"absolute_global"}, oracle_contexts=probes)
    summary = summarize(results, NAMES)
    baseline_key = "success_72" if epoch == 72 else "success_matched"
    old = read(SUCCESS / "evaluation.json")["summary"]
    for split in ("train", "val"):
        for key in ("attempts", "first_hits", "hits_within_four"):
            assert old[split][baseline_key][key] == summary[split]["delta"][key], (split, key)
    write(args.out / f"evaluation_epoch{epoch:03}.json",
          {"epoch": epoch, "summary": summary, "seeds": SEEDS, "rows": results})
    report(args.out, epoch, results, summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
