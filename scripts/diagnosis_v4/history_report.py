"""Render the held-out comparison and evidence for the two history experiments."""

import argparse
from pathlib import Path

from scripts.diagnosis_v3.common import read
from scripts.diagnosis_v4.history_data import OUT, TEST_PHYSICS


PHYSICS = {"A": "标称绳", "tip_2g": "绳端 +2 g", "length_090": "绳长 ×0.90"}
DDN = {"frozen": "v3 原始 DDN", "clipped": "v3 DDN＋输入裁剪", "last": "单次反馈残差 DDN",
       "history": "多轮历史残差 DDN"}
CFM = {"gaussian": "高斯残差", "cfm_last": "单次反馈 CFM", "cfm_history": "多轮历史 CFM",
       "gaussian_cem": "高斯残差＋CEM", "cfm_history_cem": "多轮历史 CFM＋CEM"}


def interval(row):
    low, high = row["ci95"]
    return f"{row['mean'] * 100:+.1f} [{low*100:+.1f}, {high*100:+.1f}]"


def closed_loop_table(data, labels):
    lines = ["| 方法 | 标称 SR@5 | +2 g SR@5 | 短绳 SR@5 |",
             "|---|---:|---:|---:|"]
    for key, description in labels.items():
        values = [data["results"][physics]["methods"][key] for physics in TEST_PHYSICS]
        fields = " | ".join(f"{row['hits']}/{row['cases']}（{row['hits']/row['cases']:.1%}）" for row in values)
        lines.append(f"| {description} | {fields} |")
    return lines


def comparisons(data, names):
    lines = ["| 配对差值（百分点，95% 区间） | 标称 | +2 g | 短绳 |", "|---|---:|---:|---:|"]
    for key, label in names:
        cells = [interval(data["results"][physics]["paired"][key]) for physics in TEST_PHYSICS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def build(out):
    audit = read(out / "normalization_audit.json")["length_090"]
    accuracy = read(out / "dynamics_accuracy.json")
    dynamics = read(out / "ddn_closed_loop.json")
    lines = [
        "# 诊断 v4 · 多轮历史 Delta Dynamics 与 CFM", "",
        "## 1. 历史条件化 Delta Dynamics", "",
        "同一组预先规划的动作分别在不同绳索环境执行。训练覆盖标称、三组质量／刚度／阻尼组合、"
        "绳端 +1 g 和 +3 g、绳长 ×0.95 和 ×1.05。测试使用留出的目标，"
        "其中 +2 g 和 ×0.90 是训练中未出现的设置。历史前缀只纳入目标仍未命中的有效尝试。"
        f"轨迹预测训练、验证、测试分别有 {accuracy['samples']['train']:,}、"
        f"{accuracy['samples']['val']}、{accuracy['samples']['test']} 条真实候选响应。", "",
        "最初直接复用了 v3 的轨迹标准化。短绳实测轨迹形状正常，首帧竖直坐标因训练标准差只有 "
        f"{audit['scale_m']:.2e} m，在标准化后达 {audit['max_standardized']:,.0f}。"
        "最终新增 ±6 标准差裁剪作为单独对照。裁剪只应用在冻结模型的标准化轨迹输入，"
        "历史编码器仍读取原量级世界坐标和实际响应变化。", "",
        "历史模型使用一个 64 维、4 头注意力层读取至多四次实测失败。每个 token 包含动作、世界坐标绳端轨迹、"
        "与前一次的动作和轨迹变化，以及冻结模型的实测预测残差。模型输出候选轨迹的残差修正，"
        "再用预测的世界坐标轨迹计算目标距离。单次对照用同一容量、同一训练样本，只提供最后一次测量并屏蔽历史变化。", "",
        "| 轨迹坐标 RMSE (cm) | 标称 | +2 g | 短绳 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in DDN.items():
        values = [accuracy["test"][physics]["all"][key] for physics in TEST_PHYSICS]
        lines.append(f"| {label} | " + " | ".join(f"{100*r:.2f}" for r in values) + " |")
    lines.extend(["", f"按验证轨迹 RMSE 选出「{DDN[accuracy['selected']]}」用于后续离线搜索和 CFM 对照。"
                  "v3 报告的 5.59 cm 来自原有回放划分，本表在共同的新测试候选上复算。", "",
                  "闭环统一使用旧 Initial CFM 和高斯残差 CEM，最近一次有效尝试作局部锚点。"
                  "以 v4 快速验证 A 的同条件 120 个测试目标和随机种子复跑，两种原有环境的基线逐例相符。"
                  "各组最多五次真实执行，内部用 16 个高斯候选和两轮各 64 个代理提案。"
                  "初始模型与实验训练均采用种子 17，配对区间按测试目标重采样。", "",
                  *closed_loop_table(dynamics, DDN), "",
                  *comparisons(dynamics, (("clipped_vs_frozen", "输入裁剪相对 v3"),
                                          ("history_vs_clipped", "多轮模型相对仅裁剪"),
                                          ("history_vs_last", "多轮相对单次残差模型"))), "",
                  "[预测误差数据](dynamics_accuracy.json) · [闭环逐例回放](ddn_rollouts.json.gz) · "
                  "[标准化审计](normalization_audit.json)", ""])
    if (out / "unclipped_trial/dynamics_accuracy.json").exists():
        lines.extend(["[首次未裁剪试验](unclipped_trial/dynamics_accuracy.json)", ""])
    swap_path = out / "dynamics_swap.json"
    if swap_path.exists():
        swap = read(swap_path)
        lines.extend(["保留当前真实锚点和候选，替换成相同动作在另一物理环境下的历史响应。"
                      "下表只比较至少有两次失败的前缀。", "",
                      "| 环境 | 候选 | 正确历史 RMSE (cm) | 替换历史 RMSE (cm) |", "|---|---:|---:|---:|"])
        for physics in TEST_PHYSICS:
            r = swap[physics]
            lines.append(f"| {PHYSICS[physics]} | {r['candidates']} | "
                         f"{100*r['true_rmse_m']:.2f} | {100*r['swapped_rmse_m']:.2f} |")
        lines.extend(["", "[轨迹替换对照](dynamics_swap.json)", ""])
    teacher_path = out / "teacher_summary.json"
    if teacher_path.exists():
        teacher = read(teacher_path)
        lines.extend(["## 2. 高预算物理教师及历史 CFM", "",
                      "每个真实失败状态先运行 CMA-ES，最多执行 32 次，再使用选定 DDN 从 32 个初始高斯提案"
                      "做三轮各 96 个代理提案，去重和分散后最多择 32 个动作实际回放。"
                      "监督标签依据真实结果排序并去重，每状态最多 16 条。"
                      "命中或真实误差至少改善 1 mm 才进入标签，训练进一步提高命中和高改善幅度的权重。", "",
                      "| 划分 | 失败上下文 | CMA 实际执行 | DDN 引导实际执行 | CMA 有命中 | DDN 引导有命中 | 两组候选合计有命中 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for split, row in teacher["statistics"].items():
            n = row["contexts"]
            guided = row.get("with_guided_hit", "—")
            lines.append(f"| {split} | {n} | {row['cma_executed']:,} | {row['guided_executed']:,} | "
                         f"{row['with_cma_hit']}/{n} | {guided}/{n} | {row['with_any_hit']}/{n} |")
        train = teacher["statistics"]["train"]
        length_counts = "／".join(str(train["depth"].get(str(i), 0)) for i in range(1, 5))
        lines.extend(["", f"训练侧 CMA 和 DDN 引导分别找到 {train['cma_hits']:,} 和 {train['guided_hits']:,} "
                      f"个命中动作。长度为 1 至 4 的失败历史数量依次为 {length_counts}。"])
        lines.extend(["", "CFM 使用世界坐标下的「绳端位置减目标」64 帧轨迹，另输入实际动作、最近点误差向量、"
                      "其归一化时间相位和绳端速度。最多四轮失败经单层自注意力聚合，"
                      "速度场使用 Fourier 流时间编码和三个 AdaLN 残差块，输出相对最后一次有效动作的 18 维修正。"
                      "输入按名义绳长 0.60 m 缩放，部署时不需要输入真实绳长。"
                      "两种 CFM 用相同的训练数据和主干，单次版只读最后一个 token。推理目标改善率从训练集分位数取两档。", ""])
    path = out / "cfm_label_summary.json"
    if path.exists():
        label = read(path)["splits"]
        lines.extend([f"训练／验证使用 {label['train']['rows']:,}／{label['val']['rows']} 条修正标签，"
                      f"其中直接命中 {label['train']['hits']:,}／{label['val']['hits']} 条。", ""])
        if (out / "cfm_selection.json").exists():
            lines.extend(["两种 CFM 的快照都按验证集实测命中和改善选取。[物理快照选择](cfm_selection.json)", ""])
    path = out / "cfm_closed_loop.json"
    if path.exists():
        data = read(path)
        lines.extend(["所有生成器使用同一选定评分器。直接筛选时各生成 16 条候选，"
                      "对接 CEM 时各使用 16 条起始候选和两轮各 64 个额外代理提案。每轮实际执行一个。", "",
                      *closed_loop_table(data, CFM), "",
                      *comparisons(data, (("cfm_history_vs_gaussian", "多轮 CFM 相对高斯"),
                                          ("cfm_history_vs_cfm_last", "多轮 CFM 相对单轮 CFM"),
                                          ("cfm_history_cem_vs_gaussian_cem", "固定 CEM 预算，多轮 CFM 初始化相对高斯初始化"))),
                      "", "[高预算教师统计](teacher_summary.json) · [逐例闭环测试](cfm_rollouts.json.gz)", ""])
    path = out / "cfm_oracle_summary.json"
    if path.exists():
        results = read(path)
        lines.extend(["### 固定失败历史的候选覆盖上界", "",
                      "对测试库中至少有两次失败的状态，逐一执行三种生成器的 16 条候选中可规划的动作。"
                      "同一状态至少有一条命中计为 Oracle 成功，这些额外回放属于离线审计。", "",
                      "| 环境 | 高斯 Oracle@16 | 单次 CFM Oracle@16 | 多轮 CFM Oracle@16 | 多轮相对高斯（百分点，95% 区间） |",
                      "|---|---:|---:|---:|---:|"])
        for physics in TEST_PHYSICS:
            item = results[physics]
            fields = [f"{r['oracle']}/{r['cases']}" for r in item["methods"].values()]
            lines.append(f"| {PHYSICS[physics]} | " + " | ".join(fields) + f" | {interval(item['history_vs_gaussian'])} |")
        lines.extend(["", "[Oracle 逐候选物理结果](cfm_oracle_replays.json.gz)", ""])
        lines.extend(["## 复现", "", "在项目根目录使用已有的虚拟环境。已有回放和训练产物会被复用。", "",
                      "```bash",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_data",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_dynamics",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_eval ddn",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_swap",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_teacher",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_cfm",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_eval cfm",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_oracle",
                      ".venv/Scripts/python.exe -m scripts.diagnosis_v4.history_report",
                      "```", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    build(args.out)


if __name__ == "__main__":
    main()
