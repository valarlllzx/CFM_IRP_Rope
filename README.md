# CFM-IRP 三维动态绳索操作（重构版）

UR5e 做一次连续甩动，使 0.6 m 绳索的自由端轨迹经过三维目标点。仓库拆成**共享仿真底座**与**两条完全解耦的方法线**。

## 两条方法线

| | Part 1：单次全局 CFM | Part 2：三维 IRP |
|---|---|---|
| 生成 | 条件流匹配，输入只有目标 | 无生成模型，高斯扰动当前锚点 |
| 评价 | 无历史前向轨迹代理 | 三维 Delta Dynamics（世界坐标） |
| 迭代 | 无，只执行 1 次 | ≤5 次，Best-So-Far 锚点 + 自适应半径 CEM |
| 指标 | SR@1 | SR@5 |

拆分依据：v1–v4 诊断实测显示 Refinement CFM 从未跑赢高斯重采样（换生成器收益为 0），而仅把标量 Critic 换成三维 Delta Dynamics 就把 SR@5 从约 20% 提到约 67%。

## 环境

本机 `.venv` 为 Python 3.11，复用 `D:/ThrowRope/rope_manip/.venv/Lib/site-packages` 的 CPU 版 PyTorch 等依赖。**MuJoCo 必须是 3.4.0**：`mujoco.elasticity.cable` 在 4.x 已移除。

所有命令在项目根目录以模块方式运行：

```bash
.venv/Scripts/python.exe -m pytest -q
```

## 复现

```bash
# Part 2：多尺度扰动数据 → 训练 Delta Dynamics → 评估
.venv/Scripts/python.exe -m datasets.build_irp_dataset --per-physics 1200 --workers 4
.venv/Scripts/python.exe -m scripts.train_irp --seed 17 --out runs/irp_3d
.venv/Scripts/python.exe -m scripts.evaluate --parts 2 --goals 100 --workers 6

# Part 1：训练全局 CFM 与前向代理 → 单次评估
.venv/Scripts/python.exe -m scripts.train_initial --seed 17 --out runs/global_cfm
.venv/Scripts/python.exe -m scripts.train_proxy --out runs/global_cfm/proxy
.venv/Scripts/python.exe -m scripts.evaluate --parts 1 --model-dir runs/global_cfm \
    --proxy runs/global_cfm/proxy/checkpoint.pt

# 可视化与基准
.venv/Scripts/python.exe -m scripts.benchmark_sim --count 100 --all-physics
.venv/Scripts/python.exe -m scripts.demo --part 2 --physics A --goal -0.5 0.3 0.6 --out runs/demo.gif
```

`scripts.evaluate` 在缺少 checkpoint 时会自动跳过对应方法线。

## 数据与接口

- 动作是 **3 个关节角关键点（行优先，`3 × active_joints`）+ 3 段时长**，3 关节为 12 维、5 关节为 18 维。`ActionSpace.plan()` 用 clamped 三次样条从 `home` 插值，并检查位置、速度、加速度（含区间内部极值）。
- 单位 SI：m / s / rad / kg。物理步长 2 ms，控制周期 10 ms。成功判据为绳端到目标最小距离 ≤ 3 cm。
- 原始轨迹变长，NaN 补齐，`frames`（int16）标记有效长度。
- 空间划分按区域哈希：train < 65，val 65–79，test ≥ 80。
- 物理配置是 `(mass, bend, twist, damping)` 四元组；训练 A/T1–T8，测试 A–E。末端配重与短绳通过 `tip_mass` / `length` 覆盖项构造。

## 目录

```text
assets/      UR5e + rope MuJoCo 模型
configs/     env / action / dataset / train
data/        raw 轨迹、initial 标签、irp 扰动转移
envs/        仿真、运动学、样条动作空间与共享度量
models/      flow_matching、initial_cfm、delta_dynamics、trajectory_encoder、policy
datasets/    采集、空间划分、两套数据构建
scripts/     solve（两个求解器）、训练、评估、基准、演示
tests/       核心不变量与两条方法线的集成测试
runs/        global_cfm/ 与 irp_3d/
```

## 已知状态

Part 2 的三维 Delta Dynamics 已按 v4 的发现修正归一化（改为固定物理尺度，不再逐帧 z-score，因此短绳不再需要 ±6 裁剪）。Part 1 的前向代理全局 RMSE 约 2 cm，但**逐目标候选排序相关性仍弱**，尚未把候选覆盖率兑现成 SR@1；这是当前的主要开放问题。
