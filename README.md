# CFM-IRP 三维动态绳索操作（重构版）

UR5e 做一次连续甩动，使 0.6 m 绳索的自由端轨迹经过三维目标点。仓库拆成**共享仿真底座**与**两条完全解耦的方法线**。

## 两条方法线

| | Part 1：单次全局 CFM | Part 2：三维 IRP |
|---|---|---|
| 生成 | 条件流匹配，输入只有目标 | 无生成模型，高斯扰动当前锚点 |
| 评价 | 在独立 MuJoCo 规划环境回放可行候选，按轨迹代价选优 | 三维 Delta Dynamics（世界坐标） |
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

# Part 1：固定使用标称绳规划，每个目标最多 32 次候选仿真，最终执行一次
.venv/Scripts/python.exe -m scripts.evaluate --parts 1 --planning-physics nominal --out runs/part1_simulation/nominal

# 已知测试绳物理参数时，复制到独立规划环境
.venv/Scripts/python.exe -m scripts.evaluate --parts 1 --physics length_090 --planning-physics matched --out runs/part1_simulation/matched

# 复现旧的学习选择器对照
.venv/Scripts/python.exe -m scripts.train_length_proxy
.venv/Scripts/python.exe -m scripts.evaluate --parts 1 \
    --proxy runs/part1_controlled/length_proxy/checkpoint.pt --out runs/part1_controlled/length

# 绳长未知时，按训练绳长的平均软失败率选择动作
.venv/Scripts/python.exe -m scripts.evaluate --parts 1 --unknown-length \
    --proxy runs/part1_controlled/length_proxy/checkpoint.pt --out runs/part1_controlled/blind

# 在同一批候选上比较两个选择器；逐个仿真仅用于计算事后上限
.venv/Scripts/python.exe -m scripts.compare_cfm --physics length_090 \
    --proxies runs/global_cfm_dense/proxy_traj_wide/checkpoint.pt runs/part1_controlled/length_proxy/checkpoint.pt \
    --out runs/part1_controlled/short_oracle.json

# 可视化与基准
.venv/Scripts/python.exe -m scripts.benchmark_sim --count 100 --all-physics
.venv/Scripts/python.exe -m scripts.demo --part 2 --physics A --goal -0.5 0.3 0.6 --out runs/demo.gif
```

`scripts.evaluate` 在缺少 checkpoint 时会自动跳过对应方法线。

## Part 1 候选轨迹代价

CFM 读取三维目标并一次生成候选。关节位置、速度、加速度和分段时长须通过样条规划检查。每个可行候选均从同一静止状态开始仿真，数值失败的候选丢弃。按全部控制帧计算无量纲代价：

`J = d / 0.03 + 0.10 × max(0, 1 − v / 0.45)² + 0.05 × max(0, 1 − m / 0.05)² + 0.10 × (κ / 10)²`

`d` 是绳端到目标的最近距离（m），`v` 是最近帧绳端速度（m/s），`m` 是整段预测轨迹中主动关节距最近位置限位的最小余量，按各关节活动范围归一化。

`κ` 表示绳身弯曲程度（m⁻¹）。每个控制帧用相邻绳段的转角除以两段平均长度，得到各节点曲率；沿绳长加权平均曲率平方，再取整次挥动中弯曲最强的 10% 控制帧平均并开方。直绳的曲率项为零，局部折弯和挥动途中的急弯都会增加代价。将 `curvature_weight` 设为 0 可复现原三项代价。

权重和参考值位于 `configs/train.yaml` 的 `initial_cfm.planning`，距离尺度取自 `configs/dataset.yaml` 的成功阈值。将三个辅助权重设为 0 即按最近距离排序。执行成功仍按 3 cm 判定。

默认 `nominal` 使用 60 cm 标称绳规划。`matched` 使用当前执行环境的物理参数，用于评估模型完全匹配的情形。`summary.json` 分别统计候选仿真和最终执行次数，逐目标文件记录所选动作的四项代价、规划曲率及其执行误差。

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

## 数据划分与防泄露

- 训练物理：A、T1–T8；测试物理：A–E。
- `datasets/build_irp_dataset.py` 只用 **A、T3、tip_1g、tip_3g、length_095、length_105**，`tip_2g` 与 `length_090` 严格留给测试（未知配重 / 未知短绳）。
- `scripts/evaluate.py::library_start` 只查 `data/raw/train.h5`。评估目标来自 `data/workspace.npz`，而该文件本身是从 `test.h5` 抽取的——若查询 `test.h5` 会让 Part 2 第 0 轮直接命中答案。
- 空间留出按区域哈希：train < 65，val 65–79，test ≥ 80。实测 train.h5 在测试区目标上**没有任何动态帧覆盖**（0/100），空间划分有效。

## Part 1 数据管线

旧版只是对随机轨迹重标记，同一目标会混入擦边（2.5–3.0 cm）、贴界、高敏感度动作。新版 `datasets/build_initial_dataset.py` 改为 TRACE 风格：

1. **热启动**：用 `RolloutIndex.neighbors` 取目标附近的既有轨迹作为 CEM 初始种群（热启动候选本身也参与评分）。
2. **轨迹代价**：`J = d_min + λ_accel·加速度 + λ_clearance·余量不足`，偏好平滑且有裕度的甩动。
3. **高余量 + 多样性**：只保留 `d_min ≤ 15 mm`（严于 3 cm 判据）且彼此动作间隔足够的标签，保留左甩/右甩两种模态。
4. **回退**：若某目标挖不到高余量解，仍保留 3 cm 内的库动作，避免该目标无监督。

### TRACE 过滤后的事后重标与 6×512 CFM

`datasets.build_dense_labels` 默认走 `datasets.build_trace_dense`：从 `selector_rows_large.h5` 的 A 组取**全部**唯一动作，先用样条检查关节位置余量，再以 5 关节、18 维动作完整回放。每个物理子步检查绳与地面、机械臂和绳自身的接触。在控制帧上检查主动关节最小位置余量 ≥ 2.5%、弯曲程度 ≤ 16 m⁻¹、峰值速度 ≥ 0.45 m/s。边界采用训练挖掘目标各轴 1% 至 99% 分位数，并把下界压到 z ≤ 0.03 m、上界压到 z ≤ 1.25 m。重标使用实际时间间隔，保留速度 ≥ 0.45 m/s、离开起点 ≥ 0.12 m 的帧，并沿用空间哈希分区。

旧版只保留原挖掘目标 3 cm 内的动作（`source_hits`，约 3% 的候选），因此丢掉了大量与旧目标无关但本身干净的甩动；现在任何通过样条和回放检查的动作都会产生它途经每个体素的标签。回放候选数默认上限 25000（train）/ 5000（val），按覆盖新体素数量贪心选取，避免集中在旧目标附近。

每个 2.5 cm 体素保留 2 个来自**不同轨迹**的动作（`--per-voxel`）。分配时先按该轨迹已占体素数分桶，再按曲率、加速度和关节余量排序，防止单条低曲率轨迹垄断所有它穿过的体素。验证候选与训练候选按动作去重。`dense_trace.h5` 的 `train/A`、`val/A` 保存 `goal, action, trajectory_id, frame, speed_m_s`。`trajectories/{split}/A` 保存源行、挖掘目标、质量指标、碰撞标记、`tip64` 和完整绳节点数组；`offsets` 定位每条轨迹的控制帧。筛选计数存于各分区的 `audit` 属性。旧 `dense.h5` 可用 `--legacy` 复现。

目标按基座坐标除以 0.60 m，再拼接四频段空间 Fourier 特征。目标与时间嵌入调制全部六个 adaLN-Zero 块。训练时间取 `sigmoid(N(0.7, 1))`，默认条件丢弃率 0.10、EMA 衰减 0.99；推理使用 16 步 Heun、1.50 倍 CFG 和 0.70 初始噪声温度。旧 checkpoint 通过保存的标准化参数与旧 Euler 路径加载。

```bash
.venv/Scripts/python.exe -m datasets.build_dense_labels --workers 8
.venv/Scripts/python.exe -m scripts.train_initial --out runs/global_cfm_trace --epochs 30 --warmup-epochs 2 --learning-rate 0.0004 --threads 6 --seed 17
.venv/Scripts/python.exe -m scripts.compare_cfm --models runs/global_cfm_dense runs/global_cfm_trace --proxies --physics A --goals 100 --out runs/global_cfm_trace/comparison.json
```

## 已知状态

- Part 2 的三维 Delta Dynamics 已修正归一化（固定物理尺度，不再逐帧 z-score，短绳不再需要 ±6 裁剪）。
- Part 1 默认加载 `runs/global_cfm_dense` 并用 MuJoCo 规划。历史轨迹选择器可通过 `--proxy runs/global_cfm_dense/proxy_traj_wide/checkpoint.pt` 复现。该选择器在 100 个测试目标、种子 17、每目标 32 个候选时，标称绳、2 g 配重及 54 cm 短绳的 SR@1 分别为 81%、71%、23%。
- 长度条件实验使用仿真配置提供的精确绳长。生成器仍只看目标，选择器按提供的长度修正预测轨迹；54 cm 留作测试。三种条件的 SR@1 分别为 81%、71%、72%。指定 `--unknown-length` 时，选择器对 57、60、63 cm 等权评分，三种条件的结果为 76%、66%、27%。
- TRACE 数据（`dense_trace.h5`，138,719 train 标签 / 11,762 条干净轨迹）配 6×512 CFM 后，Oracle@32 从 50 升到 87（`runs/global_cfm_trace_v2`），但仍低于 `runs/global_cfm_dense` 的 97；配同一轨迹选择器的 SR@1 为 87% / 74% / 17%（A / tip_2g / length_090），A 略高于 dense 的 81%，短绳明显更低。该线仍在调参，默认 checkpoint 未切换。
- Part 2 的完整 SR@5 基准尚未运行，需要先完成 `build_irp_dataset` 全量采集。
