# CFM 单次甩绳（Point It, Strike It 复现）

UR5e 做一次连续甩动，使 1.0 m 绳索的自由端轨迹经过三维目标点。成功判据为绳端到目标的最小距离 ≤ 5 cm。仓库只保留一条方法线：**单次全局 CFM**（`models/initial_cfm.py`），目标条件流匹配一次性生成整段甩动，无迭代、无历史。

## 环境

项目使用 **MuJoCo 4.0.0**。默认绳索由 30 段定长连杆和球铰构成，一维 Flex 网格贴合中心线并负责环境碰撞和非相邻绳段的自碰撞。段长由连杆几何决定。球铰的低刚度转动弹簧、粘性阻尼和摩擦允许绳索在回抽时折叠。空气阻力按各段质心的横向速度计算。默认模型使用 1 ms 物理步长、隐式积分和 10 ms 控制周期。

在项目根目录使用 Git Bash 创建并启用独立环境。原 `.venv` 与 `rope_manip` 共享依赖，可用于旧版复现。

```bash
python -m venv .venv-mj4
source .venv-mj4/Scripts/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## 复现

MuJoCo 4 默认使用 `data/mujoco4/` 和 `runs/mujoco4/`。以下流程从新物理下的轨迹开始采集和训练。

`python -m scripts.demo --part manual` 可回放带回抽的参考动作。TRACE 使用 `configs/action.yaml` 中的参考动作和随机扰动来探索甩绳轨迹。

### 绳索物理验证

```bash
python -m scripts.demo --part manual --out runs/mujoco4/rope_validation/current/reference.gif
python -m scripts.rope_bench
```

铰接绳在各球铰计入粘性阻尼和干摩擦，夹持区后的第一个可动铰额外模拟固定端的转动耗散。独立台架覆盖水平夹持下垂、弯绳自由下落、瞬时回抽、轴向推压、自由振荡、落地堆叠、绕圆柱和高速往复，结果写入 `runs/mujoco4/rope_validation/current/bench/`。台架记录的负接触距离表示穿透。球铰的等效刚度和耗散需要用同规格实绳标定。

仓库只保留一条 21 维动作链路：4 个等间隔关键点 × 5 个主动关节 + 1 个时长。目标始终是三维点。

```bash
# 采样留出目标，生成 TRACE 标签（21 维动作、3 维目标）
python -m datasets.build_workspace --split val --goals 30
python -m datasets.build_workspace --split test --goals 100
python -m datasets.build_dense_labels --workers 6
python -m scripts.train_initial --seed 17 --out runs/mujoco4/global_cfm_dense

# 数据核验、评估与演示
python -m scripts.audit_data
python -m scripts.evaluate --goals 100 --workers 6
python -m scripts.benchmark_sim --count 100 --all-physics
python -m scripts.demo --physics A --goal -0.5 0.3 0.6
```

`scripts.evaluate` 在缺少 checkpoint 时会跳过评估。候选筛选**完全靠仿真**：每个可行候选都在独立的规划环境中回放，按四项代价 `J = L_target + L_spd + L_lim + L_curv` 排序，只有代价最低的一个进入执行环境。默认用标称绳规划；`--planning-physics matched` 让规划绳与执行绳物理参数完全一致。

## 候选筛选：四项仿真代价

CFM 读取三维目标点并一次生成 K 个候选。关节位置、速度、加速度和总时长须通过样条规划检查。每个可行候选都在**独立的规划环境**中从同一静止状态完整回放，按四项代价之和排序：

```
J = L_target + L_spd + L_lim + L_curv
```

| 项 | 物理意图 | 计算 |
|---|---|---|
| `L_target` | 挥动结果与目标的偏差 | 绳端到目标点的最近距离 ÷ 5 cm |
| `L_spd` | 惩罚到达速度不足 | `speed_weight · min_speed / speed`，再加速不足惩罚 |
| `L_lim` | 约束关节限位与速度，保证物理可行 | `limit_weight · [ramp(位置余量)² + ramp(速度余量)²]` |
| `L_curv` | 偏好较直、平滑且可重复的挥动 | `curvature_weight · (κ / κ_ref)²`，普通 CEM 默认权重 `0.50`，κ 为弯曲最强 10% 控制帧的均方根曲率（m⁻¹） |

`L_lim` 的两项都是平方斜坡：余量大于阈值时为零，逼近限位时二次增长。`L_spd` 使用目标附近到达帧的绳端速度，而不是整段轨迹的 RMS 加速度。速度不足由 `L_spd` 和 gate 处理，候选仍会被完整评分。

`κ` 的算法：每个控制帧用相邻绳段的转角除以两段平均长度，得到各节点曲率；沿绳长加权平均曲率平方，取整次挥动中弯曲最强的 10% 控制帧平均并开方。直绳为零。论文的接受门槛只包含 `L_target`、`L_spd` 和 `L_lim`，`L_curv` 只影响 CEM 搜索和候选排序。

权重与参考值在 `configs/train.yaml` 的 `initial_cfm.planning`。执行成功仍按任务阈值判定。

规划回放在 `TrajectoryPlanner` 自己的 `RopeEnv` 里进行，执行环境只回放选中的一个动作。默认 `nominal` 用 1.0 m 标称绳规划，`matched` 让规划绳的物理参数与执行环境完全一致。`summary.json` 分别统计候选仿真次数与最终执行次数，逐目标记录所选动作的四项代价、规划曲率与执行误差。

## 数据与接口
- 动作固定为 **21 维**：4 个关节角关键点（行优先，`4 × 5`）+ 1 个总时长。`ActionSpace.plan()` 用 clamped 三次样条从 `home` 插值，并检查位置、速度、加速度（含区间内部极值）。
- 单位 SI：m / s / rad / kg。默认物理步长 1 ms，控制周期 10 ms。成功判据为绳端到目标最小距离 ≤ 5 cm。
- 目标固定为 3 维点坐标，不接受到达方向等附加维度。
- 空间划分按区域哈希：train < 65，val 65–79，test ≥ 80。
- 物理配置使用 `(mass, bend, damping)` 三元组，依次缩放绳质量、弯曲刚度和球铰阻尼。训练为 A/T1–T8，测试为 A–E。末端配重和短绳由 `tip_mass` / `length` 覆盖项控制。

## 目录

```text
assets/      UR5e + rope MuJoCo 模型
configs/     env / action / dataset / train
data/mujoco4/  initial 标签、workspace 目标
envs/        仿真、运动学、样条动作空间与共享度量
models/      flow_matching、initial_cfm、policy
datasets/    空间划分、TRACE 数据生成与数据加载
scripts/     solve、训练、评估、基准、演示
tests/       核心不变量与 Part 1 集成测试
runs/mujoco4/  global_cfm_dense/
```

## 数据划分与防泄露

- 训练物理：A、T1–T8；测试物理：A–E。
- `scripts/evaluate.py::library_start` 只查 `data/mujoco4/initial/dense_trace.h5` 的 `trajectories/train/A`。评估目标由 `datasets.build_workspace --split test` 生成，保存在 `data/mujoco4/workspace.npz`。
- 空间留出按区域哈希：train < 65，val 65–79，test ≥ 80。标签和目标使用各自的空间分区。

## 数据管线

`datasets/build_dense_labels` 直接调用 `datasets/trace_generate.py`（Algorithm 1）：从参考甩动出发，按最近绳端轨迹热启动 CEM 扩展 3 维锥体内的目标，再按生成树顺序细化，最后对每条通过回放检查的甩动做事后重标。动作始终是 21 维、目标始终是 3 维点。每个物理子步检查绳与地面、机械臂和绳自身的接触；在控制帧上检查主动关节最小位置余量 ≥ 2.5%、弯曲程度 ≤ 16 m⁻¹、峰值速度 ≥ 1.0 m/s。

`dense_trace.h5` 的 `train/A`、`val/A` 保存 `goal, action, trajectory_id, frame, speed_m_s`。`trajectories/{split}/A` 保存质量指标、碰撞标记、`tip64` 和完整绳节点数组；`offsets` 定位每条轨迹的控制帧。`scripts/audit_data` 会校验标签目标确实落在对应控制帧的绳端位置。

目标只取三维点坐标（按训练集统计量标准化，`goal_bands = 0` 时不加 Fourier 特征）。目标与时间嵌入调制全部六个 adaLN-Zero 块。训练时间均匀采样自 `U[0, 1]`，条件丢弃率 0、EMA 衰减 0.99；推理使用 50 步 Euler、无 CFG、初始噪声温度 1.0（`configs/train.yaml:initial_cfm`）。

