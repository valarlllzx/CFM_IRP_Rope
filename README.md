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

`python -m scripts.demo --part manual` 可回放带回抽的参考动作。TRACE 使用 `configs/action.yaml` 中的参考动作和随机扰动来探索甩绳轨迹。旧评估结果和 checkpoint 对应采集时的物理与控制参数，更新后需重新评估。

### 绳索物理验证

```bash
python -m scripts.demo --part manual --out runs/mujoco4/rope_validation/current/reference.gif
python -m scripts.rope_bench
```

铰接绳在各球铰计入粘性阻尼和干摩擦，夹持区后的第一个可动铰额外模拟固定端的转动耗散。独立台架覆盖水平夹持下垂、弯绳自由下落、瞬时回抽、轴向推压、自由振荡、落地堆叠、绕圆柱和高速往复，结果写入 `runs/mujoco4/rope_validation/current/bench/`。台架记录的负接触距离表示穿透。球铰的等效刚度和耗散需要用同规格实绳标定。

`scripts.demo_obstacles` 用当前绳索模型回放现有场景，并显示实际接触与目标距离。历史轨迹标签和 CFM checkpoint 对应采集时的物理参数，在当前模型下使用时需重新评估。

```bash
# 采集原始轨迹并按空间区域划分目标
for split in train val test; do
    python -m datasets.collect_rollouts --split "$split" --per-physics 1200 --workers 6
done
python -m datasets.build_workspace --split val --goals 30
python -m datasets.build_workspace --split test --goals 100

# 挖标签：热启动 CEM 挖高余量标签并归档每次甩动，再回放重标
python -m datasets.build_initial_dataset --goals 80 30 --physics A --workers 6 \
    --archive-out data/mujoco4/initial/swings.h5
python -m datasets.build_dense_labels --workers 6 --per-voxel 2
python -m scripts.train_initial --seed 17 --out runs/mujoco4/global_cfm_dense

# 数据核验、评估与演示
python -m scripts.audit_data
python -m scripts.evaluate --goals 100 --workers 6
python -m scripts.benchmark_sim --count 100 --all-physics
python -m scripts.demo --physics A --goal -0.5 0.3 0.6
```

`scripts.evaluate` 在缺少 checkpoint 时会跳过评估。候选筛选**完全靠仿真**：每个可行候选都在独立的规划环境中回放，按四项代价 `J = L_target + L_spd + L_lim + L_curv` 排序，只有代价最低的一个进入执行环境。默认用标称绳规划；`--planning-physics matched` 让规划绳与执行绳物理参数完全一致。

## 候选筛选：四项仿真代价

CFM 读取三维目标并一次生成 K 个候选。关节位置、速度、加速度和分段时长须通过样条规划检查。每个可行候选都在**独立的规划环境**中从同一静止状态完整回放，按四项无量纲代价之和排序：

```
J = L_target + L_spd + L_lim + L_curv
```

| 项 | 物理意图 | 计算 |
|---|---|---|
| `L_target` | 挥动结果与目标位姿的偏差 | 绳端最近距离 ÷ 5 cm；若给定目标方向 `d*`，再加 `direction_weight · ½(1 − cos∠(v_tip, d*))` |
| `L_spd` | 惩罚绳端运动突变，使挥动平滑可控 | `speed_weight · (RMS 绳端加速度 / 9.81)²` |
| `L_lim` | 约束关节限位与速度，保证物理可行 | `limit_weight · [ramp(位置余量)² + ramp(速度余量)²]` |
| `L_curv` | 偏好绳伸直的挥动，惩罚过度弯曲 | `curvature_weight · (κ / 10)²`，κ 为弯曲最强 10% 控制帧的均方根曲率（m⁻¹） |

`L_lim` 的两项都是平方斜坡：余量大于阈值时为零，逼近限位时二次增长。`L_spd` 用 RMS 加速度而不是最近帧速度——后者只在目标附近起作用，管不到整段挥动。最近帧绳速低于 `min_tip_speed_m_s` 的候选（贴上去"点"一下而不是甩过去）在评分前就被丢弃。

`κ` 的算法：每个控制帧用相邻绳段的转角除以两段平均长度，得到各节点曲率；沿绳长加权平均曲率平方，取整次挥动中弯曲最强的 10% 控制帧平均并开方。直绳为零。

权重与参考值在 `configs/train.yaml` 的 `initial_cfm.planning`。把三个辅助权重设为 0 就退化成纯最近距离排序。执行成功仍按 5 cm 判定。

规划回放在 `TrajectoryPlanner` 自己的 `RopeEnv` 里进行，执行环境只回放选中的一个动作。默认 `nominal` 用 1.0 m 标称绳规划，`matched` 让规划绳的物理参数与执行环境完全一致。`summary.json` 分别统计候选仿真次数与最终执行次数，逐目标记录所选动作的四项代价、规划曲率与执行误差。

## 四相机 RGB-D 感知装置

`assets/scene.xml` 在目标工作区的四角各放一台 RGB-D 相机，都看向工作区中心 `(0, 2.05, 1.32)`，`fovy = 62°`：

| 相机 | 位置 (m) | 用途 |
|---|---|---|
| `rgbd_front_left` | (−1.65, 0.35, 1.32) | 从机器人前方左角看目标区，能看到目标与低矮障碍的近侧 |
| `rgbd_front_right` | (1.65, 0.35, 1.32) | 前方右角，与左前相机共同覆盖近侧遮挡 |
| `rgbd_rear_left` | (−1.55, 3.65, 1.32) | 目标后方左角，补足远侧和柱状障碍背面 |
| `rgbd_rear_right` | (1.55, 3.65, 1.32) | 目标后方右角 |

四台相机分前后两排、左右对称，视线在目标区交会。前后对置保证任何单台相机看不到的柱背面（前墙、走廊、立柱）至少被对侧一台看到；左右对置消除单侧遮挡。深度按空场景背景差分离出前景，多视角点云合并、ROI 裁剪、体素下采样、离群点过滤，再做体素连通聚类并拟合贴地、按 4 cm 膨胀的 AABB。

感知精度由 `scripts/audit_perception.py` 核对：120 个随机场景、108 个真值包围盒全部检出，包围盒中心误差中位数约 0.006 cm、最大 1.6 mm，槽位编码与 oracle 一致。`scripts/capture_scene_clouds.py` 把成功场景的四路深度/RGB、合并点云、拟合盒和俯视图存到 `runs/mujoco4/figures/scene_clouds/`，便于目视检查。相机位姿变化时 `get_empty_background` 的缓存键（`_scene_camera_signature`）会失效，背景自动重算。

## 数据与接口
- 动作是 **3 个关节角关键点（行优先，`3 × active_joints`）+ 3 段时长**，3 关节为 12 维、5 关节为 18 维。`ActionSpace.plan()` 用 clamped 三次样条从 `home` 插值，并检查位置、速度、加速度（含区间内部极值）。
- 单位 SI：m / s / rad / kg。默认物理步长 1 ms，控制周期 10 ms。成功判据为绳端到目标最小距离 ≤ 5 cm。
- 原始轨迹变长，NaN 补齐，`frames`（int16）标记有效长度。
- 空间划分按区域哈希：train < 65，val 65–79，test ≥ 80。
- 物理配置使用 `(mass, bend, damping)` 三元组，依次缩放绳质量、弯曲刚度和球铰阻尼。训练为 A/T1–T8，测试为 A–E。末端配重和短绳由 `tip_mass` / `length` 覆盖项控制。

## 目录

```text
assets/      UR5e + rope MuJoCo 模型
configs/     env / action / dataset / train
data/mujoco4/  raw 轨迹、initial 标签
envs/        仿真、运动学、样条动作空间与共享度量
models/      flow_matching、initial_cfm、policy
datasets/    采集、空间划分、标签挖掘与 TRACE 重标
scripts/     solve、训练、评估、基准、演示
tests/       核心不变量与 Part 1 集成测试
runs/mujoco4/  global_cfm_dense/
```

## 数据划分与防泄露

- 训练物理：A、T1–T8；测试物理：A–E。
- `scripts/evaluate.py::library_start` 只查 `data/mujoco4/raw/train.h5`。评估目标从 `data/mujoco4/raw/test.h5` 抽取，保存在 `data/mujoco4/workspace.npz`。
- 空间留出按区域哈希：train < 65，val 65–79，test ≥ 80。标签和目标使用各自的空间分区。

## 数据管线

旧版只是对随机轨迹重标记，同一目标会混入擦边（2.5–3.0 cm）、贴界、高敏感度动作。新版 `datasets/build_initial_dataset.py` 改为 TRACE 风格：

1. **热启动**：用 `RolloutIndex.neighbors` 取目标附近的既有轨迹作为 CEM 初始种群（热启动候选本身也参与评分）。
2. **轨迹代价**：`J = d_min + λ_accel·加速度 + λ_clearance·余量不足`，偏好平滑且有裕度的甩动。
3. **高余量 + 多样性**：只保留 `d_min ≤ 15 mm`（远严于 5 cm 判据）且彼此动作间隔足够的标签，保留左甩/右甩两种模态。
4. **回退**：若某目标挖不到高余量解，仍保留 5 cm 内的库动作，避免该目标无监督。

### TRACE 过滤后的事后重标与 6×512 CFM

`datasets.build_dense_labels` 默认走 `datasets.build_trace_dense`：从 `swings.h5` 的 A 组取**全部**唯一动作，先用样条检查关节位置余量，再以 5 关节、18 维动作完整回放。每个物理子步检查绳与地面、机械臂和绳自身的接触。在控制帧上检查主动关节最小位置余量 ≥ 2.5%、弯曲程度 ≤ 16 m⁻¹、峰值速度 ≥ 0.45 m/s。边界采用训练挖掘目标各轴 1% 至 99% 分位数，并把下界压到 z ≤ 0.03 m、上界压到 z ≤ 1.25 m。重标使用实际时间间隔，保留速度 ≥ 0.45 m/s、离开起点 ≥ 0.12 m 的帧，并沿用空间哈希分区。

旧版只保留原挖掘目标 3 cm 内的动作（`source_hits`，约 3% 的候选），因此丢掉了大量与旧目标无关但本身干净的甩动；现在任何通过样条和回放检查的动作都会产生它途经每个体素的标签。回放候选数默认上限 25000（train）/ 5000（val），按覆盖新体素数量贪心选取，避免集中在旧目标附近。

每个 2.5 cm 体素保留 2 个来自**不同轨迹**的动作（`--per-voxel`）。分配时先按该轨迹已占体素数分桶，再按曲率、加速度和关节余量排序，防止单条低曲率轨迹垄断所有它穿过的体素。验证候选与训练候选按动作去重。`dense_trace.h5` 的 `train/A`、`val/A` 保存 `goal, action, trajectory_id, frame, speed_m_s`。`trajectories/{split}/A` 保存源行、挖掘目标、质量指标、碰撞标记、`tip64` 和完整绳节点数组；`offsets` 定位每条轨迹的控制帧。筛选计数存于各分区的 `audit` 属性。旧 `dense.h5` 可用 `--legacy` 复现。

目标按基座坐标除以 0.60 m，再拼接四频段空间 Fourier 特征。目标与时间嵌入调制全部六个 adaLN-Zero 块。训练时间取 `sigmoid(N(0.7, 1))`，默认条件丢弃率 0.10、EMA 衰减 0.99；推理使用 16 步 Heun、1.50 倍 CFG 和 0.70 初始噪声温度。旧 checkpoint 通过保存的标准化参数与旧 Euler 路径加载。

### 障碍物条件数据集（DeepSets）

`datasets/build_obstacle_dataset.py` 分三段构建障碍物条件数据，每段缓存到同一个 h5，可独立重跑：

1. `--stage swings`：采样轻快 5 关节甩动，在名义物理下回放一次，只保留通过质量检查（无碰撞、关节余量 ≥ 2.5%、曲率 ≤ 16 m⁻¹、峰值速度达标）的甩动，连同完整绳轨迹一起存下。
2. `--stage scenes`：按 `datasets/obstacle_scenes.py` 采样随机障碍场景（`clear/front_wall/below/above/left/right/slot/corridor` 八类，含目标位置），再用四相机 RGB-D 感知对每个场景检测包围盒，同时保存 oracle 与感知两套 11 维槽位编码。
3. `--stage labels`：对每个场景，用 KD-tree 找出末端经过目标 5 cm 内的甩动帧，再以**整条绳**做几何净空检查（`MIN_OBSTACLE_CLEARANCE_M = 2 cm`），为通过的场景生成 `(goal, obstacle, action, loss_weight)` 行。

**为什么几何标注是精确的**：非接触障碍不改变绳索轨迹——实测间隙小到 0.84 cm 时，`tip_trajectory` 与 `rope_trajectory` 仍与空场景逐位一致。因此空场景回放一次得到的轨迹，对每个它能通过的障碍场景都是合法回放，无需逐场景重跑仿真。唯一的例外是"借障碍物甩动"（允许接触）的轨迹，这类动作在推理时交给仿真规划器处理。

训练与验证按甩动 ID 互斥划分（`_swing_split_ids`），同一动作不会同时给两侧打标签。训练用 `python -m scripts.train_obstacle_cfm`，参数取自 `train.yaml:obstacle_cfm`；评估用 `python -m scripts.evaluate_obstacles`；`scripts/audit_perception.py` 核对感知精度，`scripts/audit_obstacle_labels.py` 核对标签覆盖与一致性。

**障碍条件丢弃**：训练时以 `obstacle_dropout`（默认 0.15）的比例把整条样本的障碍槽位清零，目标保持不变。清零后的槽位与"空场景"编码完全一致（补零槽位在标准化时已被置零），因此模型同时学会"有障碍时按几何避让"和"无障碍时退化为纯目标条件"，感知漏检或空场景不会把分布推出训练范围。注意：当前标签全部要求整条绳与障碍净空 ≥ 2 cm，`allow_contact=1` 的"借墙甩动"没有监督数据，这类场景在推理时仍由仿真规划器挑选带接触的回放。


## 障碍条件结果（MuJoCo 4）

`runs/mujoco4/obstacle_cfm2`（6×512，条件为相机感知槽位，`obstacle_dropout=0.15`，最佳 epoch 9，val 1.238）在 6 个命名场景 + 16 个随机场景上的 SR@1 为 **0.818**，平均末端误差 3.55 cm，机械臂碰撞 0，障碍碰撞率 0.136（均出现在 `front_blocking` 允许接触场景）。oracle 与 RGB-D 感知结果逐项相同，说明感知误差没有进入决策。

数据规模决定成败：此前 557 个唯一动作时 SR@1 为 0.000（最佳 val 1.593）；重建到 7138 条干净甩动 / 2405 个训练动作后，SR@1 提升到 0.818。剩余 4 个失败全部是左右侧向场景（`left/right/left_right`），误差 5.3–8.2 cm，无碰撞，属于动作精度不足而非避障失败；训练仍在 epoch 9 后回升（val 2.97），说明 2.4k 动作对 11.3 M 参数仍偏少。

## 历史结果（MuJoCo 3.4）

- Part 1 默认加载 `runs/global_cfm_dense`，候选全部用 MuJoCo 规划回放筛选。该配置在 100 个测试目标、种子 17、每目标 32 个候选、标称 A 上的 SR@1 为 95%。
- TRACE 数据（`dense_trace.h5`）配 6×512 CFM 后 Oracle@32 为 87（`runs/global_cfm_trace_v2`），低于 `runs/global_cfm_dense` 的 97，因此默认 checkpoint 未切换。
- 早期版本用学习到的前向代理（ForwardProxy）排序候选，在 100 个目标上标称绳 SR@1 为 81%。该选择器已删除：它的精度取决于选择器训练集规模，而仿真回放筛选用同一套物理就能直接拿到 95%，不需要额外的训练数据和 checkpoint。
