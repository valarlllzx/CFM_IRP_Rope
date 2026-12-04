# CFM-IRP 三维动态绳索操作

UR5e 做一次连续甩动，使 0.6 m 绳索的自由端轨迹经过三维目标点。默认控制 J1–J3，可切换到 J1–J5。五关节模式启用 J4（Wrist 1）和 J5（Wrist 2），J6（Wrist 3）固定在复位角。Initial CFM 根据目标生成动作，Refinement CFM 根据最近一次有效执行的动作、64 帧绳端轨迹和最近点误差重新生成完整动作。每个任务最多尝试 5 次，最近距离不大于 3 cm 即成功。

本机的实验产物为[实验报告](runs/evaluation/REPORT.md)、[评估数据](runs/evaluation/summary.json)和[策略动画](runs/evaluation/policy_demo.gif)。

## 环境

本机 `.venv` 复用 `D:/ThrowRope/rope_manip/.venv/Lib/site-packages` 中的 CPU 版 PyTorch、SciPy 等依赖。补装的 MuJoCo 3.4.0、HDF5 和 TensorBoard 位于本项目环境。MuJoCo 3.4.0 提供 `mujoco.elasticity.cable`，原环境的 MuJoCo 4.0.1 已移除该插件。独立安装时可用 Python 3.11 先安装 CPU 版 PyTorch，再安装 `requirements.txt`。

以下命令在项目根目录运行，Windows Git Bash 下可直接使用。环境激活后将 `.venv/Scripts/python.exe` 换成 `python` 即可。

```bash
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m scripts.benchmark_sim --count 100 --all-physics --out runs/benchmark.json
.venv/Scripts/python.exe -m scripts.demo --out runs/manual_demo.gif
```

## 仿真接口和数据

`RopeEnv.reset()` 恢复自然下垂稳定后的积分状态。`execute(action)` 接收三个按关节编号排列的角度关键点，随后是 3 段时间。默认三关节模式为 12 维，`RopeEnv(active_joints=5)` 为 18 维。对应 CFM 权重按各自的动作维数训练，原 12 维 checkpoint 可继续加载。关节角用 rad，时间用 s，位置用 m。用 clamped cubic spline 插值，对关节位置、速度、加速度检查连续区间极值。仿真采用机械臂重力补偿、限矩位置控制和固定关节等式约束。FK 和有界位置 IK 位于 `envs/kinematics.py`。策略直接输出关节动作，执行路径直接做样条插值。

控制和记录均为 100 Hz，物理步长 2 ms。绳索有 20 个离散段，总质量 25 g。绳端在样条结束后继续记录 0.25 s。HDF5 中的原始变长轨迹以 `frames` 标记长度，余位填 NaN。网络轨迹将完整记录统一重采样到 64 帧，原始动作中的三个持续时间保留时间尺度。碰撞标记来自控制周期末采样，依次为绳索与地面、与机械臂、绳索自碰撞。

## 三关节和五关节对照

从三关节数据抽取配对动作，保留 J1–J3 关键点及三段时长，为五关节组额外采样 J4、J5。两组在相同的可达目标上训练 Initial CFM，每个目标的监督标签数相同，各用三个种子训练。测试沿用 [CMA-ES 与远场实验](runs/chain_experiment/REPORT.md)的普通、远场目标和五次执行预算，并增加一组两种配置都有参考解的远场目标。[关节对照报告](runs/joint_experiment/REPORT.md)

本轮五关节采样覆盖的普通和远场体素均增加约 10%。标称普通任务的五次命中率为三关节 21.1%、五关节 12.2%。共享可达远场的五次命中率分别为 10.0% 和 7.5%，配对差值的 95% 区间包含零。

```bash
.venv/Scripts/python.exe -m scripts.benchmark_sim --active-joints 5 --count 100 --out runs/joint_experiment/benchmark5.json
.venv/Scripts/python.exe -m scripts.joint_experiment.collect --workers 6
.venv/Scripts/python.exe -m scripts.joint_experiment.prepare
.venv/Scripts/python.exe -m scripts.joint_experiment.fit
.venv/Scripts/python.exe -m scripts.joint_experiment.evaluate --workers 6
.venv/Scripts/python.exe -m scripts.joint_experiment.report
```

## 五关节反馈 CFM

五关节反馈条件使用 3 维目标、18 维上次动作、64 × 3 绳端相对腕端轨迹及 3 维误差。积分得到 18 维动作增量，与上次动作相加后送入五关节执行器，J6 仍固定。训练样本由五关节 Initial CFM 的实际失败和局部 CMA-ES 逐步执行得到，HDF5 同时保存相邻两次的动作、绳端反馈和增量标签。普通、远场分别训练三个种子。评估复用五关节重采样的相同首轮动作和五次预算。[五关节反馈实验报告](runs/joint_refinement18/REPORT.md)

普通和远场分别取得 509 和 729 条训练转移。原远场标称测试中，反馈五次命中率为 6.7%，重采样为 3.9%；共享可达远场均为 7.5%。普通任务末端加 2 g 时，反馈为 10.6%，重采样为 17.2%。

```bash
.venv/Scripts/python.exe -m scripts.joint_refinement.collect ordinary --workers 4
.venv/Scripts/python.exe -m scripts.joint_refinement.collect far --workers 4
.venv/Scripts/python.exe -m scripts.joint_refinement.fit --jobs 4
.venv/Scripts/python.exe -m scripts.joint_refinement.evaluate --workers 6
.venv/Scripts/python.exe -m scripts.joint_refinement.report
```

## 复现实验

```bash
.venv/Scripts/python.exe -m datasets.collect_rollouts --split train --per-physics 1200 --workers 4
.venv/Scripts/python.exe -m datasets.collect_rollouts --split val --per-physics 150 --workers 3
.venv/Scripts/python.exe -m datasets.collect_rollouts --split test --per-physics 260 --workers 3
.venv/Scripts/python.exe -m datasets.build_workspace --goals 100
.venv/Scripts/python.exe -m datasets.build_initial_dataset
.venv/Scripts/python.exe -m datasets.build_refine_dataset --max-goals 750
.venv/Scripts/python.exe -m scripts.audit_data
```

训练分布为标称 A 和另外 8 组质量、弯曲刚度、扭转刚度、阻尼倍率。测试环境 B、C、D、E 使用训练中未出现的参数组合。A 的训练、验证、测试轨迹分别采样。目标按 15 cm 空间块划分，并在块边界保留缓冲。动态绳端轨迹以 5 cm 体素建索引，目标重标记使用离初始点足够远且速度足够高的帧。同一目标的初始动作标签来自 3 cm 邻域。反馈配对在同一物理配置内完成，要求前一次失败且下一个动作至少改善 1.5 cm。

对 500 条调试轨迹，可将采集输出设为 `data/raw/pilot_stable.h5`，再用
`datasets.build_initial_dataset --train data/raw/pilot_stable.h5 --physics A --out data/initial/pilot.h5`
构造小数据集。`scripts.check_overfit` 在其中 6 个间隔较远的真实训练目标上验证拟合并执行生成动作。

对随机种子 17、31、75 分别训练四个主要模型，种子 17 另外训练三个部分反馈模型。可通过 `scripts.train_suite --resume` 执行同一组训练，或逐个复现。

```bash
.venv/Scripts/python.exe -m scripts.train_initial --seed 17 --out runs/seed17/initial
.venv/Scripts/python.exe -m scripts.train_initial --seed 17 --out runs/seed17/mlp --regression
.venv/Scripts/python.exe -m scripts.train_refine --seed 17 --out runs/seed17/refine
.venv/Scripts/python.exe -m scripts.train_refine --seed 17 --out runs/seed17/mlp_refine --regression
.venv/Scripts/python.exe -m scripts.train_refine --seed 17 --out runs/seed17/ablate_goal --feedback goal
.venv/Scripts/python.exe -m scripts.train_refine --seed 17 --out runs/seed17/ablate_previous --feedback previous
.venv/Scripts/python.exe -m scripts.train_refine --seed 17 --out runs/seed17/ablate_error --feedback error
.venv/Scripts/python.exe -m scripts.evaluate --ablation-physics A D
.venv/Scripts/python.exe -m scripts.report_results
```

评估对每个环境使用同一批 100 个标称可达的测试目标。除随机动作与直接 MLP 外，各方法共享首轮 Initial CFM 的采样种子。多轮方法使用同样的五次尝试预算。每次先按运动学约束筛选最多 16 个生成候选，再实际执行首个有效候选。迭代策略输入只含目标和最近反馈。详细试次记录保存在 `runs/evaluation/*_trials.json.gz`，汇总在 `summary.json`，包含跨随机种子按目标配对 bootstrap 的区间。独立生成 50 个动作的多模态实验报告通过约束的数量、成功次数以及成功动作的路径差异。

第二阶段数据增强使用训练区域内的目标采集 Initial CFM 的真实失败，在相同物理配置的训练库中匹配改善至少 1.5 cm 的成功动作。它在种子 17 离线反馈模型上继续训练，单独与原反馈模型和重采样在留出验证目标上比较。

```bash
.venv/Scripts/python.exe -m datasets.build_workspace --split val --raw data/raw/val.h5 --out data/workspace_val.npz --goals 50
.venv/Scripts/python.exe -m datasets.augment_refine_dataset --workers 2
.venv/Scripts/python.exe -m scripts.train_refine --dataset data/refinement/augmented.h5 --init-checkpoint runs/seed17/refine/checkpoint.pt --epochs 18 --learning-rate 0.00025 --threads 1 --out runs/seed17/augmented
.venv/Scripts/python.exe -m scripts.validate_augmentation
```

可在指定模型与目标上生成 GIF。目标坐标可以从测试结果的逐任务记录中读取。

```bash
.venv/Scripts/python.exe -m scripts.demo --run runs/seed17 --physics A --goal -0.5 0.3 0.6 --out runs/policy_demo.gif
```
