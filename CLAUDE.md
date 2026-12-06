# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A reproduction of the *Point It, Strike It* task: a UR5e swings a 0.6 m rope once so the free tip passes through a 3-D goal point; success is min tip–goal distance ≤ 5 cm. The repository keeps the task scene, robot and rope setup, network architecture and training-data generation from that paper, and **one method line**:

- **Single-shot global CFM** (`models/initial_cfm.py`): goal-only conditional flow matching over the whole swing. No iteration, no history. At inference it draws K candidates and exactly one action is executed (SR@1). Selection is **simulation-only**: every feasible candidate is replayed in a separate MuJoCo planning environment (`scripts/trajectory_planner.py`) and ranked by `J = L_target + L_spd + L_lim + L_curv`.

Two earlier selector approaches were removed and must not come back: an iterative-residual line (Part 2, 3-D IRP with a learned delta-dynamics model), and a learned forward proxy (`ForwardProxy`) that predicted each candidate's tip trajectory. The simulation planner reaches 95% SR@1 on nominal A with no selector training set and no extra checkpoint, so a learned ranker has no accuracy argument.

## Environment

- Use the isolated `.venv-mj4` environment with MuJoCo 4.0.0. The legacy `.venv` shares packages with `rope_manip`.
- Run modules from the repository root after `source .venv-mj4/Scripts/activate` in Git Bash.

## Commands

```bash
python -m pytest -q
python -m pytest -q tests/test_cfm.py    # one file
python -m pytest -q tests/test_reset.py -k reproduces

# Build TRACE labels, train CFM, then evaluate single-shot
python -m datasets.build_dense_labels --workers 8
python -m scripts.train_initial --seed 17 --out runs/mujoco4/global_cfm_dense
python -m scripts.evaluate --model-dir runs/mujoco4/global_cfm_dense --goals 100

# Visual checks
python -m scripts.benchmark_sim --count 100 --all-physics
python -m scripts.demo --physics A --goal -0.5 0.3 0.6
```

See `README.md` for raw collection and label mining before training. `scripts.evaluate` skips evaluation when the checkpoint is missing.

## Architecture

### `envs/` — shared core

- `rope_env.py`: assembles scene.xml + ur5e.xml + rope.xml at runtime. `RopeEnv.execute(action)` runs one swing. The settled state is snapshotted once in `__init__` and restored by `reset(goal)`, which writes the goal into `mocap_pos[0]`; determinism is a tested invariant. `obstacles=((radius, xyz), ...)` injects sphere geoms (the reserved obstacle slot); `execute(..., record_collision=False)` skips contact bookkeeping for training-data collection.
- `trajectory.py`: the action contract. An action is **3 joint-angle waypoints (row-major, `3 × active_joints`) followed by 3 segment durations** — 12-D for 3 active joints, 18-D for 5. `plan()` builds a clamped cubic spline from `home` and rejects position/velocity/acceleration violations, including at interior extrema. Also holds the shared scoring helpers `measure()`, `nearest_frame()`, `goal_error()` and `resample(..., 64)`.
- `kinematics.py` (FK + bounded IK), `robot_controller.py` (`JOINTS` order, ctrl writing), `config.py` (the single YAML loader).

### `models/`

- `flow_matching.py`: `ConditionalFlow` base plus `VelocityField` — Fourier time embedding + AdaLN residual blocks. The Fourier embedding exists because a scalar time embedding under-resolved `t → 1`, and a ~0.01 rad endpoint jitter is enough to miss the target.
- `initial_cfm.py`: conditions on the 3-D goal; `obstacle_dim` reserves an environment-conditioning slot (0 by default, so the deployed model is goal-only).
- `policy.py`: `load_policy` (loads an `InitialCFM` checkpoint with its architecture metadata).

### `scripts/`

- `solve.py`: `solve_global_cfm` (one action, no history) and the shared `plans`/`feasible` helpers. `trajectory_planner.py`: the selector — replays feasible candidates in its own `RopeEnv` and ranks by `J = L_target + L_spd + L_lim + L_curv` (weights in `train.yaml:initial_cfm.planning`; zeroing the three auxiliary weights restores pure distance ranking). `L_target` = closest approach / threshold plus an optional direction term; `L_spd` = squared RMS tip acceleration; `L_lim` = squared ramps on joint position and joint velocity margins; `L_curv` = squared mean rope curvature in the most bent 10% of frames.
- `train_common.py` / `train_initial.py`: CFM training.
- `evaluate.py`: SR@1 over `A`, `tip_2g`, `length_090`.
- `benchmark_sim.py`, `audit_data.py`, `demo.py`, `check_overfit.py`.

### `datasets/`

`collect_rollouts` → `build_workspace` → `build_initial_dataset` (writes `swings.h5`) → `build_dense_labels`. `build_workspace.RolloutIndex` and `region_mask` are the shared spatial-split primitives.

`build_initial_dataset` mines labels with a TRACE-style warm-start CEM: warm-start candidates are seeded from `RolloutIndex.neighbors` and scored themselves, the objective adds smoothness and clearance penalties to `d_min`, and only labels with `d_min <= label_margin` (15 mm, far tighter than the 5 cm hit threshold) survive — with a hit-threshold fallback so no goal is left unsupervised. Every candidate passes `trace_quality.quality` (collision at every physics substep, joint margin >= 2.5 %, curvature <= 16 m^-1); rejected swings are still archived with their metrics for the selector. Config lives under `train.yaml:label_mining`.

`build_dense_labels` defaults to the TRACE path (`build_trace_dense`): dedupe every action in the source, screen spline margin, replay with substep collision checking, then keep `per_voxel` (default 2) distinct trajectories per 2.5 cm voxel, balanced by how many voxels each trajectory already owns. This is why it emits ~139k labels from ~12k clean swings instead of the legacy 167k from 76k unverified actions. `--legacy` reproduces the zero-simulation version.

## Invariants that bite

- **Units are SI**: m, s, rad, kg. Physics `dt=0.002`, control `0.01` (must divide evenly; enforced). Threshold is `dataset.threshold = 0.05`; the spatial-split boundary margin is the separate `dataset.split_margin = 0.015`.
- **`active_joints` is 3 or 5 only.** All six joints exist in `joint_trajectory`; inactive ones are locked at `home`. Raw rollouts are 12-D, so the default is 3 joints.
- Physics tuples `(mass, bend, twist, damping)` scale the rope mass, Young's modulus, shear modulus and elastic damping. Train: A, T1–T8. Test: A–E. The `tip_mass` and `length` settings define loaded and shortened conditions.
- **Spatial splits are hash-based** (`region_mask`: region hash % 100 → train < 65, val 65–79, test ≥ 80). Don't change splitting without re-running `scripts.audit_data`.
- **Raw rollouts are variable length**: NaN-padded, with `frames` (int16) marking the valid prefix. Read a 1-D h5py dataset into a NumPy array before adding an axis — h5py rejects new axes in slices.
- **Atomic writes**: writers stage to `*.partial.h5` / `*.tmp` then `Path.replace`. Treat anything matching `*.partial.*` as scratch.
- **Checkpoints carry architecture metadata** (`kind, width, action_dim, obstacle_dim, normalizer, flow` = blocks/goal_bands/solver/time_logit_mean/condition_dropout/guidance/temperature). Loading validates these. A checkpoint without `flow` is a legacy Euler/no-Fourier model and `load_policy` falls back to those defaults, so old files still sample exactly as they did.
- **TRACE labels must stay replay-verified.** `dense_trace.h5` labels come from swings re-executed with substep collision checking; a `tip64` row alone is not evidence the rope missed the arm (measured: 45% of candidates collide on replay). Do not regenerate these labels from stored trajectories without replaying.
- **Voxel assignment is balanced, not best-of.** `build_trace_dense.write_split` sorts by how many voxels a trajectory already owns before quality, so one low-curvature swing cannot claim every cell it crosses. Removing that term collapses label diversity.
- **Part 1 stays open loop**: `solve_global_cfm` reads only `{"goal"}` and executes exactly one action. Any history field is a contract violation. Planning rollouts run in a *separate* `RopeEnv` and are discarded; only the chosen action touches the execution environment.
- **Part 1 planning must not use the execution env.** `solve_global_cfm` raises if `planner.env is env`. Sharing them would leave the execution env's MuJoCo state at the end of the last candidate swing.
- Evaluation goals in `data/mujoco4/workspace.npz` come from the test rollouts. `library_start` reads only `data/mujoco4/raw/train.h5`.
- **Selection must not consult the execution environment.** `solve_global_cfm` raises if `planner.env is env`; the planner's candidate rollouts are discarded and only the chosen action touches the execution env.
- **The cost's four terms are dimensionless and additive.** `L_target` is in threshold units (÷ 0.05), so changing `dataset.threshold` rescales the whole ranking. `L_spd` is in units of `speed_reference_m_s2`, `L_curv` in units of `curvature_reference_m_inv`. The planner rejects a candidate whose closest approach happens below `min_tip_speed_m_s` before scoring it — a near-stationary "tap" is not a swing.

## Data and artifacts (gitignored)

MuJoCo 4 data and checkpoints live under `data/mujoco4/` and `runs/mujoco4/`. Legacy MuJoCo 3.4 artifacts have the earlier paths directly under `data/` and `runs/`.
