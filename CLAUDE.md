# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A UR5e swings a 0.6 m rope once so the free tip passes through a 3-D goal point; success is min tip–goal distance ≤ 3 cm. The repository is split into a **shared simulation core** and **two fully decoupled method lines**:

- **Part 1 — single-shot global CFM** (`models/initial_cfm.py`): goal-only conditional flow matching over the whole swing. No iteration, no history. At inference it draws K candidates and exactly one action is executed (SR@1). Two selectors exist: the default replays every feasible candidate in a **separate** MuJoCo planning environment (`scripts/trajectory_planner.py`), while `--proxy` restores the learned history-free forward proxy for comparison.
- **Part 2 — 3-D IRP** (`models/delta_dynamics.py`): no CFM and no scalar critic. A world-frame delta-dynamics model predicts `T_{t+1} − T_t` for candidate action deltas; candidates are ranked by predicted tip-to-goal distance, with adaptive multi-scale CEM and a best-so-far anchor over ≤5 physical trials.

The split exists because four diagnostic rounds (v1–v4) measured that Refinement CFM never beat Gaussian resampling, while the forward dynamics model alone moved SR@5 from ~20% to ~67%. Do not reintroduce a refinement CFM or a learned scalar critic; that path was tested and rejected.

## Environment

- `.venv` is Python 3.11 and reuses site-packages from `D:/ThrowRope/rope_manip/.venv/Lib/site-packages` via a `.pth` file. Do not recreate it casually.
- **MuJoCo must stay 3.4.0.** `mujoco.elasticity.cable` (used by `assets/rope.xml`) was removed in 4.x.
- Run everything from the repo root as modules: `.venv/Scripts/python.exe -m <module>`. Relative imports and `Path("data/...")` defaults assume the repo root as cwd.

## Commands

```bash
.venv/Scripts/python.exe -m pytest -q                      # full suite: 18 tests, ~15 s
.venv/Scripts/python.exe -m pytest -q tests/test_cfm.py    # one file
.venv/Scripts/python.exe -m pytest -q tests/test_reset.py -k reproduces

# Part 2 (the stronger line) — data, train, evaluate
.venv/Scripts/python.exe -m datasets.build_irp_dataset --per-physics 1200 --workers 4
.venv/Scripts/python.exe -m scripts.train_irp --seed 17 --out runs/irp_3d
.venv/Scripts/python.exe -m scripts.evaluate --parts 2 --goals 100 --workers 6

# Part 1 — build TRACE labels, train CFM + selector, then evaluate single-shot
.venv/Scripts/python.exe -m datasets.build_dense_labels --workers 8   # -> data/initial/dense_trace.h5
.venv/Scripts/python.exe -m scripts.train_initial --seed 17 --out runs/global_cfm
.venv/Scripts/python.exe -m scripts.train_proxy --model trajectory --width 512 \
    --far-pairs 134429 --out runs/global_cfm/proxy
.venv/Scripts/python.exe -m scripts.evaluate --parts 1 --model-dir runs/global_cfm \
    --proxy runs/global_cfm/proxy/checkpoint.pt

# Selection quality without simulation (Oracle@K, per-selector pick, band rho)
.venv/Scripts/python.exe -m scripts.evaluate_selection --goals 50 --candidates 32

# Part 1 -> Part 2 closed loop: CFM+proxy choose trial 0, delta dynamics repair
.venv/Scripts/python.exe -m scripts.evaluate --parts 1 2 12 --model-dir runs/global_cfm \
    --proxy runs/global_cfm/proxy/checkpoint.pt

# Visual checks
.venv/Scripts/python.exe -m scripts.benchmark_sim --count 100 --all-physics
.venv/Scripts/python.exe -m scripts.demo --part 2 --physics A --goal -0.5 0.3 0.6 --out runs/demo.gif
```

`scripts.evaluate` silently drops a part when its checkpoint is missing, so a fresh clone can still run the other line.

## Architecture

### `envs/` — shared core

- `rope_env.py`: assembles scene.xml + ur5e.xml + rope.xml at runtime. `RopeEnv.execute(action)` runs one swing. The settled state is snapshotted once in `__init__` and restored by `reset(goal)`, which writes the goal into `mocap_pos[0]`; determinism is a tested invariant. `obstacles=((radius, xyz), ...)` injects sphere geoms (Part 1's reserved slot); `execute(..., record_collision=False)` skips contact bookkeeping for training-data collection.
- `trajectory.py`: the action contract. An action is **3 joint-angle waypoints (row-major, `3 × active_joints`) followed by 3 segment durations** — 12-D for 3 active joints, 18-D for 5. `plan()` builds a clamped cubic spline from `home` and rejects position/velocity/acceleration violations, including at interior extrema. Also holds the shared scoring helpers `measure()`, `nearest_frame()`, `goal_error()` and `resample(..., 64)`.
- `kinematics.py` (FK + bounded IK), `robot_controller.py` (`JOINTS` order, ctrl writing), `config.py` (the single YAML loader).

### `models/`

- `flow_matching.py`: `ConditionalFlow` base plus `VelocityField` — Fourier time embedding + AdaLN residual blocks. The Fourier embedding exists because a scalar time embedding under-resolved `t → 1`, and a ~0.01 rad endpoint jitter is enough to miss a 3 cm target.
- `initial_cfm.py`: Part 1. Conditions on the 3-D goal; `obstacle_dim` reserves an environment-conditioning slot (0 by default, so the deployed model is goal-only).
- `delta_dynamics.py`: both forward models. `ForwardProxy` maps a whole swing to its 64-frame world tip trajectory (Part 1 selection); the deployed selector is the trajectory form, not the scalar `DistanceScorer` (measured on real CFM candidates: trajectory 82% top-1 hit vs scalar 6%; scalar within-8 cm band rho +0.13 vs +0.77). `DeltaDynamics` predicts `T_{t+1} − T_t` from `(anchor action, anchor world tip, delta)` (Part 2 scoring). **Normalization is fixed and physical, never fitted per frame** — v3's per-frame z-score blew up to ~4735σ on a short rope and needed a clip patch; `split_trajectory` (shape relative to frame 0, plus anchor position, both over the nominal 0.60 m) removes that failure mode. Do not reintroduce per-frame statistics.
- `trajectory_encoder.py`: 1-D CNN over the 64-frame trajectory (64 → 32 → 16 frames).
- `policy.py`: `load_policy` (Part 1), `DynamicsScorer` (Part 2, holds the action limits needed for normalization).

### `scripts/`

- `solve.py`: the two solvers. `solve_global_cfm` (one action, no history) and `solve_irp_3d` (adaptive radius, CEM, best-so-far anchor). Part 2 takes a plain initial action array, so it never depends on Part 1. `trajectory_planner.py`: the default Part 1 selector — replays feasible candidates in its own `RopeEnv` and ranks by `d/0.03 + speed + joint-margin + curvature` (weights in `train.yaml:initial_cfm.planning`; zeroing the last three restores pure distance ranking).
- `train_common.py` / `train_initial.py`: Part 1 CFM training. `train_proxy.py`: Part 1 selector, `--model distance|trajectory`. `train_irp.py`: Part 2 dynamics. `evaluate_selection.py`: candidate-level selection quality (no simulation) — Oracle@K, first-valid, per-selector pick, within-8 cm rank correlation.
- `evaluate.py`: paired evaluation on shared goals; Part 1 reports SR@1, Part 2 SR@5 over `A`, `tip_2g`, `length_090`.
- `benchmark_sim.py`, `audit_data.py`, `demo.py`, `check_overfit.py`.

### `datasets/`

`collect_rollouts` → `build_workspace` → `build_initial_dataset` / `build_irp_dataset`. `build_workspace.RolloutIndex` and `region_mask` are the shared spatial-split primitives.

`build_initial_dataset` mines Part 1 labels with a TRACE-style warm-start CEM: warm-start candidates are seeded from `RolloutIndex.neighbors` and scored themselves, the objective adds smoothness and clearance penalties to `d_min`, and only labels with `d_min <= label_margin` (15 mm, tighter than the 3 cm hit threshold) survive — with a 3 cm fallback so no goal is left unsupervised. Every candidate now passes `trace_quality.quality` (collision at every physics substep, joint margin >= 2.5 %, curvature <= 16 m^-1); rejected swings are still archived with their metrics for the selector. Config lives under `train.yaml:label_mining`.

`build_dense_labels` defaults to the TRACE path (`build_trace_dense`): dedupe every action in the source, screen spline margin, replay with substep collision checking, then keep `per_voxel` (default 2) distinct trajectories per 2.5 cm voxel, balanced by how many voxels each trajectory already owns. This is why it emits ~139k labels from ~12k clean swings instead of the legacy 167k from 76k unverified actions. `--legacy` reproduces the zero-simulation version.

## Invariants that bite

- **Units are SI**: m, s, rad, kg. Physics `dt=0.002`, control `0.01` (must divide evenly; enforced). Threshold is `dataset.threshold = 0.03`.
- **`active_joints` is 3 or 5 only.** All six joints exist in `joint_trajectory`; inactive ones are locked at `home`. Raw rollouts are 12-D, so Part 1/Part 2 default to 3 joints.
- **Physics configurations are 4-tuples `(mass, bend, twist, damping)`.** Train: A, T1–T8. Test: A–E (D/E out of range). Loaded/short-rope conditions are settings overrides (`tip_mass`, `length`), not new scale tuples.
- **Spatial splits are hash-based** (`region_mask`: region hash % 100 → train < 65, val 65–79, test ≥ 80). Don't change splitting without re-running `scripts.audit_data`.
- **Raw rollouts are variable length**: NaN-padded, with `frames` (int16) marking the valid prefix. Read a 1-D h5py dataset into a NumPy array before adding an axis — h5py rejects new axes in slices.
- **Atomic writes**: writers stage to `*.partial.h5` / `*.tmp` then `Path.replace`. Treat anything matching `*.partial.*` as scratch.
- **Checkpoints carry architecture metadata** (`kind, width, action_dim, obstacle_dim, normalizer`; Part 2 also `length`; Part 1 also `flow` = blocks/goal_bands/solver/time_logit_mean/condition_dropout/guidance/temperature). Loading validates these. A checkpoint without `flow` is a legacy Euler/no-Fourier model and `load_policy` falls back to those defaults, so old files still sample exactly as they did.
- **TRACE labels must stay replay-verified.** `dense_trace.h5` labels come from swings re-executed with substep collision checking; a `tip64` row alone is not evidence the rope missed the arm (measured: 45% of candidates collide on replay). Do not regenerate these labels from stored trajectories without replaying.
- **Voxel assignment is balanced, not best-of.** `build_trace_dense.write_split` sorts by how many voxels a trajectory already owns before quality, so one low-curvature swing cannot claim every cell it crosses. Removing that term collapses label diversity.
- **Part 1 stays open loop**: `solve_global_cfm` reads only `{"goal"}` and executes exactly one action. Any history field is a contract violation. Planning rollouts run in a *separate* `RopeEnv` and are discarded; only the chosen action touches the execution environment.
- **Part 1 planning must not use the execution env.** `solve_global_cfm` raises if `planner.env is env`. Sharing them would leave the execution env's MuJoCo state at the end of the last candidate swing.
- **Part 2 stays CFM-free**: candidates come from Gaussian perturbations of the anchor, ranked by `DeltaDynamics`. Never add a learned scalar critic here.
- **The Part 1 → Part 2 chain goes through `solve_global_cfm(..., execute=False)`.** The CFM and proxy pick trial 0 blind, then `solve_irp_3d` repairs it. `cfm_irp` in `scripts.evaluate --parts 12` is this path; keep it separate from `irp`, whose anchor is a library neighbour.
- **Evaluation leakage is a live hazard.** Eval goals come from `data/workspace.npz`, which is itself extracted from `test.h5` (every goal has a test-library support trajectory within 3 cm). `library_start` therefore reads `data/raw/train.h5` only — never `test.h5`. Training physics for Part 2 exclude `tip_2g` and `length_090`, which are the held-out unknown-dynamics test settings.
- **The selector's val split is not clean by default.** `selector_rows_large.h5` was mined from one rollout pool, so ~13% of val candidates repeat a training action. Ranking metrics on those rows measure lookup, not generalization (a kNN scores within-band rho +0.40 on the full val set and +0.05 without them). `train_proxy.py` reports `top1_hit_rate` / `within_band_spearman` on the de-duplicated subset; use `evaluate_selection.py` for end-to-end numbers on real CFM candidates.
- **Listwise losses must be scaled back.** Dividing logits by `rank_scale` (0.02 m) multiplies the gradient by 50; without re-multiplying the loss by `scale`, the ranking term blows up the head (measured: RMSE 11 → 13 cm, correlation → 0). Groups must be assembled whole — random row batching splits each 227-candidate goal across ~130 batches and makes the loss identically zero.

## Data and artifacts (gitignored)

`data/raw/{train,val,test}.h5`, `data/initial/{labels,dense,dense_trace}.h5`, `data/irp/transitions.h5`; checkpoints at `runs/global_cfm*/` (Part 1 CFM + `proxy*/`) and `runs/irp_3d/` (Part 2). Regenerating from scratch is CPU-hours of simulation — check what exists before re-running a collection step.
