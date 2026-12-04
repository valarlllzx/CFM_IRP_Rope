# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

CFM-IRP: a UR5e executes one continuous swing so a 0.6 m rope's free tip passes through a 3-D goal point. A Conditional Flow Matching policy generates the swing; if it misses, a Refinement CFM regenerates a full action from the last valid attempt's 64-frame tip trajectory and error. Up to 5 attempts per goal; success is min tip–goal distance ≤ 3 cm.

This is a research/experiment codebase, not a library: most of the code under `scripts/*/` is one-off experiment families that consume each other's artifacts under `runs/`. The README is the authoritative record of experiment results; `执行方案.md` and `诊断v*.md` are design and analysis notes (Chinese), not specs.

## Environment

- `.venv` is Python 3.11 and reuses site-packages from `D:/ThrowRope/rope_manip/.venv/Lib/site-packages` via a `.pth` file. Do not recreate it casually — a uv venv from another venv's interpreter does not reproduce this.
- **MuJoCo must stay 3.4.0.** `mujoco.elasticity.cable` (used by `assets/rope.xml`) was removed in 4.x.
- Run everything from the repo root as modules: `.venv/Scripts/python.exe -m <module>`. Never run scripts by path — relative imports (`from envs.config import ...`) and `Path("data/...")` defaults assume the repo root as cwd.

## Commands

```bash
.venv/Scripts/python.exe -m pytest -q                      # full suite: 24 tests, ~30 s
.venv/Scripts/python.exe -m pytest -q tests/test_cfm.py    # one file
.venv/Scripts/python.exe -m pytest -q tests/test_reset.py -k reproduces   # one test
.venv/Scripts/python.exe -m scripts.benchmark_sim --count 100 --all-physics --out runs/benchmark.json
.venv/Scripts/python.exe -m scripts.demo --run runs/seed17 --physics A --goal -0.5 0.3 0.6 --out runs/policy_demo.gif
```

Tests need no dataset artifacts; the pipeline scripts do (see Data below). `MUJOCO_LOG.TXT` in the root is MuJoCo's warning log, gitignored — not a source file.

## Architecture

### `envs/` — simulation

- `rope_env.py`: headless MuJoCo assembly (scene.xml + ur5e.xml + rope.xml merged at runtime), `RopeEnv.execute(action)` runs one swing and returns tip/tcp/joint/rope trajectories. The settled state is snapshotted once in `__init__` as `mjSTATE_INTEGRATION`; `reset(goal)` restores it and writes the goal into `mocap_pos[0]`. Determinism is a tested invariant (`tests/test_reset.py`).
- `trajectory.py`: `ActionSpace` is the action contract. An action is **3 joint-angle waypoints (row-major, `3 × active_joints`) followed by 3 segment durations**, so 12-D for 3 active joints and 18-D for 5. `plan()` builds a clamped cubic spline from `home` and rejects position/velocity/acceleration violations, including at interior extrema — not just at knots. `resample(..., 64)` and `goal_error()` are used everywhere.
- `kinematics.py`: FK and bounded least-squares IK. `robot_controller.py`: `JOINTS` ordering and ctrl writing.
- `config.py`: the single YAML loader (`config("env"|"action"|"dataset"|"train"|"chain")`). No caching or validation; re-read on every call.

### `models/` — policies

- `flow_matching.py`: `ConditionalFlow` base — `loss` is velocity-matching MSE, `sample` is Euler integration from Gaussian noise (`euler_steps=16` by default). Subclasses define `encode()` and `self.field`.
- `initial_cfm.py`: conditions on the 3-D goal only; outputs absolute actions.
- `refinement_cfm.py`: `FEATURES` selects goal / previous / error / full; condition width is the sum of selected dims (full = `action_dim + 70`, i.e. 82 for 3 joints, 88 for 5). Default target is a **delta from the previous action**, not an absolute action.
- `policy.py`: `load_policy()` reconstructs a model from checkpoint metadata and wraps it in `Policy.propose()`, which normalizes inputs, samples, and decodes. `action_representation` is stored in the checkpoint but **not applied by `Policy`** — callers that train on absolute actions (`--absolute-action`, column `next_action`) must handle it.
- `trajectory_encoder.py`: MLP-over-flattened-frames vs. a temporal conv variant. The trajectory is always 64 frames; the encoders hard-code that length.

### `scripts/solve.py` — the shared attempt loop

Used by evaluation, demo, augmentation, and diagnosis. `choose_action` filters proposals through `env.space.plan()` and executes the first valid one. `solve()` switches from `initial` to `refine` only after a valid attempt, feeds the refinement model `{goal, previous action, tip64 trajectory (tcp-relative), error vector}`, and does not update `previous` after invalid executions. Any change here changes every downstream evaluation — `scripts/evaluate.py` hashes this file into its resume signature.

### `datasets/` — offline data pipeline

`collect_rollouts` (parallel, main process is the sole HDF5 writer) → `build_workspace` (spatial splits + goal pools) → `build_initial_dataset` / `build_refine_dataset` → optional `augment_refine_dataset`. `build_workspace.RolloutIndex` and `region_mask` are imported by nearly every experiment family; `_allocate`/`_write` from `collect_rollouts` are reused by the 5-joint collector.

### `scripts/*/` — experiment families (DAG, not a library)

Each family has the same shape (`collect` → `prepare`/`fit` → `evaluate` → `report`) and writes a `REPORT.md` into its `runs/` folder. Upstream/downstream by artifact:

`chain_experiment` (ordinary/far tasks, CMA-ES chains) → `joint_experiment` (3- vs 5-joint) → `joint_refinement` (18-D feedback) → `refine_architecture`; `diagnosis` (v1) → `diagnosis_v2` (critic, candidate banks) → `mixed_refinement` (pooled/expanded banks, success chains, absolute actions) → `underfit_diagnosis` → `diagnosis_v3` (current, candidate-generation audit). Read the family's `REPORT.md` before modifying it; the numbers in it are the accepted baseline.

## Invariants that bite

- **Units are SI**: m, s, rad, kg. Physics `dt=0.002`, control `0.01` (must divide evenly; enforced). Goal is a world-frame point; threshold is `dataset.threshold = 0.03`.
- **`active_joints` is 3 or 5 only.** All six joints exist in `joint_trajectory`; inactive ones are locked at `home` by equality constraints and ctrl. Wrist gains differ from the first three.
- **Physics configurations are 4-tuples `(mass, bend, twist, damping)`** multiplied into the cable plugin — order matters. Train: A, T1–T8. Test: A–E (B/C in-range, D/E out-of-range, never seen in training).
- **Spatial splits are hash-based** (`region_mask`: region hash % 100 → train < 65, val 65–79, test ≥ 80), so goals are disjoint by construction. Don't "improve" splitting without re-running `scripts.audit_data`.
- **Raw rollouts are variable length**: padded with NaN, `frames` (int16) marks the valid prefix. Always read a 1-D h5py dataset into a NumPy array before adding an axis — h5py rejects new axes in slices.
- **Atomic writes are a convention**: writers stage to `*.partial.h5` / `*.partial.gz` / `*.tmp` then `Path.replace`. Treat anything matching `*.partial.*` as scratch.
- **Checkpoints carry architecture metadata** (`kind, width, feedback, action_dim, trajectory_encoder, trajectory_channels, error_dim, action_representation, normalizer`). `train_refine --init-checkpoint` refuses mismatches. Adding a feature dimension means bumping it consistently or old checkpoints break.
- **Seeds**: canonical training/eval seeds 17/31/75; dataset 751; chain 2963; fit RNG `seed+1`, val RNG `seed+2`. `--resume` on `evaluate` checks a sha256 of goals + source + configs + checkpoints, so touching `solve.py`/`envs`/`configs` invalidates cached trials.
- **Workers**: collectors/evaluators are multiprocessing; each worker calls `torch.set_num_threads(1)`. Defaults are 4–8 depending on the script — keep them unless you have a reason; oversubscribing threads is the common way to make these slow.
- `.learnings/ERRORS.md` (gitignored) records project-specific gotchas; check it before debugging MuJoCo/environment issues.

## Data and artifacts (all gitignored)

`data/raw/{train,val,test}.h5` (~640 MB for train), `data/initial/labels.h5`, `data/refinement/{labels,augmented}.h5`, `data/workspace*.npz`; checkpoints at `runs/seed<N>/{initial,mlp,refine,mlp_refine,ablate_*}/checkpoint.pt`; evaluation at `runs/evaluation/{summary.json, seed*_trials.json.gz, REPORT.md}`. Regenerating from scratch is hours of CPU simulation — check what already exists before re-running a collection step, and prefer the family's `--resume` where offered.
