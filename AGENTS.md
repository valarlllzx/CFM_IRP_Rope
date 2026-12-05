# Repository Guidelines

## Project structure

This project simulates a UR5e swinging a rope through a 3-D target. Both solvers use the MuJoCo environment in `envs/` and the robot meshes and scene XML in `assets/`. Part 1 uses conditional flow matching (CFM) to select one swing from the goal alone. Part 2 uses iterative residual policy (IRP) with learned 3-D dynamics to refine a swing over up to five trials.

Model definitions live in `models/`, solver entry points in `scripts/solve.py`, and data collection and labeling code in `datasets/`. Edit YAML defaults in `configs/`. Generated datasets belong in `data/` and checkpoints, metrics, and demos in `runs/`. Both directories are gitignored.

## Local development

Run modules from the repository root so relative data and asset paths resolve. On Windows, prefer Git Bash. Activate the existing Python 3.11 environment with `source .venv/Scripts/activate`. For a fresh environment, install dependencies with `python -m pip install -r requirements.txt`. Keep MuJoCo pinned to 3.4.0 for the rope cable plugin.

- `python -m scripts.benchmark_sim --count 10` times ten simulated swings.
- `python -m scripts.train_irp --seed 17 --out runs/irp_3d` trains the dynamics model from prepared IRP transitions.
- `python -m scripts.evaluate --parts 2 --goals 100` evaluates the Part 2 checkpoint on 100 goals. Check the reported methods because evaluation skips missing checkpoints.

## Coding conventions

Use four-space indentation, `snake_case` for modules and functions, and `CapWords` for classes such as `RopeEnv`. Express simulation quantities in SI units. Reuse distance and trajectory helpers from `envs/trajectory.py` so training and evaluation agree on the 3 cm success threshold.

## Testing

Run `python -m pytest -q` for the full suite or `python -m pytest -q tests/test_rollout.py` for rollout and solver integration. Name files `tests/test_<module>.py` and functions `test_<behavior>`. Use fixed seeds for sampled actions. When changing evaluation, preserve the training-only lookup in `library_start` to keep test trajectories out of the initial action selection.

## Commits and pull requests

Follow the short, imperative subjects in Git history, such as `fix: isolate test physics`. Existing prefixes include `fix:`, `refactor:`, and `chore:`. In a pull request, identify the affected solver or shared module and list the checks run. For performance claims, include the seed, physics setting, goal count, and SR@1 or SR@5 as appropriate.
