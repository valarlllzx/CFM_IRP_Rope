# Repository Guidelines

## Project structure

This project simulates a UR5e swinging a rope through a 3-D target, reproducing the task, robot and rope setup of *Point It, Strike It*. One solver uses conditional flow matching (CFM) to generate a single swing from the goal alone; every feasible candidate is then replayed in a separate MuJoCo planning environment, ranked by a four-term cost (target, smoothness, joint limits, rope curvature), and exactly one action is executed (SR@1).

Model definitions live in `models/`, the solver entry point in `scripts/solve.py`, and data collection and labeling code in `datasets/`. Edit YAML defaults in `configs/`. Generated datasets belong in `data/` and checkpoints, metrics, and demos in `runs/`. Both directories are gitignored.

## Local development

Run modules from the repository root so relative data and asset paths resolve. On Windows, prefer Git Bash. Activate the project-local environment with `source .venv-mj4/Scripts/activate`. Install dependencies with `python -m pip install -r requirements.txt`. MuJoCo is pinned to 4.0.0 for the 1-D elastic flex rope. Experiment defaults use `data/mujoco4/` and `runs/mujoco4/`.

- `python -m scripts.benchmark_sim --count 10` times ten simulated swings.
- `python -m scripts.train_initial --seed 17` trains the CFM from dense labels.
- `python -m scripts.evaluate --goals 100` evaluates SR@1 on held-out goals. Check the reported methods because evaluation skips a missing checkpoint.

## Coding conventions

Use four-space indentation, `snake_case` for modules and functions, and `CapWords` for classes such as `RopeEnv`. Express simulation quantities in SI units. Reuse distance and trajectory helpers from `envs/trajectory.py` so training and evaluation agree on the success threshold (`dataset.threshold`).

## Testing

Run `python -m pytest -q` for the full suite or `python -m pytest -q tests/test_rollout.py` for rollout and solver integration. Name files `tests/test_<module>.py` and functions `test_<behavior>`. Use fixed seeds for sampled actions. When changing evaluation, preserve the training-only lookup in `library_start` to keep test trajectories out of the baseline selection.

## Commits and pull requests

Follow the short, imperative subjects in Git history, such as `fix: isolate test physics`. Existing prefixes include `fix:`, `refactor:`, and `chore:`. In a pull request, identify the affected module and list the checks run. For performance claims, include the seed, physics setting, goal count, and SR@1.
