from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("data/mujoco4")
RUNS_DIR = Path("runs/mujoco4")


def config(name):
    with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)
