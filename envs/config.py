from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def config(name):
    with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)
