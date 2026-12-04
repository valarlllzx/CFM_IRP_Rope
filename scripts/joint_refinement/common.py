from pathlib import Path

import numpy as np

from scripts.chain_experiment.task import SETTINGS
from scripts.joint_experiment.common import OUT as INITIAL_OUT


OUT = Path("runs/joint_refinement18")
ACTIVE_JOINTS = 5
ACTION_DIM = 3 * (ACTIVE_JOINTS + 1)
LIMITS = np.array([SETTINGS["local_angle_limit_rad"]] * (ACTION_DIM - 3)
                  + [SETTINGS["local_duration_limit_s"]] * 3)
SEARCH = SETTINGS | {"population": 12, "offline_max_executions": 108}
COUNTS = {"train": 20, "val": 6}
SEED = 33117
