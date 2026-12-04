from pathlib import Path

from scripts.diagnosis_v2.common import OUT as V2_OUT, SEEDS
from scripts.joint_experiment.common import OUT as JOINT_OUT


OUT = Path("runs/mixed_refinement")
SOURCE_POOLS = ("ordinary", "far")
FRESH_STARTS = {"train": 54, "val": 8}
STAGES = ("pooled", "expanded")
EPOCHS = (24, 48, 72)
