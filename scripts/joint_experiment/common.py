from pathlib import Path


OUT = Path("runs/joint_experiment")
SEEDS = (17, 31, 75)
COUNTS = {"train": 500, "val": 125, "test": 800}
TASKS = ("ordinary", "far")
PHYSICS = {"A": {}, "tip_2g": {"tip_mass": 0.002, "settle_limit": 8}}
EVALUATIONS = {"ordinary": tuple(PHYSICS), "far": tuple(PHYSICS), "far_shared": ("A",)}
CORE_FIELDS = ("action", "frames", "tip_trajectory", "tcp_trajectory")


def source_for(split):
    if split == "test":
        return Path("runs/chain_experiment/far_test_raw.h5")
    return Path("data/raw") / f"{split}.h5"


def five_file(out, split):
    return out / f"raw5_{split}.h5"


def reference_group(source, collected):
    ids = collected["source_id"][:]
    return {field: source[field][ids] for field in CORE_FIELDS}
