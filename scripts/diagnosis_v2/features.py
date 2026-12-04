"""Use the same measured states for each trajectory and error representation."""

import argparse

import h5py
import numpy as np

from envs.config import config
from scripts.chain_experiment.task import SETTINGS
from scripts.diagnosis_v2.common import FEATURES, OUT


REPRESENTATIONS = ("A_z", "A_delta", "A", "B", "C", "D", "B6")
LENGTH = config("env")["length"]


def transform(start, variant):
    tip, tcp = start["tip64"], start["tcp64"]
    initial = tcp[..., :1, :]
    relative = start["trajectory"]
    if variant in ("A_z", "A_delta"):
        trajectory = relative
    elif variant == "A":
        trajectory = relative / LENGTH
    elif variant in ("B", "B6"):
        trajectory = (tip - initial) / LENGTH
    elif variant == "C":
        trajectory = np.concatenate([relative / LENGTH, (tcp - initial) / LENGTH], axis=-1)
    elif variant == "D":
        trajectory = np.concatenate([(tip - initial) / LENGTH, (tcp - initial) / LENGTH, start["pose64"]], axis=-1)
    else:
        raise ValueError(f"unknown trajectory representation {variant}")
    error = start["error"]
    if variant == "B6":
        thresholds = [SETTINGS["far_horizontal_m"], SETTINGS["far_chord_m"], SETTINGS["far_speed_m_s"]]
        error = np.concatenate([error, np.maximum(thresholds - start["far_metrics"], 0)], axis=-1)
    return {"goal": start["goal"], "previous": start["previous"], "trajectory": trajectory, "error": error}


def state_arrays(group):
    return {key: group[name][:].astype(np.float32) for key, name in
            (("goal", "goal"), ("previous", "previous_action"), ("trajectory", "previous_trajectory"),
             ("error", "previous_error"), ("tip64", "tip64"), ("tcp64", "tcp64"),
             ("pose64", "pose64"), ("far_metrics", "far_metrics"))}


def observation(goal, record, variant):
    state = {"goal": np.asarray(goal), "previous": np.asarray(record["action"]),
             "trajectory": np.asarray(record["trajectory"]), "error": np.asarray(record["error_vector"]),
             **{name: np.asarray(record[name]) for name in ("tip64", "tcp64", "pose64")},
             "far_metrics": np.asarray([record[name] for name in ("horizontal_m", "chord_m", "speed_m_s")])}
    return transform(state, variant)


def datasets(root):
    outputs = root / "phase3/datasets"
    outputs.mkdir(parents=True, exist_ok=True)
    for task in ("ordinary", "far"):
        with h5py.File(root / "phase2" / f"{task}_bank.h5") as bank:
            for variant in REPRESENTATIONS:
                if task == "ordinary" and variant == "B6":
                    continue
                target = outputs / f"{task}_{variant}.h5"
                temporary = target.with_suffix(".partial.h5")
                with h5py.File(temporary, "w") as file:
                    for split, fold in bank.items():
                        mask = fold["candidates/positive"][:]
                        ids = fold["candidates/context_id"][:][mask]
                        states = state_arrays(fold["states"])
                        assert np.array_equal(fold["states/context_id"][:], np.arange(len(states["goal"])))
                        view = transform(states, variant)
                        group = file.create_group(f"{split}/positives")
                        for key in FEATURES:
                            group.create_dataset(key, data=view[key][ids].astype(np.float32), compression="lzf")
                        group.create_dataset("action", data=fold["candidates/candidate_delta"][:][mask].astype(
                            np.float32), compression="lzf")
                        group.create_dataset("context_id", data=ids)
                temporary.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT, type=type(OUT))
    args = parser.parse_args()
    datasets(args.out)
    print("Phase 3 feature variants prepared.", flush=True)


if __name__ == "__main__":
    main()
