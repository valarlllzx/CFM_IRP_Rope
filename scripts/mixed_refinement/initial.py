"""Train a single five-joint Initial CFM per seed on the pooled success labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from scripts.diagnosis_v2.common import write
from scripts.mixed_refinement.common import JOINT_OUT, OUT, SEEDS


FAR_EXPOSURE = 4


def prepare(path):
    staged = path.with_suffix(".partial.h5")
    summary = {}
    rng = np.random.default_rng(30117)
    with (h5py.File(JOINT_OUT / "ordinary_5_labels.h5") as ordinary,
          h5py.File(JOINT_OUT / "far_5_labels.h5") as far, h5py.File(staged, "w") as target):
        target.attrs.update(active_joints=5, far_training_exposure=FAR_EXPOSURE)
        for split in ("train", "val"):
            group = target.create_group(split)
            counters = dict(ordinary=0, far=0, overlap=0, training_rows=0)
            for physics in sorted(set(ordinary[split]) | set(far[split])):
                packed = []
                for source, file in (("ordinary", ordinary), ("far", far)):
                    if physics in file[split]:
                        data = file[split][physics]
                        # Each record couples an independently executed success with an xyz label.
                        values = np.concatenate([data["goal"][:], data["action"][:]], axis=1)
                        rows = np.unique(values, axis=0)
                    else:
                        rows = np.empty((0, 21), np.float32)
                    packed.append(rows)
                    counters[source] += len(rows)
                combined, mapping = np.unique(np.concatenate(packed), axis=0, return_inverse=True)
                far_ids = np.unique(mapping[len(packed[0]):])
                counters["overlap"] += sum(len(ar) for ar in packed) - len(combined)
                if split == "train" and len(far_ids):
                    combined = np.concatenate([combined, np.tile(combined[far_ids], (FAR_EXPOSURE - 1, 1))])
                combined = rng.permutation(combined)
                row = group.create_group(physics)
                row.create_dataset("goal", data=combined[:, :3], compression="lzf")
                row.create_dataset("action", data=combined[:, 3:], compression="lzf")
                counters["training_rows"] += len(combined)
            summary[split] = counters
    staged.replace(path)
    write(path.parent / "initial_data.json", summary)


def fit(job):
    seed, out = job
    folder = out / "initial" / f"seed{seed}"
    if (folder / "checkpoint.pt").is_file() and (folder / "metrics.json").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.train_initial", "--dataset", str(out / "initial_labels.h5"),
               "--out", str(folder), "--epochs", "55", "--batch-size", "512", "--seed", str(seed),
               "--threads", "1"]
    with (folder / "train.log").open("w", encoding="utf-8") as file:
        subprocess.run(command, check=True, stdout=file, stderr=subprocess.STDOUT)
    print(f"shared Initial CFM seed {seed} trained", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "initial_labels.h5").is_file():
        prepare(args.out / "initial_labels.h5")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fit, [(seed, args.out) for seed in SEEDS]))


if __name__ == "__main__":
    main()
