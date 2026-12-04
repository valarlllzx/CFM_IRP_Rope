"""Audit physical failure states visited by the policy across attempts."""

from collections import Counter

import h5py
import numpy as np

from scripts.diagnosis_v3.common import MIXED, OUT, read, write


def main():
    folder = OUT / "phase3"
    policy = read(folder / "policy_rollouts.json.gz")
    visited = read(folder / "visited_contexts.json.gz")
    stepwise = {}
    for step in range(1, 6):
        observed = [trial for row in policy for trial in row["trials"]
                    if trial["step"] == step and trial["valid"] and not trial["success"]]
        previous = [r["gain_from_preceding_m"] for r in observed if r["gain_from_preceding_m"] is not None]
        stepwise[str(step)] = {"misses": len(observed), "median_cost_m": float(np.median([r["cost"] for r in observed])),
                               "worsened": sum(x < 0 for x in previous), "with_predecessor": len(previous)}
    complete = [r["trials"] for r in policy if len(r["trials"]) == 5
                and all(trial["valid"] and not trial["success"] for trial in r["trials"])]
    cost = np.array([[trial["cost"] for trial in row] for row in complete])
    with h5py.File(MIXED / "expanded_bank.h5") as bank:
        earlier = bank["train/states/previous_cost"][:]
    after = [r["previous"]["cost"] for r in visited]
    summary = {"by_step": stepwise, "complete_miss_paths": len(complete),
               "complete_miss_mean_cost_m": cost.mean(axis=0).tolist(),
               "complete_miss_final_worse_than_start": int(np.sum(cost[:, -1] > cost[:, 0])),
               "expanded_failure_cost_quantiles_m": np.quantile(earlier, [.1, .5, .9]).tolist(),
               "visited_failure_cost_quantiles_m": np.quantile(after, [.1, .5, .9]).tolist(),
               "visited_source_counts": Counter(row["source"] for row in visited)}
    write(folder / "state_shift.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
