"""Measure improvements present in archived chains that never hit."""

from collections import Counter

import numpy as np

from scripts.chain_experiment.task import THRESHOLD
from scripts.diagnosis_v2.common import TASKS, V1
from scripts.diagnosis_v3.common import OUT, read, write


def summarize():
    counts = Counter()
    changes = {False: [], True: []}
    for source in TASKS:
        for row in read(V1 / f"{source}_episodes.json.gz"):
            if row["split"] != "train" or row["start"] != "miss":
                continue
            costs = np.array([r["geometric_error_m"] for r in row["chain"]])
            if costs[0] <= THRESHOLD:
                continue
            indices = np.flatnonzero(costs <= THRESHOLD)
            success = bool(len(indices))
            selected = costs[:indices[0] + 1] if success else costs
            differences = selected[:-1] - selected[1:]
            good = differences >= .001
            key = "success" if success else "failure"
            counts[f"{key}_chains"] += 1
            counts[f"{key}_chains_with_improvement"] += int(np.any(good))
            counts[f"{key}_steps"] += len(differences)
            counts[f"{key}_improving_steps"] += int(good.sum())
            changes[success].extend(differences[good].tolist())
    result = dict(counts)
    for success, values in changes.items():
        key = "success" if success else "failure"
        result[f"{key}_median_improvement_m"] = float(np.median(values))
    write(OUT / "phase1/archived_chains.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    summarize()
