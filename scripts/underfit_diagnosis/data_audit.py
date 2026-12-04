"""Audit distribution, imbalance and the physical accuracy of stored labels."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import environment, read, write
from scripts.diagnosis_v2.features import state_arrays, transform
from scripts.diagnosis_v2.critic import load
from scripts.underfit_diagnosis.common import OUT, SOURCE, SPLITS


def replay(job):
    split, physics, goal, action, expected_cost, expected_hit = job
    row = episode(environment(physics), goal, action, "ordinary")
    return split, (row["valid"] and row["success"] == expected_hit and
                   abs(row["cost"] - expected_cost) < 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rng = np.random.default_rng(1593)
    summary, jobs = {}, []
    stored = read(SOURCE / "expanded/selection.json")["selected"]["17"]["critic"]
    _, norm = load(stored)
    with h5py.File(SOURCE / "expanded_bank.h5") as file:
        tree = cKDTree(file["train/states/goal"][:])
        for split in SPLITS:
            states, candidates = file[split]["states"], file[split]["candidates"]
            valid, success, positive = (candidates[key][:] for key in ("valid", "success", "positive"))
            context_ids = candidates["context_id"][:]
            costs, actions = (candidates[key][:] for key in ("candidate_cost", "candidate_action"))
            gains = candidates["improvement"][:]
            pools = states["source_pool"][:]
            np.testing.assert_array_equal(success[valid], costs[valid] <= 0.03)
            np.testing.assert_allclose(gains[valid], states["previous_cost"][:][context_ids[valid]] - costs[valid],
                                       atol=1e-10)
            assert valid[positive].all() and (success | (gains >= .001 - 1e-10))[positive].all()
            summaries = {
                "contexts": len(states["context_id"]), "distinct_goals": len(np.unique(states["goal"][:], axis=0)),
                "valid_candidates": int(valid.sum()), "hits": int((success & valid).sum()),
                "positive_labels": int(positive.sum()), "positive_hits": int((positive & success).sum()),
                "source_pools": Counter(s.decode() for s in pools),
                "hit_contexts": len(np.unique(context_ids[valid & success])),
                "source_stats": {},
                "goal_nearest_train_m_p50_p90": np.quantile(tree.query(states["goal"][:])[0], [.5, .9]).tolist(),
                "previous_cost_m_p50_p90": np.quantile(states["previous_cost"][:], [.5, .9]).tolist(),
            }
            for pool in np.unique(pools):
                in_pool = pools[context_ids] == pool
                summaries["source_stats"][pool.decode()] = {
                    "valid": int((in_pool & valid).sum()),
                    "hits": int((in_pool & valid & success).sum()),
                    "hit_contexts": len(np.unique(context_ids[in_pool & valid & success])),
                }
            normalized = {}
            for key, raw in transform(state_arrays(states), "A").items():
                mean, std = [v.numpy() for v in norm.stats[key]]
                z = abs((raw - mean) / std)
                normalized[key] = {"scale_min": float(std.min()), "scale_max": float(std.max()),
                                   "p99_abs": float(np.quantile(z, .99)), "max_abs": float(z.max()),
                                   "over_6_fraction": float(np.mean(z > 6))}
            summaries["normalized"] = normalized
            for flag in (False, True):
                indices = rng.choice(np.flatnonzero(valid & (success == flag)), 32, replace=False)
                for i in indices:
                    cid = context_ids[i]
                    jobs.append((split, states["physics_id"][cid].decode(), states["goal"][cid], actions[i],
                                 float(costs[i]), bool(flag)))
            summary[split] = summaries
        assert not set(file["train/states/episode_id"][:]) & set(file["val/states/episode_id"][:])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        counter = {split: Counter() for split in SPLITS}
        for split, passed in pool.map(replay, jobs, chunksize=3):
            counter[split].update(total=1, exact=int(passed))
    for split in SPLITS:
        summary[split]["replay"] = dict(counter[split])
    write(args.out / "data_audit.json", summary)
    print("Phase 4: labels, split separation and calibrated feature scales audited.", flush=True)


if __name__ == "__main__":
    main()
