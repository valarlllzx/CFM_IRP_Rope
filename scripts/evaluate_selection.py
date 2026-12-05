"""Part 1 selection quality at candidate granularity, without any simulation.

``scripts.evaluate`` executes one action per goal and reports SR@1, which costs
a rollout per goal per method. Before paying that, this script answers the
question the selector actually faces: *of the K candidates the CFM proposes for
a goal, does the selector pick one that hits?*

It samples K candidates per held-out goal from the real CFM checkpoint, scores
them with one or more selectors, and reports:

* Oracle@K: best true distance among the K candidates;
* first-valid: the current deployed baseline (candidate 0);
* each selector's pick, as true distance and hit rate;
* within-band rank correlation, restricted to candidates <= 8 cm, because that
  is the only band where the choice matters.

Ground truth comes from stored trajectories: every evaluation goal in
``selector_rows_large.h5``'s val split has ~227 actions with a measured tip64.
Candidates that coincide with a stored action reuse its trajectory; the rest
are simulated (cheap: one swing is ~30 ms).
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import spearmanr

from envs.rope_env import RopeEnv
from models.policy import load_policy
from scripts.evaluate import Proxy
from scripts.train_proxy import within_band_spearman


def propose(policy, goal, seed, steps, count):
    return policy.propose({"goal": goal}, torch.Generator().manual_seed(seed), steps, count)


def true_tips(env, actions, goals, stored_actions, stored_tips, stored_goals):
    """Measured tip64 for each (action, goal), reusing stored rows when exact."""
    known = {row.tobytes(): i for i, row in enumerate(stored_actions)}
    tips = np.empty((len(actions), 64, 3), dtype=np.float32)
    for i, (action, goal) in enumerate(zip(actions, goals)):
        index = known.get(action.astype(np.float32).tobytes())
        if index is not None and np.allclose(stored_goals[index], goal, atol=1e-6):
            tips[i] = stored_tips[index]
            continue
        env.reset(goal)
        result = env.execute(action, record_full=False)
        if not result["valid"]:
            tips[i] = np.nan
            continue
        tips[i] = result["tip64"]
    return tips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("runs/global_cfm_dense/checkpoint.pt"))
    parser.add_argument("--proxies", type=Path, nargs="+",
                        default=[Path("runs/global_cfm_dense/proxy_traj_wide/checkpoint.pt")])
    parser.add_argument("--rows", type=Path, default=Path("data/initial/selector_rows_large.h5"))
    parser.add_argument("--goals", type=int, default=50)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/selection_candidates.json"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with h5py.File(args.rows) as file:
        group = file["val"]["A"]
        stored_actions = group["action"][:]
        stored_tips = group["tip64"][:]
        stored_goals = group["goal"][:]
    unique_goals = np.unique(stored_goals, axis=0)[:args.goals]
    policy = load_policy(args.model)
    # The CFM action width fixes the joint count; an env built with the default
    # 3 joints rejects every 18-D candidate as out of range.
    action_dim = len(policy.normalizer.stats["action"][0])
    env = RopeEnv(active_joints=action_dim // 3 - 1)
    selectors = {}
    for path in args.proxies:
        selectors[path.parent.name] = Proxy(path, action_dim, length=env.settings["length"])

    report = {"candidates": args.candidates, "goals": []}
    for index, goal in enumerate(unique_goals):
        actions = propose(policy, goal, args.seed + index, args.steps, args.candidates)
        tips = true_tips(env, actions, np.repeat(goal[None], len(actions), axis=0),
                         stored_actions, stored_tips, stored_goals)
        keep = np.isfinite(tips).all(axis=(1, 2))
        actions, tips = actions[keep], tips[keep]
        distance = np.linalg.norm(tips - goal[None, None], axis=-1).min(axis=1)
        row = {"goal": goal.tolist(), "distance": distance.tolist(),
               "oracle": float(distance.min()), "first_valid": float(distance[0]),
               "selectors": {}}
        for name, selector in selectors.items():
            predicted = selector.cost(actions, goal)
            pick = int(np.argmin(predicted))
            row["selectors"][name] = {"pick_distance": float(distance[pick]),
                                      "predicted": predicted.tolist(),
                                      "band_rho": within_band_spearman(
                                          torch.from_numpy(predicted), torch.from_numpy(distance),
                                          torch.zeros(len(distance), dtype=torch.long))}
        report["goals"].append(row)
        print(f"goal {index + 1}/{len(unique_goals)}: oracle {100*distance.min():.1f} cm, "
              f"first {100*distance[0]:.1f} cm, " + ", ".join(
                  f"{name} {100*value['pick_distance']:.1f} cm (rho {value['band_rho']:+.2f})"
                  for name, value in row["selectors"].items()), flush=True)

    def summarize(values):
        values = np.asarray(values, dtype=float)
        return {"hit_rate": float(np.mean(values <= 0.03)),
                "median_cm": float(100 * np.median(values)), "values": values.tolist()}

    report["summary"] = {
        "oracle": summarize([row["oracle"] for row in report["goals"]]),
        "first_valid": summarize([row["first_valid"] for row in report["goals"]]),
        **{name: summarize([row["selectors"][name]["pick_distance"] for row in report["goals"]])
           for name in selectors},
    }
    for name in selectors:
        rhos = [row["selectors"][name]["band_rho"] for row in report["goals"]]
        report["summary"][name]["band_rho_median"] = float(np.nanmedian(rhos))
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({key: {k: v for k, v in value.items() if k != "values"}
                      for key, value in report["summary"].items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()
