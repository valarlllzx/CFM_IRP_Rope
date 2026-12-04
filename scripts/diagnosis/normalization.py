"""Trace and intervene on low-variance trajectory normalization in short-rope replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from envs.rope_env import RopeEnv
from scripts.diagnosis.common import THRESHOLD, paired_ci, quantiles, stats, write


_CONTEXT = {}
LIMIT = 6


class ClippedFeedback:
    kind = "refine"

    def __init__(self, policy):
        self.policy = policy

    def propose(self, observation, generator, steps, count):
        import torch

        batch = {key: torch.as_tensor(np.asarray(observation[key]), dtype=torch.float32)
                 .unsqueeze(0).expand(count, *np.shape(observation[key])) for key in self.policy.features}
        normalized = self.policy.normalizer.encode(batch)
        normalized["trajectory"] = normalized["trajectory"].clamp(-LIMIT, LIMIT)
        sample = self.policy.model.sample(normalized, generator, steps)
        return self.policy.normalizer.decode_action(sample).numpy()


def replay(job):
    import torch

    from models.policy import load_policy
    from scripts.solve import solve

    ids, goals = job
    if not _CONTEXT:
        torch.set_num_threads(1)
        for method in ("initial", "refine"):
            _CONTEXT[method] = load_policy(Path(f"runs/seed17/{method}/checkpoint.pt"))
        _CONTEXT["A"] = RopeEnv()
        _CONTEXT["short"] = RopeEnv(settings_overrides={"length": 0.54, "settle_limit": 8})
    nominal, short = _CONTEXT["A"], _CONTEXT["short"]
    mean, scale = [tensor.numpy() for tensor in _CONTEXT["refine"].normalizer.stats["trajectory"]]
    rows = []
    for i, goal in zip(ids, goals):
        seed = int(np.random.SeedSequence([17, int(i), 128]).generate_state(1)[0])
        histories = {}
        cache = {}
        for label, env, policy in (("nominal", nominal, _CONTEXT["refine"]),
                                    ("short", short, _CONTEXT["refine"]),
                                    ("clipped", short, ClippedFeedback(_CONTEXT["refine"]))):
            trials = 1 if label == "nominal" else 5
            result = solve(env, goal, _CONTEXT["initial"], policy, trials=trials, seed=seed,
                           steps=16, proposals=16, threshold=THRESHOLD, cache=None if label == "nominal" else cache)
            samples = []
            for trial in result:
                snapshot = {key: trial[key] for key in ("valid_proposals", "proposals", "executed", "error")}
                if "trajectory" in trial:
                    z = (trial["trajectory"] - mean) / scale
                    snapshot.update(max_z_frame0=float(np.max(np.abs(z[0]))), max_z=float(np.max(np.abs(z))),
                                    fraction_over_6=float(np.mean(np.abs(z) > LIMIT)),
                                    initial_tip=trial["trajectory"][0].tolist())
                samples.append(snapshot)
            histories[label] = samples
        rows.append({"goal_id": int(i), "history": histories})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with np.load("data/workspace.npz") as file:
        goals = file["goals"]
    ids = np.arange(len(goals))
    jobs = [(ids[i:i+5], goals[i:i+5]) for i in range(0, len(goals), 5)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = sum(pool.map(replay, jobs), [])
    from models.policy import load_policy

    policy = load_policy(Path("runs/seed17/refine/checkpoint.pt"))
    mean, scale = [tensor.numpy() for tensor in policy.normalizer.stats["trajectory"]]
    result = {"clip": LIMIT, "frame0_mean_m": mean[0].tolist(), "frame0_std_m": scale[0].tolist(),
              "conditions": {}, "goals": rows}
    failed = [row for row in rows if row["history"]["short"][0]["error"] is not None
              and row["history"]["short"][0]["error"] > THRESHOLD]
    for label in ("nominal", "short", "clipped"):
        histories = [row["history"][label] for row in rows]
        best = np.array([min((part["error"] for part in h if part["error"] is not None), default=np.inf)
                         for h in histories])
        statistics = {**stats(best), "first_max_z_frame0": quantiles([h[0]["max_z_frame0"] for h in histories]),
                      "first_fraction_over_6": quantiles([h[0]["fraction_over_6"] for h in histories])}
        if label != "nominal":
            second = [row["history"][label][1] for row in failed]
            moved = [item for history in histories for item in history[1:]]
            statistics.update(second_attempts=len(second), second_executions=sum(r["executed"] for r in second),
                              second_valid_proposals=sum(r["valid_proposals"] for r in second),
                              second_proposals=sum(r["proposals"] for r in second),
                              after_first_executions=sum(r["executed"] for r in moved),
                              after_first_attempts=len(moved), after_first_proposals=sum(r["proposals"] for r in moved),
                              after_first_valid_proposals=sum(r["valid_proposals"] for r in moved))
        result["conditions"][label] = statistics
        if label == "short":
            short = best
        elif label == "clipped":
            result["clip_gain"] = paired_ci(best <= THRESHOLD, short <= THRESHOLD)
    write("normalization", result)
    print("Trajectory normalization intervention completed.", flush=True)


if __name__ == "__main__":
    main()
