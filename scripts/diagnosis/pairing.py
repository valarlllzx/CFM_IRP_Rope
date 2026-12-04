"""Audit label reuse and the checkpoint's response to fixed-noise feedback changes."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from itertools import combinations
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import binomtest
import torch

from models.policy import load_policy
from scripts.diagnosis.common import SEEDS, THRESHOLD, paired_ci, quantiles, write


def groups(goals, pairs):
    output = defaultdict(lambda: defaultdict(set))
    for goal, (source, target) in zip(goals, pairs):
        output[goal.tobytes()][int(source)].add(int(target))
    return output


def audit_labels():
    report = {}
    rng = np.random.default_rng(628)
    with ExitStack() as files:
        raw = files.enter_context(h5py.File("data/raw/train.h5"))
        refined = files.enter_context(h5py.File("data/refinement/labels.h5"))
        initial = files.enter_context(h5py.File("data/initial/labels.h5"))
        for name, group in refined["train"].items():
            actions = raw[name]["action"][:]
            scale = np.maximum(actions.std(axis=0), 1e-4)
            pairs = group["pair_id"][:]
            goals = group["goal"][:]
            matched = groups(goals, pairs)
            successful = defaultdict(set)
            start = initial["train"][name]
            for goal, target in zip(start["goal"][:], start["rollout_id"][:]):
                successful[goal.tobytes()].add(int(target))
            action_overlap = []
            all_same = cross_direction = cross_direction_same = shared = full_same = comparisons = 0
            deviations, shuffled_deviations, jaccard, common_label_cover = [], [], [], []
            effective_counts = []
            for goal, previous in matched.items():
                target_sets = list(previous.values())
                if len(target_sets) < 2:
                    continue
                pool = set.union(*target_sets)
                if goal in successful:
                    action_overlap.append(len(pool & successful[goal]) / len(pool | successful[goal]))
                all_same += len({frozenset(targets) for targets in target_sets}) == 1
                occurrences = Counter(target for group in target_sets for target in group)
                common_label_cover.append(max(occurrences.values()) / len(target_sets))
                effective_counts.append(len(pool))
                sources = np.array(list(previous))
                shuffled = rng.permutation(sources)
                for source, alternate in zip(sources, shuffled):
                    targets = sorted(previous[source])
                    deviations.extend(np.linalg.norm((actions[targets] - actions[source]) / scale, axis=1))
                    shuffled_deviations.extend(np.linalg.norm((actions[targets] - actions[alternate]) / scale, axis=1))
                for (source, a), (alternate, b) in combinations(previous.items(), 2):
                    comparisons += 1
                    shared += bool(a & b)
                    full_same += a == b
                    jaccard.append(len(a & b) / len(a | b))
                    if np.sign(actions[source, 3]) != np.sign(actions[alternate, 3]):
                        cross_direction += 1
                        cross_direction_same += a == b
            errors = np.linalg.norm(group["error"][:], axis=1)
            tip = raw[name]["tip_trajectory"][:]
            dst = []
            for sl in np.array_split(np.arange(len(goals)), 20):
                residual = tip[pairs[sl, 1]] - goals[sl, None]
                dst.extend(np.sqrt(np.nanmin(np.sum(residual * residual, axis=2), axis=1)))
            report[name] = {
                "label_rows": len(pairs), "goal_groups": len(matched), "compared_pairs": comparisons,
                "multiple_previous_goals": len(effective_counts), "all_same_goals": all_same,
                "shared_pairs": shared, "identical_pairs": full_same, "jaccard": quantiles(jaccard),
                "cross_direction_pairs": cross_direction, "cross_direction_identical": cross_direction_same,
                "most_common_label_fraction": quantiles(common_label_cover),
                "unique_labels_per_goal": quantiles(effective_counts),
                "common_initial_goals": len(action_overlap), "initial_label_jaccard": quantiles(action_overlap),
                "previous_label_distance": quantiles(deviations),
                "within_goal_shuffled_distance": quantiles(shuffled_deviations),
                "failure_error_m": quantiles(errors), "label_error_m": quantiles(dst),
                "label_success_count": int(np.sum(np.asarray(dst) <= THRESHOLD)),
                "failure_with_distinct_targets": len(np.unique(pairs[:, 0])),
            }
    return report


def records(seed, physics):
    path = Path("runs/evaluation") / f"seed{seed}_{physics}_trials.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def method_history(rows, method):
    return [row["methods"][method] for row in rows]


def hits(history):
    return any(t["error"] is not None and t["error"] <= THRESHOLD for t in history)


def compare(rows, a, b):
    h1 = np.array([hits(trials) for trials in method_history(rows, a)])
    h2 = np.array([hits(trials) for trials in method_history(rows, b)])
    win, loss = int((h1 & ~h2).sum()), int((~h1 & h2).sum())
    return dict(paired_ci(h1, h2), a_hits=int(h1.sum()), b_hits=int(h2.sum()), win=win, loss=loss,
                mcnemar_p=float(binomtest(win, win + loss).pvalue) if win + loss else 1.0)


def hazards(histories):
    output = []
    for i in range(5):
        candidates = [h[i] for h in histories if len(h) > i]
        output.append({"tasks": len(candidates), "executed": sum(t["executed"] for t in candidates),
                       "hits": sum(t["error"] is not None and t["error"] <= THRESHOLD for t in candidates),
                       "error_m": quantiles([t["error"] for t in candidates if t["error"] is not None])})
    return output


def sensitivity(rows, policy, seed):
    fields = {"all_feedback": [], "trajectory_only": [], "goal_only": [], "duplicate": []}
    rng = np.random.default_rng(71)
    for i, row in enumerate(rows):
        failures = [trial for trial in row["methods"]["resampling"]
                    if trial["error"] is not None and trial["error"] > THRESHOLD]
        if len(failures) < 2:
            continue
        first, second = failures[:2]
        goal = row["goal"]
        base = {"goal": goal, "previous": first["action"], "trajectory": first["trajectory"],
                "error": first["error_vector"]}
        alternatives = {
            "all_feedback": dict(base, previous=second["action"], trajectory=second["trajectory"],
                                 error=second["error_vector"]),
            "trajectory_only": dict(base, trajectory=second["trajectory"]),
            "goal_only": dict(base, goal=(np.asarray(goal) + rng.normal(0, 0.05, 3)).tolist()),
            "duplicate": base}
        def propose(inputs):
            generator = torch.Generator().manual_seed(seed * 1000 + i)
            return policy.propose(inputs, generator, 16, 8)
        initial = propose(base)
        for key, inputs in alternatives.items():
            delta = initial - propose(inputs)
            fields[key].append([float(np.sqrt(np.mean(delta[:, :9] ** 2))),
                                float(np.sqrt(np.mean(delta[:, 9:] ** 2)))])
    return {key: {"n": len(values), "angle_rms_rad": quantiles(np.array(values)[:, 0]),
                  "time_rms_s": quantiles(np.array(values)[:, 1])}
            for key, values in fields.items() if values}


def true_physics_change(nominal, alternative, policy, seed):
    values = []
    for i, (left, right) in enumerate(zip(nominal, alternative)):
        assert left["goal"] == right["goal"]
        a, b = (row["methods"]["initial"][0] for row in (left, right))
        if any(row["error"] is None or row["error"] <= THRESHOLD for row in (a, b)):
            continue
        assert a["action"] == b["action"]
        proposals = []
        for trial in (a, b):
            observation = {"goal": left["goal"], "previous": trial["action"], "trajectory": trial["trajectory"],
                           "error": trial["error_vector"]}
            rng = torch.Generator().manual_seed(seed * 1000 + i)
            proposals.append(policy.propose(observation, rng, 16, 8))
        difference = proposals[0] - proposals[1]
        values.append([np.sqrt(np.mean(difference[:, :9] ** 2)), np.sqrt(np.mean(difference[:, 9:] ** 2))])
    values = np.asarray(values)
    return {"n": len(values), "angle_rms_rad": quantiles(values[:, 0]), "time_rms_s": quantiles(values[:, 1])}


def second_attempt(rows):
    matched = defaultdict(list)
    movement = {"resampling": [], "refine": []}
    for row in rows:
        methods = row["methods"]
        common = methods["initial"][0]
        if common["error"] is None or common["error"] <= THRESHOLD:
            continue
        old = np.asarray(common["action"])
        hits_at_two = []
        for method in ("resampling", "refine"):
            trial = methods[method][1]
            hits_at_two.append(trial["error"] is not None and trial["error"] <= THRESHOLD)
            if trial.get("action") is not None:
                delta = np.asarray(trial["action"]) - old
                movement[method].append([np.sqrt(np.mean(delta[:9] ** 2)), np.sqrt(np.mean(delta[9:] ** 2))])
        matched[row["goal_id"]].append(int(hits_at_two[1]) - int(hits_at_two[0]))
    groups = np.array([(sum(cases), len(cases)) for cases in matched.values()])
    sampled = groups[np.random.default_rng(74).integers(len(groups), size=(5000, len(groups)))].sum(axis=1)
    return {"cases": int(groups[:, 1].sum()), "delta_sr": float(groups[:, 0].sum() / groups[:, 1].sum()),
            "ci95": np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975]).tolist(),
            "action_change": {method: {"angle_rms_rad": quantiles(np.asarray(values)[:, 0]),
                                       "duration_rms_s": quantiles(np.asarray(values)[:, 1])}
                              for method, values in movement.items()}}


def main():
    torch.set_num_threads(1)
    write("pairing", audit_labels())
    analysis = {"ablations": {}, "feedback": {}, "nominal_hazards": {}, "same_action_physics_shift": {}}
    for name in ("A", "D"):
        rows = records(17, name)
        analysis["ablations"][name] = {other: compare(rows, "refine", other) for other in
                                      ("resampling", "ablate_goal", "ablate_previous", "ablate_error", "shuffled")}
        for seed in SEEDS:
            policy = load_policy(Path(f"runs/seed{seed}/refine/checkpoint.pt"))
            rows = records(seed, name)
            analysis["feedback"][f"{seed}_{name}"] = sensitivity(rows, policy, seed)
    for seed in SEEDS:
        policy = load_policy(Path(f"runs/seed{seed}/refine/checkpoint.pt"))
        nominal = records(seed, "A")
        analysis["same_action_physics_shift"][seed] = {
            name: true_physics_change(nominal, records(seed, name), policy, seed) for name in "BCDE"}
    rows = sum([records(seed, "A") for seed in SEEDS], [])
    for method in ("resampling", "refine"):
        analysis["nominal_hazards"][method] = hazards(method_history(rows, method))
    analysis["nominal_second_attempt"] = second_attempt(rows)
    write("feedback", analysis)
    print("Label audit and feedback replay analysis completed.", flush=True)


if __name__ == "__main__":
    main()
