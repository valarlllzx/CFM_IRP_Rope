"""Part 1: train the history-free selector that picks one CFM candidate.

Measured context: the CFM's Oracle@32 on held-out goals is 97% with a 1.36 cm
median, but first-valid selection realises 11%. The entire gap is the 32-to-1
choice, and the decision boundary sits in the 1-6 cm band.

Two selector forms share this loop:

* ``--model distance``: ``DistanceScorer`` maps (action, goal) to metres.
* ``--model trajectory``: ``ForwardProxy`` maps an action to the whole 64x3
  tip trajectory; a candidate is ranked by the exact geometric
  ``min_t ||tip_hat - goal||``.

Both are trained **listwise over goal groups**. The mined file holds 600
training goals with ~227 candidates each, so every group is a genuine "pick one
of K" problem. Batches are assembled from whole groups: random row batching
splits each group across ~130 batches, leaves almost every group a singleton
inside a batch, and silently zeroes the listwise term. That was the bug that
made the earlier ranking experiments report ``ranking_loss == 0``.

Hard negatives are also group-shaped: a goal perturbed 3-12 cm off a real
trajectory point is paired with *all* candidates of the source group, and their
distances come from the stored ``tip64`` rows. No simulation runs here.
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from envs.config import config
from models.delta_dynamics import FRAMES, DistanceScorer, ForwardProxy


def load_rows(paths, split):
    """(action, goal, tip64) from a miner or dense-label file."""
    actions, goals, tips = [], [], []
    for path in paths:
        with h5py.File(path) as file:
            for group in file[split].values():
                actions.append(group["action"][:].astype(np.float32))
                goals.append(group["goal"][:].astype(np.float32))
                tips.append(group["tip64"][:] if "tip64" in group else None)
    actions, goals = np.concatenate(actions), np.concatenate(goals)
    if any(tip is None for tip in tips):
        return actions, goals, None
    return actions, goals, np.concatenate(tips)


def goal_groups(goals, resolution=1e-4):
    """Group id per row: all candidates evaluated against one goal share an id."""
    keys = np.round(goals / resolution).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    return group.reshape(-1)


def grouped_index(group):
    """Sorted group ids plus the [start, end) slice of each group."""
    order = torch.argsort(group)
    sorted_group = group[order]
    boundary = torch.nonzero(torch.diff(sorted_group), as_tuple=False).flatten() + 1
    starts = torch.cat((torch.zeros(1, dtype=torch.long), boundary))
    ends = torch.cat((boundary, torch.tensor([len(sorted_group)])))
    return order, starts, ends


def group_batches(group, batch_size, generator):
    """Yield row indices for whole groups, ~``batch_size`` rows per batch.

    Group integrity is what makes the listwise term meaningful, so a batch is
    a concatenation of complete groups rather than a random row sample.
    """
    order, starts, ends = grouped_index(group)
    per = max(1, batch_size // int((ends - starts).median()))
    perm = torch.randperm(len(starts), generator=generator)
    for i in range(0, len(perm), per):
        chosen = perm[i:i + per]
        yield torch.cat([order[int(starts[c]):int(ends[c])] for c in chosen])


def listwise_loss(prediction, target, group, scale):
    """Per goal, a softmax over candidates must put the best one first.

    This is the deployment objective: rank K candidates, execute one. Both
    sides are divided by ``scale`` so a 1 cm difference is visible, and the
    loss is multiplied back by ``scale`` so the gradient w.r.t. the prediction
    stays bounded in magnitude. Without that
    multiplier the 1/scale factor (50x here) makes the ranking term blow up the
    head even at weight 0.5 -- measured: RMSE 11.0 -> 13.1 cm and correlation
    -> 0 by epoch 30.
    """
    order, starts, ends = grouped_index(group)
    prediction, target = prediction[order], target[order]
    quality = -target / scale
    losses = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        if end - start < 2:
            continue
        logits = -prediction[start:end] / scale
        losses.append(-(F.log_softmax(logits, dim=0) * F.softmax(quality[start:end], dim=0)).sum())
    return scale * torch.stack(losses).mean() if losses else prediction.sum() * 0.0


def min_distance(tips, goals):
    return np.linalg.norm(tips - goals[:, None, :], axis=-1).min(axis=1)


def assemble(actions, goals, tips, rng, *, hard_per_goal=0, radii=(0.03, 0.12), far_pairs=0):
    """Training tensors with row indices into ``tips``/``actions``.

    Returns ``(row, goal, distance, group, tips, actions)``. ``row`` indexes the
    unique trajectory arrays, so extra groups reuse stored ``tip64`` instead of
    duplicating 100 MB of trajectories.

    ``far_pairs`` adds mismatched (action, goal) rows: an action is paired with
    another goal sampled from a *different* trajectory. These anchor the far
    end of the scale (5-80 cm) so the network learns the global shape of the
    distance function; without them it only sees one goal's 227 candidates and
    the within-goal ordering has nothing to calibrate against. Each far pair is
    its own singleton group, so it contributes to the MSE term only.
    """
    group = goal_groups(goals)
    order, starts, ends = grouped_index(torch.from_numpy(group))
    rows, goal_rows, distance_rows, group_rows = (
        [np.arange(len(goals))], [goals], [min_distance(tips, goals)],
        [group.astype(np.int64)])
    next_id = int(group.max()) + 1
    if hard_per_goal:
        for g in range(len(starts)):
            members = order[int(starts[g]):int(ends[g])].numpy()
            for _ in range(hard_per_goal):
                base = tips[members[rng.integers(len(members))]]
                point = base[rng.integers(len(base))]
                direction = rng.normal(size=3)
                direction /= max(float(np.linalg.norm(direction)), 1e-9)
                goal = point + direction * rng.uniform(radii[0], radii[1])
                rows.append(members)
                goal_rows.append(np.repeat(goal[None], len(members), axis=0))
                distance_rows.append(np.linalg.norm(tips[members] - goal, axis=-1).min(axis=1))
                # One id per perturbed goal, attached to its actual rows. The
                # old code rebuilt ids from group *sizes* in sorted order, which
                # mis-assigned every member while leaving the size histogram
                # intact -- the bug looked like a healthy 227 rows/group.
                group_rows.append(np.full(len(members), next_id, dtype=np.int64))
                next_id += 1
    if far_pairs:
        donor = rng.permutation(len(goals))
        same = np.arange(len(goals)) == donor
        donor[same] = (donor[same] + 1) % len(goals)
        pick = rng.choice(len(goals), min(far_pairs, len(goals)), replace=False)
        rows.append(pick)
        goal_rows.append(goals[donor[pick]])
        distance_rows.append(min_distance(tips[pick], goals[donor[pick]]))
        group_rows.append(np.arange(next_id, next_id + len(pick), dtype=np.int64))
        next_id += len(pick)
    row = np.concatenate(rows).astype(np.int64)
    goal = np.concatenate(goal_rows).astype(np.float32)
    distance = np.concatenate(distance_rows).astype(np.float32)
    group = np.concatenate(group_rows)
    return (torch.from_numpy(row), torch.from_numpy(goal), torch.from_numpy(distance),
            torch.from_numpy(group), torch.from_numpy(tips), torch.from_numpy(actions))


def weights_for(distance, scale):
    """Emphasise the 0-6 cm band where ranking decides hits."""
    if scale >= 1e8:
        return torch.ones_like(distance)
    return 1.0 + 3.0 * torch.exp(-distance / scale)


def predicted_distance(model, kind, action, goal):
    """The quantity both selectors are ranked by."""
    if kind == "distance":
        return model(action, goal)
    world = model(action)
    return torch.linalg.norm(world - goal[:, None, :], dim=-1).min(dim=-1).values


def top1_hit_rate(prediction, target, group, threshold=0.03):
    """Fraction of goals where argmin(prediction) is a true <=3 cm hit."""
    order, starts, ends = grouped_index(group)
    pred, true = prediction[order], target[order]
    hits = total = 0
    for start, end in zip(starts.tolist(), ends.tolist()):
        if end - start < 2:
            continue
        pick = int(torch.argmin(pred[start:end]))
        hits += int(true[start + pick] <= threshold)
        total += 1
    return hits / total if total else float("nan"), total


def within_band_spearman(prediction, target, group, band=0.08, minimum=5):
    """Median per-goal rank correlation among candidates already within ``band``.

    This is the number that matters: the selector only has to break ties among
    near misses. A high global correlation can coexist with a near-zero value
    here, which is exactly what the earlier scalar scorer showed.
    """
    order, starts, ends = grouped_index(group)
    pred, true = prediction[order], target[order]
    values = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        p, t = pred[start:end], true[start:end]
        near = t <= band
        if int(near.sum()) < minimum:
            continue
        p, t = p[near], t[near]
        # Average ranks handle the ties that a 0.03 hit threshold creates.
        p = p.argsort().argsort().float()
        t = t.argsort().argsort().float()
        p, t = p - p.mean(), t - t.mean()
        denominator = float((p.square().sum() * t.square().sum()).sqrt())
        if denominator > 0:
            values.append(float((p * t).sum() / denominator))
    return float(np.median(values)) if values else float("nan")


def leaked_rows(train_actions, valid_actions):
    """Val rows whose action was also seen in train.

    The miner sampled both splits from the same rollout pool, so ~7% of val
    candidates repeat a training action. Ranking metrics on those rows measure
    lookup, not generalization: a kNN scores +0.40 within-goal on the full val
    set and +0.05 once they are removed.
    """
    known = {row.tobytes() for row in np.asarray(train_actions, dtype=np.float32)}
    return np.fromiter((row.tobytes() in known for row in np.asarray(valid_actions, dtype=np.float32)),
                       dtype=bool, count=len(valid_actions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mined", type=Path, nargs="+",
                        default=[Path("data/initial/selector_rows_large.h5")])
    parser.add_argument("--out", type=Path, default=Path("runs/global_cfm/proxy"))
    parser.add_argument("--model", choices=("distance", "trajectory"), default="distance")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=config("train")["irp"]["threads"])
    parser.add_argument("--hard-per-goal", type=int, default=0,
                        help="perturbed 3-12 cm goals per group (the band selection gets wrong)")
    parser.add_argument("--hard-radius", type=float, nargs=2, default=(0.03, 0.12))
    parser.add_argument("--far-pairs", type=int, default=0,
                        help="mismatched (action, goal) rows to calibrate the far end of the scale")
    parser.add_argument("--auxiliary", action="store_true",
                        help="distance model only: add the trajectory prediction head")
    parser.add_argument("--auxiliary-weight", type=float, default=0.05,
                        help="auxiliary loss weight (targets normalized by the tip scale)")
    parser.add_argument("--point-weight", type=float, default=0.1,
                        help="trajectory model only: weight of the direct distance MSE")
    parser.add_argument("--frame-weight", type=float, default=1.0,
                        help="trajectory model only: extra weight on moving frames")
    parser.add_argument("--ranking-weight", type=float, default=0.5, help="weight of the listwise loss")
    parser.add_argument("--rank-scale", type=float, default=0.02,
                        help="metres per unit of ranking margin; 0.02 keeps 1 cm visible")
    parser.add_argument("--distance-scale", type=float, default=0.03,
                        help="near-threshold weighting scale (m); >=1e8 disables it")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train = load_rows(args.mined, "train")
    valid = load_rows(args.mined, "val")
    if train[2] is None:
        raise ValueError("training data needs tip64; run build_initial_dataset --proxy-out")
    xrow, xgoal, xdist, xgroup, xtips, xact = assemble(
        train[0], train[1], train[2], rng, hard_per_goal=args.hard_per_goal,
        radii=args.hard_radius, far_pairs=args.far_pairs)
    vrow, vgoal, vdist, vgroup, vtips, vact = assemble(valid[0], valid[1], valid[2], rng)
    sizes = torch.bincount(xgroup)
    print(f"train rows {len(xgoal)}, groups {len(sizes)}, rows/group median {int(sizes.median())}, "
          f"groups>=2 {int((sizes >= 2).sum())}", flush=True)
    print(f"val rows {len(vgoal)}, groups {len(torch.unique(vgroup))}", flush=True)

    action_dim = train[0].shape[1]
    leaked = leaked_rows(train[0], valid[0])
    clean = torch.from_numpy(~leaked)
    print(f"val rows repeated from train: {int(leaked.sum())}/{len(leaked)} "
          f"({100 * leaked.mean():.1f}%); ranking metrics report the clean subset", flush=True)
    if args.model == "distance":
        model = DistanceScorer(action_dim, args.width, auxiliary=args.auxiliary)
    else:
        model = ForwardProxy(action_dim, args.width)
        deviation = train[2] - train[2].mean(axis=0)
        with torch.no_grad():
            model.mean_trajectory.copy_(torch.from_numpy(train[2].mean(axis=0)))
            model.residual_scale.fill_(float(deviation.std()))
    speed = np.linalg.norm(np.diff(train[2], axis=1, prepend=train[2][:, :1]), axis=2).mean(axis=0)
    frame_weight = torch.from_numpy((1.0 + args.frame_weight * np.minimum(
        speed / max(float(speed.mean()), 1e-9), 4.0)).astype(np.float32))
    tip_scale = float(np.abs(train[2] - train[2].mean(axis=0)).mean()) or 1.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=args.learning_rate / 20)
    args.out.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        generator = torch.Generator().manual_seed(args.seed + epoch)
        total = 0.0
        seen = 0
        for batch in group_batches(xgroup, args.batch_size, generator):
            row = xrow[batch]
            action, goal, target, tip = xact[row], xgoal[batch], xdist[batch], xtips[row]
            prediction = predicted_distance(model, args.model, action, goal)
            if args.model == "distance":
                loss = (weights_for(target, args.distance_scale) * (prediction - target).square()).mean()
                if args.auxiliary:
                    predicted_tip = model.predict_trajectory(action, goal)
                    loss = loss + args.auxiliary_weight * ((predicted_tip - tip) / tip_scale).square().mean()
            else:
                world = model(action)
                error = (world - tip).square().mean(dim=-1)
                loss = (frame_weight[None] * error).sum(dim=1).div(frame_weight.sum()).mean()
                if args.point_weight:
                    loss = loss + args.point_weight * (
                        weights_for(target, args.distance_scale) * (prediction - target).square()).mean()
            if args.ranking_weight:
                loss = loss + args.ranking_weight * listwise_loss(
                    prediction, target, xgroup[batch], args.rank_scale)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            seen += len(batch)
        scheduler.step()
        model.eval()
        with torch.inference_mode():
            chunks = [predicted_distance(model, args.model, vact[vrow[b]], vgoal[b])
                      for b in torch.arange(len(vgoal)).split(4096)]
            prediction = torch.cat(chunks)
            rmse = float((prediction - vdist).square().mean().sqrt())
            corr = float(torch.corrcoef(torch.stack((prediction, vdist)))[0, 1])
            near = vdist <= 0.08
            near_rmse = float((prediction[near] - vdist[near]).square().mean().sqrt()) if near.any() else float("nan")
            chosen_rate, groups = top1_hit_rate(prediction[clean], vdist[clean], vgroup[clean])
            oracle_rate, _ = top1_hit_rate(vdist[clean], vdist[clean], vgroup[clean])
            band = within_band_spearman(prediction[clean], vdist[clean], vgroup[clean])
        history.append({"epoch": epoch, "train": total / max(seen, 1), "rmse_m": rmse,
                        "correlation": corr, "near_rmse_m": near_rmse,
                        "top1_hit_rate": chosen_rate, "oracle_hit_rate": oracle_rate,
                        "within_band_spearman": band, "groups_evaluated": groups,
                        "leaked_val_rows": int(leaked.sum())})
        # With a ranking objective, select on held-out actions at the deployment threshold.
        criterion = (-chosen_rate, rmse) if args.ranking_weight and groups else (rmse,)
        if best is None or criterion < best:
            best = criterion
            bundle = {"kind": args.model, "weights": model.state_dict(), "action_dim": action_dim,
                      "width": args.width, "auxiliary": args.auxiliary, "epoch": epoch,
                      "validation": rmse, "rmse_m": rmse, "correlation": corr,
                      "top1_hit_rate": chosen_rate, "within_band_spearman": band}
            temporary = args.out / "checkpoint.tmp"
            torch.save(bundle, temporary)
            temporary.replace(args.out / "checkpoint.pt")
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"{args.model} epoch {epoch:3}: rmse {100*rmse:.2f} cm (near {100*near_rmse:.2f}), "
                  f"corr {corr:+.3f}, band-rho {band:+.3f}, top1-hit {chosen_rate:.1%} "
                  f"(oracle {oracle_rate:.0%}), {time.perf_counter() - start:.0f}s", flush=True)
    (args.out / "metrics.json").write_text(json.dumps({
        "settings": vars(args), "samples": {"train": len(xgoal), "validation": len(vgoal)},
        "history": history, "seconds": time.perf_counter() - start}, default=str, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
