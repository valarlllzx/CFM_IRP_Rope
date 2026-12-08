from argparse import Namespace

import h5py
import numpy as np
import pytest
import torch

from datasets.dataset import Normalizer, load_rows
from envs.obstacles import (
    DEFAULT_MIN_SURFACE_RADIUS_M,
    load_obstacle_scenes,
    validate_obstacle_clearance,
)
from envs.rope_env import RopeEnv
from models.initial_cfm import InitialCFM, ObstacleSetEncoder
from models.policy import Policy, load_policy
from scripts.evaluate_obstacles import (
    evaluate_scene,
    generate_random_obstacle_scenes,
    summarize_results,
)
from scripts.solve import encode_obstacle_slots, oracle_obstacle_boxes, solve_global_cfm
from scripts.train_common import train


def _make_slot_batch():
    """Return synthetic (3, 4, 11) obstacle slots covering 0, 1, and 2 obstacles."""
    obs = torch.zeros((3, 4, 11), dtype=torch.float32)
    # Row 0: 0 obstacles (all zeros)
    # Row 1: 1 obstacle in slot 0, garbage in masked-out slot 2
    obs[1, 0] = torch.tensor([1.0, 0.0, 2.0, -0.48, 0.18, 0.10, 1.24, -0.08, 0.25, 0.10, 1.0])
    obs[1, 2] = torch.tensor([0.0, 9.9, -4.2, 1.3, 0.5, 0.5, 0.5, 1.0, -1.0, 0.2, 1.0])
    # Row 2: 2 obstacles in slots 1 and 3
    obs[2, 1] = torch.tensor([1.0, 0.05, 2.04, 0.57, 0.54, 0.18, 0.24, -0.05, 0.06, -0.73, 0.0])
    obs[2, 3] = torch.tensor([1.0, 0.05, 2.04, -1.09, 0.69, 0.19, 0.65, -0.05, 0.06, 0.93, 0.0])
    return obs


def test_obstacle_set_encoder_permutation_padding_and_empty_invariance():
    torch.manual_seed(7)
    encoder = ObstacleSetEncoder(slot_dim=11, embed_dim=64).eval()
    obs = _make_slot_batch()
    base_emb = encoder(obs)
    assert base_emb.shape == (3, 64)
    assert torch.isfinite(base_emb).all()

    # Permutation along slot dimension preserves embedding.
    perm = torch.tensor([3, 0, 2, 1])
    perm_emb = encoder(obs[:, perm, :])
    torch.testing.assert_close(base_emb, perm_emb, atol=1e-5, rtol=1e-5)

    # Zeroing out garbage in valid_mask=0 slot gives identical embedding.
    cleaned = obs.clone()
    cleaned[1, 2] = 0.0
    torch.testing.assert_close(base_emb, encoder(cleaned), atol=1e-6, rtol=1e-6)

    # Extra zero-padded slots (K=8 vs K=4) give identical embedding.
    padded = torch.cat((cleaned, torch.zeros((3, 4, 11))), dim=1)
    torch.testing.assert_close(base_emb, encoder(padded), atol=1e-6, rtol=1e-6)

    # Backward gradient flow stays finite even with all-empty rows.
    encoder.train()
    out = encoder(obs)
    loss = out.square().mean()
    loss.backward()
    for param in encoder.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()


def test_initial_cfm_set_mode_and_backwards_compatibility():
    torch.manual_seed(13)
    # Goal-only default retains 11.32M parameters.
    goal_only = InitialCFM(width=512, action_dim=21, goal_dim=5, blocks=6, goal_bands=0)
    params = sum(p.numel() for p in goal_only.parameters())
    assert 11_250_000 <= params <= 11_400_000

    # Legacy flat obstacle mode still encodes to 5 + 32 = 37 dims.
    flat = InitialCFM(width=32, action_dim=21, goal_dim=5, obstacle_dim=6)
    assert flat.encode({"goal": torch.zeros((2, 5)), "obstacle": torch.zeros((2, 6))}).shape == (2, 37)

    # Set-encoder mode encodes to 5 + 64 = 69 dims and trains cleanly.
    model = InitialCFM(
        width=48, action_dim=21, obstacle_dim=11, goal_dim=5,
        obstacle_mode="set", obstacle_slots=4, obstacle_embed_dim=64,
    )
    obs = _make_slot_batch()
    goal = torch.tensor([
        [0.0, 2.0, 1.5, 0.0, 1.0],
        [-0.085, 2.258, 1.315, 1.0, 0.0],
        [0.0, 2.1, 1.54, 0.0, 1.0],
    ], dtype=torch.float32)
    action = torch.tensor([[0.2], [-0.4], [0.5]], dtype=torch.float32).expand(3, 21)
    batch = {"goal": goal, "obstacle": obs, "action": action}
    assert model.encode(batch).shape == (3, 69)

    with pytest.raises(ValueError, match="4 obstacle slots"):
        model.encode({"goal": goal, "obstacle": obs[:, :3, :]})

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = torch.Generator().manual_seed(91)
    start_loss = model.loss(batch, torch.Generator().manual_seed(21)).item()
    for _ in range(120):
        opt.zero_grad()
        model.loss(batch, rng).backward()
        opt.step()
    end_loss = model.loss(batch, torch.Generator().manual_seed(21)).item()
    assert end_loss < start_loss * 0.5

    s1 = model.sample(batch, torch.Generator().manual_seed(55), 8)
    s2 = model.sample(batch, torch.Generator().manual_seed(55), 8)
    assert s1.shape == (3, 21)
    torch.testing.assert_close(s1, s2)


def test_mask_aware_3d_normalizer_and_loss_weight():
    obs = _make_slot_batch()
    # Zero out masked-slot garbage so valid-slot comparison is clean.
    obs[1, 2] = 0.0
    rows = {
        "goal": torch.tensor([
            [0.0, 2.0, 1.5, 1.0, 0.0],
            [0.1, 2.1, 1.3, 0.0, 1.0],
            [-0.1, 2.1, 1.6, -1.0, 0.0],
        ], dtype=torch.float32),
        "obstacle": obs,
        "action": torch.linspace(-1.0, 1.0, 63, dtype=torch.float32).reshape(3, 21),
        "loss_weight": torch.tensor([1.0, 3.0, 2.0], dtype=torch.float32),
    }

    norm = Normalizer.fit(rows)
    assert "loss_weight" not in norm.stats
    obs_mean, obs_std = norm.stats["obstacle"]
    assert obs_mean.shape == (11,) and obs_std.shape == (11,)
    assert obs_mean[0] == 0.0 and obs_std[0] == 1.0
    assert obs_mean[10] == 0.0 and obs_std[10] == 1.0

    # Shared stats match pooled valid slots only (ignoring padded slots).
    valid_only = torch.stack([obs[1, 0], obs[2, 1], obs[2, 3]], dim=0)
    torch.testing.assert_close(obs_mean[1:10], valid_only[:, 1:10].mean(0))
    torch.testing.assert_close(obs_std[1:10], valid_only[:, 1:10].std(0, unbiased=False).clamp_min(1e-5))

    # Slot-order permutation invariance of Normalizer.fit.
    perm_rows = dict(rows, obstacle=obs[:, torch.tensor([2, 3, 0, 1]), :])
    perm_norm = Normalizer.fit(perm_rows)
    torch.testing.assert_close(perm_norm.stats["obstacle"][0], obs_mean)
    torch.testing.assert_close(perm_norm.stats["obstacle"][1], obs_std)

    encoded = norm.encode(rows)
    torch.testing.assert_close(encoded["loss_weight"], rows["loss_weight"])
    # Padded slots remain exact 0.0 after encoding.
    padded_mask = rows["obstacle"][..., 0] < 0.5
    assert torch.all(encoded["obstacle"][padded_mask] == 0.0)
    # valid_mask and allow_contact remain unscaled on valid slots.
    valid_mask = rows["obstacle"][..., 0] > 0.5
    torch.testing.assert_close(encoded["obstacle"][valid_mask][:, 0], rows["obstacle"][valid_mask][:, 0])
    torch.testing.assert_close(encoded["obstacle"][valid_mask][:, 10], rows["obstacle"][valid_mask][:, 10])

    # All-empty obstacle tensor fits without NaNs.
    empty_norm = Normalizer.fit({"goal": rows["goal"], "obstacle": torch.zeros((3, 4, 11)), "action": rows["action"]})
    assert torch.isfinite(empty_norm.stats["obstacle"][0]).all()
    assert torch.isfinite(empty_norm.stats["obstacle"][1]).all()

    # ConditionalFlow.loss honors batch["loss_weight"].
    model = InitialCFM(
        width=24, action_dim=21, obstacle_dim=11, goal_dim=5,
        obstacle_mode="set", obstacle_slots=4, obstacle_embed_dim=16,
    )
    b_heavy = dict(encoded, loss_weight=torch.tensor([10.0, 0.0, 0.0]))
    b_zero = dict(encoded, loss_weight=torch.tensor([0.0, 0.0, 0.0]))
    assert model.loss(b_zero, torch.Generator().manual_seed(5)).item() == 0.0
    assert model.loss(b_heavy, torch.Generator().manual_seed(5)).item() > 0.0


def test_train_and_load_policy_roundtrip_with_set_obstacles_and_loss_weight(tmp_path):
    h5_path = tmp_path / "obstacle_dense.h5"
    obs = _make_slot_batch()
    obs[1, 2] = 0.0
    obs_np = np.repeat(obs.numpy(), 6, axis=0)
    goal_np = np.tile(
        np.array([[0.0, 2.0, 1.5, 1.0, 0.0],
                  [-0.08, 2.25, 1.32, 0.0, 1.0],
                  [0.0, 2.1, 1.54, 0.0, 1.0]], dtype=np.float32),
        (6, 1),
    )
    act_np = np.zeros((len(obs_np), 21), dtype=np.float32)
    act_np[:, -1] = 1.6
    weight_np = np.linspace(1.0, 2.5, len(obs_np), dtype=np.float32)

    with h5py.File(h5_path, "w") as f:
        for split in ("train", "val"):
            grp = f.create_group(f"{split}/A")
            grp.create_dataset("goal", data=goal_np)
            grp.create_dataset("obstacle", data=obs_np)
            # Perceived slots differ from oracle, so conditioning on them is observable.
            grp.create_dataset("obstacle_rgbd", data=obs_np + 0.01)
            grp.create_dataset("action", data=act_np)
            grp.create_dataset("loss_weight", data=weight_np)

    # Confirm optional loss_weight loads cleanly, and absence of loss_weight is also tolerated.
    loaded_with_w = load_rows(h5_path, "train", ("goal", "obstacle", "action"), optional_fields=("loss_weight",))
    assert "loss_weight" in loaded_with_w and loaded_with_w["loss_weight"].shape == (len(obs_np),)

    h5_no_w = tmp_path / "obstacle_no_w.h5"
    with h5py.File(h5_no_w, "w") as f:
        grp = f.create_group("train/A")
        grp.create_dataset("goal", data=goal_np)
        grp.create_dataset("obstacle", data=obs_np)
        grp.create_dataset("action", data=act_np)
    loaded_no_w = load_rows(h5_no_w, "train", ("goal", "obstacle", "action"), optional_fields=("loss_weight",))
    assert "loss_weight" not in loaded_no_w

    out_dir = tmp_path / "run_obs"
    args = Namespace(
        dataset=h5_path,
        out=out_dir,
        epochs=2,
        batch_size=6,
        width=32,
        blocks=2,
        goal_bands=0,
        solver="euler",
        time_logit_mean=None,
        condition_dropout=0.0,
        guidance=1.0,
        temperature=1.0,
        ema_decay=0.9,
        threads=1,
        learning_rate=1e-3,
        seed=17,
        limit=None,
        obstacle_dim=0,
        obstacle_mode="set",
        obstacle_slots=4,
        obstacle_embed_dim=32,
        save_epochs=[],
        optimizer="adamw",
        weight_decay=1e-5,
        warmup_epochs=0,
    )
    train(args)
    ckpt = out_dir / "checkpoint.pt"
    assert ckpt.is_file()
    policy = load_policy(ckpt)
    assert policy.model.obstacle_dim == 11
    assert policy.model.obstacle_mode == "set"
    assert policy.model.obstacle_slots == 4
    assert policy.model.obstacle_embed_dim == 32

    out1 = policy.propose({"goal": goal_np[1], "obstacle": obs_np[1]}, torch.Generator().manual_seed(9), 4, count=3)
    out2 = policy.propose({"goal": goal_np[1], "obstacle": obs_np[1]}, torch.Generator().manual_seed(9), 4, count=3)
    assert out1.shape == (3, 21)
    np.testing.assert_array_equal(out1, out2)

    # --obstacle-field switches the conditioning column to the perceived slots.
    rgbd_dir = tmp_path / "run_rgbd"
    args.out = rgbd_dir
    args.obstacle_field = "obstacle_rgbd"
    train(args)
    rgbd_policy = load_policy(rgbd_dir / "checkpoint.pt")
    assert rgbd_policy.normalizer.stats["obstacle"][0].shape == (11,)
    rgbd_out = rgbd_policy.propose(
        {"goal": goal_np[1], "obstacle": obs_np[1] + 0.01},
        torch.Generator().manual_seed(9), 4, count=3,
    )
    assert rgbd_out.shape == (3, 21)


def test_encode_obstacle_slots_and_solve_global_cfm_isolation():
    scenes = load_obstacle_scenes()
    front = scenes["front_blocking"]
    boxes = oracle_obstacle_boxes(front.obstacles, inflate_m=0.04)
    assert len(boxes) == 1
    np.testing.assert_allclose(boxes[0]["p_min"], [-0.18, 1.90, 0.0], atol=1e-6)
    np.testing.assert_allclose(boxes[0]["p_max"], [0.18, 2.10, 2.48], atol=1e-6)

    slots = encode_obstacle_slots(boxes, front.goal, base_pos=(0.0, 0.0, 1.7), max_slots=4, allow_contact=True)
    assert slots.shape == (4, 11) and slots.dtype == np.float32
    assert slots[0, 0] == 1.0 and slots[0, 10] == 1.0
    np.testing.assert_allclose(slots[0, 1:4], boxes[0]["center"] - np.array([0.0, 0.0, 1.7]), atol=1e-6)
    np.testing.assert_allclose(slots[0, 4:7], boxes[0]["half_extents"], atol=1e-6)
    np.testing.assert_allclose(slots[0, 7:10], np.asarray(front.goal) - boxes[0]["center"], atol=1e-6)
    assert np.all(slots[1:] == 0.0)

    # Goal-only policy (obstacle_dim=0) never receives "obstacle" even in an obstacle env.
    env = RopeEnv(obstacles=scenes["interference_below"].obstacles)
    act = np.asarray(scenes["interference_below"].action, dtype=float)

    class GoalOnlyPolicy:
        kind = "initial"

        def __init__(self, output):
            self.output = output
            self.inputs = []
            self.model = type("M", (), {"goal_dim": 3})()

        def propose(self, observation, generator, steps, count):
            self.inputs.append(observation)
            return np.repeat(self.output[None], count, axis=0)

    goal_policy = GoalOnlyPolicy(act)
    hist_plain = solve_global_cfm(
        env, scenes["interference_below"].goal, goal_policy,
        seed=3, steps=4, proposals=2, threshold=0.05, first_valid=True,
    )
    assert set(goal_policy.inputs[0]) == {"goal"}
    assert hist_plain[0]["executed"]

    # Obstacle-set policy receives "obstacle" of shape (4, 11) on both 5D and 3D queries.
    rows = {
        "goal": torch.zeros((4, 5)),
        "obstacle": torch.zeros((4, 4, 11)),
        "action": torch.from_numpy(np.repeat(act[None], 4, axis=0)).float(),
    }
    set_model = InitialCFM(
        width=24, action_dim=21, obstacle_dim=11, goal_dim=5,
        obstacle_mode="set", obstacle_slots=4, obstacle_embed_dim=16,
    ).eval()

    class RecordingPolicy(Policy):
        def __init__(self, model, normalizer):
            super().__init__(model, normalizer, "initial")
            self.seen_keys = []

        def propose(self, observation, generator, steps, count=1):
            self.seen_keys.append(set(observation.keys()))
            return np.repeat(act[None], count, axis=0)

    rec_policy = RecordingPolicy(set_model, Normalizer.fit(rows))
    hist_5d = solve_global_cfm(
        env, scenes["interference_below"].goal, rec_policy,
        seed=4, steps=4, proposals=2, threshold=0.05,
        direction=(0.0, 1.0), perception="oracle", allow_contact=False, first_valid=True,
    )
    assert rec_policy.seen_keys[0] == {"goal", "obstacle"}
    assert hist_5d[0]["executed"] and not hist_5d[0]["obstacle_collision"]

    # 3D goal query on 5D policy exercises the batched multi-angle branch in solve_global_cfm.
    hist_3d = solve_global_cfm(
        env, scenes["interference_below"].goal, rec_policy,
        seed=4, steps=4, proposals=2, threshold=0.05,
        perception="oracle", allow_contact=False, first_valid=True,
    )
    assert hist_3d[0]["proposals"] == 2


def test_evaluate_obstacles_oracle_smoke(tmp_path):
    # Random scene generator obeys clearance and covers all 0/1/2-obstacle categories.
    random_scenes = generate_random_obstacle_scenes(8, seed=101)
    assert len(random_scenes) == 8
    base = (0.0, 0.0, 1.7)
    for sc in random_scenes:
        assert validate_obstacle_clearance(sc.obstacles, base_pos=base) >= DEFAULT_MIN_SURFACE_RADIUS_M

    named = load_obstacle_scenes()
    below = named["interference_below"]
    act = np.asarray(below.action, dtype=np.float32)

    class ExactActionModel(InitialCFM):
        @torch.inference_mode()
        def sample(self, batch, generator, steps):
            # Ignore noise and emit normalized action directly for deterministic smoke check.
            return torch.zeros((len(batch["goal"]), self.field.action_dim), dtype=torch.float32)

    rows = {
        "goal": torch.zeros((4, 5)),
        "obstacle": torch.zeros((4, 4, 11)),
        "action": torch.from_numpy(np.repeat(act[None], 4, axis=0)),
    }
    norm = Normalizer.fit(rows)
    model = ExactActionModel(
        width=24, action_dim=21, obstacle_dim=11, goal_dim=5,
        obstacle_mode="set", obstacle_slots=4, obstacle_embed_dim=16,
    ).eval()
    policy = Policy(model, norm, "initial")

    rec_named = evaluate_scene(
        below, policy, perception="oracle", seed=7, steps=2, proposals=2, threshold=0.05
    )
    assert rec_named["trial"]["executed"]
    assert rec_named["trial"]["obstacle_success"]
    assert rec_named["trial"]["hit_5cm"]

    rec_clear = evaluate_scene(
        random_scenes[0], policy, perception="oracle", seed=7, steps=2, proposals=2, threshold=0.05,
        first_valid=True,
    )
    summary = summarize_results([rec_named, rec_clear], threshold=0.05)
    assert summary["count"] == 2
    assert summary["executions"] == 2


def test_obstacle_dropout_zeroes_slots_but_keeps_goal():
    torch.manual_seed(5)
    obs = _make_slot_batch().repeat(16, 1, 1)  # 48 rows so the mask is mixed
    goal = torch.tensor([
        [0.0, 2.0, 1.5, 1.0, 0.0],
        [-0.08, 2.25, 1.32, 0.0, 1.0],
        [0.0, 2.1, 1.54, 0.0, 1.0],
    ], dtype=torch.float32).repeat(16, 1)
    action = torch.zeros((48, 21), dtype=torch.float32)
    model = InitialCFM(width=32, action_dim=21, obstacle_dim=11, goal_dim=5,
                       obstacle_mode="set", obstacle_slots=4, obstacle_embed_dim=16,
                       obstacle_dropout=0.5).train()
    batch = {"goal": goal, "obstacle": obs, "action": action}

    # The dropout mask is whole-row: dropped rows lose every slot, kept rows are untouched.
    keep = (torch.rand((48, 1, 1), generator=torch.Generator().manual_seed(11)) >= 0.5)
    masked = model._drop_obstacle(obs, torch.Generator().manual_seed(11))
    assert keep.any() and not keep.all()
    torch.testing.assert_close(masked, obs * keep.float())

    # loss() uses exactly that masked batch: reproduce it by applying the mask first,
    # then advancing the same generator to the noise draw in eval mode (no dropout).
    model.train()
    loss_train = model.loss(batch, torch.Generator().manual_seed(11)).detach()
    g = torch.Generator().manual_seed(11)
    masked = model._drop_obstacle(obs, g)
    model.eval()
    with torch.no_grad():
        loss_ref = model.loss(dict(batch, obstacle=masked), g).detach()
    torch.testing.assert_close(loss_train, loss_ref)

    # Without dropout the slots still change the loss, so the dropout is not a no-op.
    # The zero-initialised output head makes the untrained loss condition-independent,
    # so take a few optimizer steps first.
    model.obstacle_dropout = 0.0
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = torch.Generator().manual_seed(17)
    for _ in range(20):
        opt.zero_grad()
        model.loss(batch, rng).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        full = model.loss(batch, torch.Generator().manual_seed(3)).detach()
        zero = model.loss(dict(batch, obstacle=torch.zeros_like(obs)),
                          torch.Generator().manual_seed(3)).detach()
    assert not torch.isclose(full, zero)
