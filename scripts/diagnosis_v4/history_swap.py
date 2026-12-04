"""Swap measured transition histories between physics while retaining the actual anchor."""

import numpy as np
import torch

from scripts.diagnosis_v4.history_data import OUT, TEST_PHYSICS, read, write
from scripts.diagnosis_v4.history_dynamics import FrozenDynamics, batch_at, examples, get_net, numeric, token_inputs


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    routes = [r for r in read(OUT / "dynamics_data.json.gz") if r["split"] == "test"]
    lookup = {(row["physics"], row["id"]): row for row in routes}
    packed = torch.load(OUT / "dynamics_fit_data.pt", map_location="cpu", weights_only=True)["test"]
    model, _ = get_net(OUT / "dynamics_history.pt")
    base = FrozenDynamics()
    counts = {}
    for physics in TEST_PHYSICS:
        donor = "tip_2g" if physics == "A" else "A"
        ids, actions, tips, lengths = [], [], [], []
        for i, (_, env, ident, depth, action, tip, _, _) in enumerate(examples(routes)):
            if physics != env or depth < 2:
                continue
            alternative = [bundle["anchor"] for bundle in lookup[(donor, ident)]["rounds"][:depth]]
            if not all(r["valid"] for r in alternative):
                continue
            np.testing.assert_array_equal(action[:depth], np.asarray([r["action"] for r in alternative], dtype=np.float32))
            swapped = tip.copy()
            swapped[:depth] = [r["tip64"] for r in alternative]
            ids.append(i)
            lengths.append(depth)
            actions.append(action)
            tips.append(swapped)
        batch = batch_at(numeric(packed), ids)
        altered = token_inputs(base, torch.tensor(np.asarray(actions)), torch.tensor(np.asarray(tips)), torch.tensor(lengths))
        index = torch.arange(len(ids))
        last = batch["length"] - 1
        altered["traces"][index, last, :192] = batch["traces"][index, last, :192]
        right = model(batch, False)
        wrong = model(batch | altered, False)
        counts[physics] = {"donor": donor, "candidates": len(ids),
                           "true_rmse_m": float((right - batch["target"]).square().mean().sqrt()),
                           "swapped_rmse_m": float((wrong - batch["target"]).square().mean().sqrt())}
    write(OUT / "dynamics_swap.json", counts)
    print(counts, flush=True)


if __name__ == "__main__":
    main()
