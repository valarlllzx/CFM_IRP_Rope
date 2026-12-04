from pathlib import Path

from scripts.mixed_refinement.common import OUT as SOURCE


OUT = Path("runs/underfit_diagnosis")
SEEDS = (17, 31)
SPLITS = ("train", "val")
CONTEXTS = 60


def actor_path(out, name, seed, epoch=72):
    return out / "actors" / name / f"seed{seed}" / f"epoch{epoch:03}.pt"
