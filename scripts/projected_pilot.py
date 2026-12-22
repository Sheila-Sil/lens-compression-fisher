"""Run the projected-loss pilot: pairs, baselines and test-lens scoring (hours on 4 cores).

First run `python -m lenscomp decoder-test` for the Pilot 2 codec. Then run this script;
start several copies to share the training runs. `scripts/projected_tables.py` makes the tables.
Loss weights and lambdas below were chosen on validation lenses 100-119.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lenscomp.codecs import learned, linear, projected
from lenscomp.codecs.dct import DCTCodec, evidence_steps
from lenscomp.codecs.jpeg2000 import JPEG2000
from lenscomp.population import run_population

RUNS = [("nu", 4, 0.2), ("nu", 4, 0.36), ("pixel", 0, 0.5), ("pixel", 0, 0.9),
        ("mu", 60, 0.063), ("mu", 60, 0.084), ("full", 60, 0.063), ("full", 60, 0.084)]
ROOT = Path("pilot/projected/test")


def claim(d):
    """True for the first process to ask for this run."""
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(d / "claim", os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def main():
    names = [Path(f"pilot/pairs_{x}.npy") for x in ("mu0", "s", "q", "u")]
    if not all(f.exists() for f in names):
        names[0].parent.mkdir(exist_ok=True)
        for f, a in zip(names, projected.make_pairs(4000, 0)):
            np.save(f, a)
    pairs = [np.load(f) for f in names]
    score = lambda codecs, d: run_population(codecs, 50, d / "pop", n_real=512, n_boot=30, seed=0)
    if claim(ROOT / "j2k"):
        score([JPEG2000(r) for r in (0.75, 1.0, 1.25, 1.5, 2.0)], ROOT / "j2k")
    if claim(ROOT / "dct"):
        rng = np.random.default_rng(5)
        train = pairs[0][:3000] + pairs[1][:3000] + rng.standard_normal((3000, 64, 64))
        u = pairs[3][:3000].reshape(-1, 64, 64)
        score([DCTCodec(evidence_steps(u, w, sc), train, label=f"weight {w}, scale {sc}")
               for w, sc in ((4, 2.2), (4, 3.0), (0, 3.0), (0, 3.6))], ROOT / "dct")
    for seed in (0, 1, 2):
        for obj, weight, lam in RUNS:
            d = ROOT / f"{obj}_l{lam:g}_s{seed}"
            if claim(d):
                p = projected.train(pairs, lam, obj, weight, steps=2500, seed=seed, log_every=0)
                learned.save_params(p, d / "weights.npz")
                score([linear.LinearCodec(p, d.name)], d)


if __name__ == "__main__":
    main()
