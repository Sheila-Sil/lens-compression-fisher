"""Time paired 64 x 64 training steps of the paper's network on this machine."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lenscomp.codecs import learned
from lenscomp.training_data import make_training_set

smooth, sub = make_training_set(200, seed=0)


def run(n):
    t = time.time()
    learned.train(sub, 2.0, n, 1e-4, crop=64, paired=smooth, signal_weight=7.0, log_every=0)
    return time.time() - t


short = run(3)
rate = 30 / (run(33) - short)
print(f"{rate:.2f} steps/s; 200,000 steps would take {200000 / rate / 3600:.0f} h")
