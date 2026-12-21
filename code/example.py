"""Small CPU example on synthetic observations. No saved data or Jupyter needed."""
import numpy as np
import torch

from symbolic_gfn.data import make_task
from symbolic_gfn.generation import generate
from symbolic_gfn.metrics import original_formula, summarize
from symbolic_gfn.selection import apply_selection
from symbolic_gfn.training import Experiment, Settings, train


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)

    def observations(n):
        X = rng.uniform(-1, 1, (n, 1))
        return X, 2.5 * X[:, 0] ** 2 + rng.normal(0, 0.001, n)

    task = make_task(["z"], train=observations(128), validation=observations(64),
                     test=observations(64), name="custom")
    cfg = Settings(device="cpu", steps=240, batch=64, log_every=80, depth=2, width=64, reward_power=24)
    exp = Experiment(cfg, task)  # No folder means no checkpoint or output files.
    train(exp)
    run = generate(exp, n_samples=128, seed=10017)
    apply_selection(run, task, tolerance=0.01)

    stats = summarize(task, run)
    print("Shortened", stats["shortened"], "of", run["total"])
    scales = dict(zip(task["variables"], task["xscale"]))
    for row in run["rows"][:3]:
        before = original_formula(row, scales, task["yscale"])
        after = row["after"]
        if after is not None:
            print(row["n"], before, "→", original_formula(after, scales, task["yscale"]),
                  "test MSE", after["test_mse"])


if __name__ == "__main__":
    main()
