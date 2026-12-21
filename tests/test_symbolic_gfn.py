"""The portable package must also work outside the eleven archived tasks."""
from dataclasses import replace
import inspect
import shutil
import subprocess
import sys

import nbformat
import numpy as np
import pytest

from symbolic_gfn.data import make_task, load_task, load_run
from symbolic_gfn.training import Settings, Experiment, train
from symbolic_gfn.generation import generate
from symbolic_gfn.selection import apply_selection, select_components
from symbolic_gfn.metrics import summarize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "code"
OUT = FILES / "gfn_sr_beta24.ipynb"


def test_notebook_displays_real_algorithms():
    b = nbformat.read(OUT, as_version=4)
    code = {c.metadata.tags[0]: c.source for c in b.cells if c.cell_type == "code"}
    for tag, func in (("training", train), ("generation", generate), ("pruning", select_components)):
        assert code[tag] == inspect.getsource(func).strip()
    assert not any("class " in s for s in code.values())
    assert len([tag for tag in code if tag.startswith("train_")]) == 11


def test_copy_without_notebook_project_data_or_charts(tmp_path):
    shutil.copytree(ROOT/"src"/"symbolic_gfn", tmp_path/"symbolic_gfn",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(FILES/"example.py", tmp_path)
    script = """import sys
sys.path.insert(0, '.')
import example
example.main()
assert not set(('IPython', 'matplotlib')).intersection(sys.modules)
"""
    run = subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True,
                         capture_output=True, text=True, timeout=90)
    assert "test MSE" in run.stdout


def test_training_resumes_on_unregistered_task(tmp_path):
    rng = np.random.default_rng(42)
    def split():
        x = rng.uniform(.1, 1, (30, 2))
        return x, x[:, 0]**2 + x[:, 1]
    task = make_task(["signal", "trend"], split(), split(), split())
    cfg = Settings(equation=42, steps=4, depth=2, batch=12, width=8, device="cpu")
    full = Experiment(cfg, task)
    train(full, verbose=False)
    partial = Experiment(replace(cfg, steps=2), task, tmp_path)
    train(partial, verbose=False)
    resumed = Experiment(cfg, task, resume=tmp_path/"checkpoint.pt")
    train(resumed, verbose=False)
    assert full.history == resumed.history
    assert all(h["hits"] is None for h in full.history)
    a, b = [generate(exp, 32, seed=240) for exp in (full, resumed)]
    assert a["rows"] == b["rows"]
    apply_selection(a, task)
    assert sum(r["n"] for r in a["rows"]) == 32
    assert summarize(task, a)["match1"] is None
    with pytest.raises(ValueError):
        make_task(["sin", "y"], split(), split(), split())


def test_recompute_leaders_and_preserve_counts():
    for n in range(1, 12):
        task = load_task(FILES/"tasks"/f"{n:02d}.json")
        run = load_run(FILES/"runs"/f"{n:02d}.json")
        row = run["rows"][0]
        actual = select_components(row, task, tolerance=.01)
        assert actual["skeleton"] == row["after"]["skeleton"]
        assert actual["test_mse"] == pytest.approx(row["after"]["test_mse"], rel=1e-8, abs=1e-14)
        assert sum(r["n"] for r in run["rows"]) == run["total"]
