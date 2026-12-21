"""Create a regression task from arrays or load a task and results from JSON."""
import json
from pathlib import Path

import numpy as np

from .fitting import OPS


def make_task(variables, train, validation, test, *, name="regression", title=None,
              truth="", reference_terms=None, xscale=None, yscale=1.0, index=0):
    """Build a task from three (X, y) pairs in model units. X is 2-D and y is 1-D.

    Scales convert model coordinates to original units. The optional prefix terms
    are for reporting only. Training uses no reference expression.
    """
    variables = tuple(variables)
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("Provide unique variable names")
    if any(not v.isidentifier() or v in (*OPS, "C", "log1p") for v in variables):
        raise ValueError("Expected identifiers distinct from grammar tokens")
    scales = np.ones(len(variables)) if xscale is None else np.asarray(xscale, dtype=float)
    if scales.shape != (len(variables),) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Expected one positive finite scale per input")
    if not np.isfinite(yscale) or yscale <= 0:
        raise ValueError("Expected a positive finite target scale")
    splits = {}
    for part, (x, y) in dict(train=train, validation=validation, test=test).items():
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if y.ndim != 1 or y.size == 0 or x.shape != (y.size, len(variables)):
            raise ValueError(f"{part}: expected X[n, {len(variables)}] and y[n]")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"{part}: nonfinite observations")
        splits[part] = (np.ascontiguousarray(x), np.ascontiguousarray(y))
    return dict(name=name, title=title or name, truth=truth, variables=variables, splits=splits,
                xscale=scales.tolist(), yscale=float(yscale), reference_terms=reference_terms, index=index)


def load_task(path):
    """Read rows stored in feature order, with the target in the last column."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = {}
    for split, rows in raw["splits"].items():
        a = np.asarray(rows, dtype=float)
        pairs[split] = (a[:, :-1], a[:, -1])
    keys = ("name", "title", "truth", "reference_terms", "xscale", "yscale", "index")
    return make_task(raw["variables"], **pairs, **{k: raw[k] for k in keys if k in raw})


def load_run(path):
    """Read one run, checking that the histogram matches the sample size."""
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    # A saved run is input data. Never write into a directory named by an imported file.
    run.pop("folder", None)
    if sum(r["n"] for r in run["rows"]) != run["total"]:
        raise ValueError("Inconsistent tree counts")
    return run
