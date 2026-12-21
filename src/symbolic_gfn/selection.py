"""One-at-a-time deletion with warm-started BFGS and a fixed validation limit."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .grammar import split, terms, weighted
from .fitting import evaluate, mse, original_mse


def drop_one(tree, params, index):
    """Collapse empty sum branches, preserving the grouping and all inner parameters."""
    size = len(terms(tree))
    if size < 2 or not 0 <= index < size:
        raise ValueError("Expected one removable term")
    term_ids = iter(range(size))
    values = iter(params)
    start = []

    def visit(t):
        if t[0] == '+':
            a, b = map(visit, split(t))
            return ('+', *a, *b) if a and b else a or b
        group = [next(values) for _ in range(t.count('C') + 1)]
        if next(term_ids) != index:
            start.extend(group)
            return t
        return ()

    smaller = visit(tree)
    assert smaller and next(values, None) is None
    return smaller, np.array(start)

def refit(tree, start, train, variables, maxiter=500):
    """Warm-start BFGS. Differentiate the squared residual by complex step."""
    x, y = train
    prefix = weighted(tree)

    def loss(c):
        prediction = evaluate(prefix, x, variables, c)
        if prediction is None:
            return 1e100
        with np.errstate(all='ignore'):
            # No conjugation: imaginary displacements carry the derivative.
            error = np.mean((prediction-y)**2)
        return error if np.isfinite(error) else 1e100

    fit = minimize(loss, start, method='BFGS', jac='cs',
                   options={'gtol': 1e-9, 'maxiter': maxiter})
    if fit.status == 2 and np.max(np.abs(fit.jac)) <= 1e-8:
        # Machine precision can stop the line search near a stationary point.
        fit = minimize(loss, fit.x, method='BFGS', jac='cs',
                       options={'gtol': 1e-8, 'maxiter': maxiter})
    if not fit.success or not np.isfinite(fit.x).all() or fit.fun >= 1e100 or fit.fun > loss(start):
        raise ArithmeticError(f'Failed refit for {tree}: {fit.message}')
    return fit.x.tolist(), int(fit.status), float(np.max(np.abs(fit.jac)))

def candidate(tree, params, keep, train, validation, variables, scale):
    prefix = weighted(tree)
    errors = [original_mse(mse(prefix, x, y, variables, params), scale)
              for x, y in (train, validation)]
    if None in errors:
        raise ArithmeticError(f'Invalid reduction: {tree}')
    return dict(skeleton=tree, prefix=prefix, constants=params, kept=keep,
                n_terms=len(keep), nodes=len(prefix), train_mse=errors[0], validation_mse=errors[1])


def removal_trials(current, train, validation, variables, scale):
    """Try every remaining outer term. No test observations are passed here."""
    trials, failures = [], []
    for j, removed in enumerate(current['kept']):
        keep = tuple(i for i in current['kept'] if i != removed)
        reduced, start = drop_one(current['skeleton'], current['constants'], j)
        for limit_iter in (500, 2000):
            try:
                c, status, grad = refit(reduced, start, train, variables, maxiter=limit_iter)
                item = candidate(reduced, c, keep, train, validation, variables, scale)
            except ArithmeticError as exc:
                if limit_iter == 2000:
                    failures.append(dict(removed=removed, reason=str(exc)))
                continue
            item.update(removed=removed, bfgs_status=status, grad_inf=grad)
            if limit_iter != 500:
                item['retry_maxiter'] = limit_iter
            trials.append(item)
            break
    return trials, failures


def finish_selection(final, steps, task, details):
    """Evaluate the chosen model on test only after the last decision."""
    data, variables, scale = task['splits'], task['variables'], task['yscale']
    test = original_mse(mse(final['prefix'],*data['test'],variables,final['constants']),scale)
    path = []
    for step in steps:
        j = step['best_removal']
        best = next((t for t in step['trials'] if t['removed']==j), None)
        path.append([j,step['accepted'],best['validation_mse'] if best else None,
                     len(step.get('failures',[]))])
    out = dict(skeleton=' '.join(final['skeleton']),constants=final['constants'],
               train_mse=final['train_mse'],validation_mse=final['validation_mse'],
               test_mse=test,path=path)
    if details:
        out['steps'] = steps
    return out


def select_components(row, task, tolerance=0.01, details=False):
    """Remove at most one term per step and keep the original validation threshold."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative tolerance")
    if row["train_mse"] is None or row["validation_mse"] is None:
        return None

    train, val = task["splits"]["train"], task["splits"]["validation"]
    variables, scale = task["variables"], task["yscale"]
    tree = tuple(row["skeleton"].split())
    keep = tuple(range(len(terms(tree))))
    current = candidate(tree, row["constants"], keep, train, val, variables, scale)
    limit = (1 + tolerance) * current["validation_mse"]

    steps = []
    while current["n_terms"] > 1:
        # Каждый вариант удаляет одно слагаемое и заново подбирает коэффициенты на train.
        trials, failures = removal_trials(current, train, val, variables, scale)
        best = min(trials, key=lambda t: (t["validation_mse"], t["nodes"], t["removed"]), default=None)
        accepted = best is not None and best["validation_mse"] <= limit
        steps.append(dict(trials=trials, failures=failures, accepted=accepted,
                          best_removal=best["removed"] if best else None))
        if not accepted:
            break
        current = best

    return finish_selection(current, steps, task, details)


def apply_selection(run, task, tolerance=0.01, *, selector=select_components,
                    cache=None, refresh_top=0):
    """Annotate rows in place. Only supply a cache computed on the same task and splits."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative tolerance")
    lookup = {}
    if cache is not None and cache.get("tolerance") == tolerance:
        lookup = {r["skeleton"]: r for r in cache["rows"] if "after" in r}
    reused = 0
    for i, row in enumerate(run["rows"], 1):
        row["index"] = i
        old = lookup.get(row["skeleton"])
        same = old and all(row[k] == old[k] for k in ("constants", "train_mse", "validation_mse", "test_mse"))
        refresh = i <= refresh_top or (row["rank"] == 1 and row["n"] > 1)
        if same and not refresh:
            after = old["after"]
            reused += 1
        else:
            with np.errstate(all="ignore"):
                after = selector(row, task, tolerance)
        row["after"] = after
    run.update(tolerance=tolerance, reused=reused)
    if run.get("folder"):
        target = Path(run["folder"]) / "selection.json"
        target.write_text(json.dumps(run, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return run
