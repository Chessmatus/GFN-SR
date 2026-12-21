"""Final sampling, coefficient fitting, frequency ranking and output."""
from collections import Counter
from dataclasses import asdict
import json

import torch

from .fitting import Fitter, formula, mse, original_mse
from .grammar import matches, weighted
from .policy import Policy, replay
from .training import rng_state


@torch.no_grad()
def sample(exp, n, seed, batch=None):
    if type(n) is not int or n < 1 or (batch is not None and (type(batch) is not int or batch < 1)):
        raise ValueError('Положительное целое число генераций и размер батча обязательны.')
    batch = batch or exp.cfg.batch
    previous = rng_state(exp.device)
    policy = exp.policy
    was_training = policy.training
    policy.eval()
    draws = []
    try:
        generator = torch.random.default_generator if exp.device.type == 'cpu' else getattr(torch,exp.device.type)
        generator.manual_seed(seed)
        for i in range(0,n,batch):
            raw,_ = policy.draw(min(n-i,batch))
            draws.extend(raw)
    finally:
        rng_state(exp.device,previous)
        policy.train(was_training)
    return draws

def score_sample(exp, draws, counts):
    # Independent post-sampling fitter, preserving training fits and visit counts.
    c = exp.cfg
    fit = Fitter(*exp.splits['train'], exp.variables, c.seed, maxiter=c.maxiter, refit_every=c.refit_every)
    fit.rng.bit_generator.state = exp.fitter.rng.bit_generator.state
    for raw in counts:
        t = weighted(raw)
        if t in exp.fitter.cache:
            fit.cache[t] = exp.fitter.cache[t]
            fit.visits[t] = exp.fitter.visits[t]
    for raw in draws:
        fit.fit(weighted(raw))
    rows = []
    for raw, n in counts.most_common():
        t = weighted(raw)
        train, coeff = fit.cache[t]
        def score(split):
            if train is not None:
                return original_mse(mse(t,*exp.splits[split],exp.variables,coeff),exp.task['yscale'])
        rows.append(dict(skeleton=' '.join(raw), prefix=t, n=n, constants=coeff, formula=formula(t,coeff),
                         reference=matches(raw,exp.task), train_mse=original_mse(train,exp.task['yscale']),
                         validation_mse=score('validation'),test_mse=score('test')))
    return rows


def rank(rows):
    # Probability only breaks empirical frequency ties. No split MSE is used.
    rows.sort(key=lambda r: (-r['n'], -r['logp'], r['skeleton']))
    ties = Counter(r['n'] for r in rows)
    first = {}
    for i, row in enumerate(rows,1):
        row['rank'] = first.setdefault(row['n'],i)
        row['ties'] = ties[row['n']]


@torch.no_grad()
def add_log_probabilities(exp, rows):
    """Evaluate the exact probability of each observed action sequence on CPU."""
    with torch.random.fork_rng(devices=[]):
        net = Policy(exp.policy.grammar, exp.cfg.width, exp.cfg.layers)
    net.load_state_dict(exp.policy.state_dict())
    net.eval()
    for i in range(0, len(rows), 64):
        block = rows[i:i+64]
        trace = replay(net.grammar, [tuple(r["skeleton"].split()) for r in block])
        for row, lp in zip(block, net.log_forward(trace).tolist(), strict=True):
            row["logp"] = lp


def sample_result(exp, rows, seed, total):
    run = dict(history=list(exp.history), rows=rows, config=asdict(exp.cfg),
               seed=seed, total=total, archived=False)
    if exp.folder is not None:
        run["folder"] = str(exp.folder)
        torch.save({k: v.detach().cpu() for k, v in exp.policy.state_dict().items()}, exp.folder/"policy.pt")
        name = f"graphs_{len(exp.history)}_{seed}_{total}_b{exp.cfg.batch}.json"
        data = dict(task=exp.task["name"], config=run["config"], device=str(exp.device),
                    steps=len(exp.history), xscale=exp.task["xscale"], yscale=exp.task["yscale"],
                    sample_seed=seed, sample_batch=exp.cfg.batch, total=total, graphs=rows)
        (exp.folder/name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return run


def generate(exp, n_samples, seed):
    """Draw from the trained policy and rank observed trees without using test errors."""
    draws = sample(exp, n_samples, seed)
    counts = Counter(draws)
    rows = score_sample(exp, draws, counts)
    add_log_probabilities(exp, rows)
    rank(rows)  # Сначала частота, внутри ничьей — вероятность дерева.
    return sample_result(exp, rows, seed, len(draws))
