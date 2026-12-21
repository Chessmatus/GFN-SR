"""Experiment state, checkpointing and the trajectory balance training loop."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .fitting import Fitter, init_worker, pooled_losses
from .grammar import ConstrainedGrammar, matches, weighted
from .policy import AdaptiveBaseline, Policy, policy_optimizer, training_log_rewards


@dataclass(frozen=True)
class Settings:
    equation: int = 1
    reward: str = 'rmse'
    steps: int = 64
    batch: int = 64
    lr: float = 5e-4
    lr_z: float = .05
    reward_power: float = 1.
    gamma: float = .9
    alpha: float = .9
    queue_size: int = 64
    width: int = 250
    layers: int = 2
    depth: int = 4
    penalty: float = 0.
    free_nodes: int = 8
    clip: float = 5.
    maxiter: int = 50
    refit_every: int = 32
    seed: int = 17
    device: str = 'auto'
    log_every: int = 16
    save_every: int = 100
    cache_limit: int = 100_000

    def __post_init__(self):
        if self.reward != 'rmse' or not isinstance(self.equation, int):
            raise ValueError('Expected an integer experiment identifier and RMSE reward.')
        for key in ('batch','width','layers','depth','queue_size','maxiter','refit_every','log_every','cache_limit'):
            if type(getattr(self,key)) is not int or getattr(self,key) < 1:
                raise ValueError(key)
        for key in ('steps','save_every','free_nodes','seed'):
            if type(getattr(self,key)) is not int or getattr(self,key) < 0:
                raise ValueError(key)
        if not (0 <= self.gamma <= 1 and 0 <= self.alpha <= 1 and self.penalty >= 0
                and all(v > 0 and math.isfinite(v) for v in (self.lr, self.lr_z, self.reward_power, self.clip))
                and math.isfinite(self.penalty)):
            raise ValueError('Проверьте параметры награды и оптимизатора.')


def resolve_device(name):
    available = {'cuda':torch.cuda.is_available(), 'mps':torch.backends.mps.is_available(), 'cpu':True}
    if name == 'auto':
        name = next(k for k,v in available.items() if v)
    if not available.get(name):
        raise RuntimeError(f'Устройство {name} недоступно. Доступность устройств — {available}')
    return torch.device(name)


def rng_state(device, state=None):
    rng = torch if device.type == 'cpu' else getattr(torch,device.type)
    if state is None:
        return rng.get_rng_state()
    rng.set_rng_state(state.cpu())


class Experiment:
    """State for one training run. Omit folder to disable file output."""

    def __init__(self, cfg, task, folder=None, resume=None):
        self.cfg, self.task = cfg, task
        self.device = resolve_device(cfg.device)
        self.splits, self.variables = task['splits'], tuple(task['variables'])
        self.folder = Path(folder) if folder is not None else None
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        grammar = ConstrainedGrammar(self.variables, self.splits['train'][0], cfg.depth)
        self.policy = Policy(grammar, cfg.width, cfg.layers).to(self.device)
        self.opt = policy_optimizer(self.policy, cfg.lr, cfg.lr_z)
        self.baseline = AdaptiveBaseline(cfg.gamma, cfg.alpha, cfg.queue_size)
        self.fitter = Fitter(*self.splits['train'], self.variables, cfg.seed,
                             maxiter=cfg.maxiter, refit_every=cfg.refit_every)
        self.history = []
        if resume:
            self.restore(resume)
        self.train_rng = rng_state(self.device)

    def save(self):
        if self.folder is None:
            return
        fit = self.fitter
        state = dict(config=asdict(self.cfg), device=self.device.type, policy=self.policy.state_dict(),
                     optimizer=self.opt.state_dict(), history=self.history, rng=self.train_rng,
                     numpy_rng=json.dumps(fit.rng.bit_generator.state), evaluations=fit.evaluations,
                     cache=fit.cache, visits=dict(fit.visits), baseline=float(self.baseline.value or 0),
                     top=list(map(float,self.baseline.top)))
        temp = self.folder/'checkpoint.tmp'
        torch.save(state,temp)
        temp.replace(self.folder/'checkpoint.pt')

    def restore(self, path):
        d = torch.load(path, map_location='cpu', weights_only=True)
        # Older notebooks used one group. Preserve Adam's per-parameter moments
        # by moving the original parameter IDs together with their groups.
        groups = d['optimizer']['param_groups']
        d['config'].setdefault('lr_z', groups[-1]['lr'])
        d['config'].setdefault('reward_power', 1.)
        if len(groups) == 1:
            group = groups[0]
            i = list(dict(self.policy.named_parameters())).index('log_z')
            z_id = group['params'].pop(i)
            groups.append(dict(group, params=[z_id]))
        editable = {'steps','device','log_every','save_every'}
        diff = [k for k,v in asdict(self.cfg).items() if k not in editable and v != d['config'][k]]
        if diff or self.device.type != d['device']:
            raise ValueError(f"Для продолжения восстановите устройство {d['device']} и параметры {diff}")
        self.policy.load_state_dict(d['policy'])
        self.opt.load_state_dict(d['optimizer'])
        self.history = d['history']
        if len(self.history) > self.cfg.steps:
            raise ValueError('steps меньше числа уже выполненных шагов.')
        self.baseline.value, self.baseline.top = d['baseline'] or None, d['top']
        self.fitter.cache = d['cache']
        self.fitter.visits.update(d['visits'])
        self.fitter.evaluations = d['evaluations']
        self.fitter.rng.bit_generator.state = json.loads(d['numpy_rng'])
        rng_state(self.device,d['rng'])

    @contextmanager
    def batches(self, workers):
        """Restore the training RNG and expose a serial or parallel scoring function."""
        if workers < 0:
            raise ValueError("workers must be nonnegative")
        self.policy.train()
        rng_state(self.device, self.train_rng)
        self.first = len(self.history)
        self.started = perf_counter()
        if workers == 0:
            yield lambda trees: pooled_losses(self.fitter, trees, None)
            return
        from multiprocessing import get_context
        args = (*self.splits["train"], self.variables, self.cfg.seed, self.cfg.maxiter)
        with get_context("spawn").Pool(workers, initializer=init_worker, initargs=args) as pool:
            yield lambda trees: pooled_losses(self.fitter, trees, pool)

    def record(self, step, loss, raw, trees, errors, utility, verbose):
        """Collect diagnostics after the optimizer update, then checkpoint if requested."""
        cfg, fit = self.cfg, self.fitter
        hits = None
        if self.task.get("reference_terms") is not None:
            hits = sum(matches(t, self.task) for t in raw)
        self.history.append(dict(
            step=step, tb=loss.item(), log_z=self.policy.log_z.item(),
            utility=float(np.mean(utility)), valid=sum(e is not None for e in errors)/cfg.batch,
            nodes=float(np.mean(list(map(len, trees)))), hits=hits, evaluations=fit.evaluations,
        ))
        if len(fit.cache) > cfg.cache_limit:
            fit.visits = Counter(dict(fit.visits.most_common(max(1, cfg.cache_limit // 2))))
            fit.cache = {t: fit.cache[t] for t in fit.visits}
        self.train_rng = rng_state(self.device)
        if verbose and (step == self.first + 1 or step % cfg.log_every == 0 or step == cfg.steps):
            duration = (perf_counter() - self.started) / (step - self.first)
            print(progress(self.history[-1], cfg.steps), f"· {duration:.2f} с/шаг", flush=True)
        if cfg.save_every and step % cfg.save_every == 0:
            self.save()

    def finish(self):
        self.save()
        if self.folder is not None:
            (self.folder/"history.json").write_text(json.dumps(self.history, allow_nan=False))


def progress(h, total):
    return (f"{h['step']:>5}/{total}  TB {h['tb']:.4g}  log Z {h['log_z']:.4g}  "
            f"средняя полезность {h['utility']:.4f}  валидных {h['valid']:.1%}")


def train(exp, workers=0, verbose=True):
    """Fit the forward policy and log Z. Resume at the next uncompleted step."""
    cfg, policy, optimizer = exp.cfg, exp.policy, exp.opt
    with exp.batches(workers) as fit_batch:
        for step in range(len(exp.history) + 1, cfg.steps + 1):
            # Генерируем деревья и подбираем их коэффициенты BFGS на train.
            raw, trace = policy.draw(cfg.batch)
            trees = [weighted(tree) for tree in raw]
            errors = fit_batch(trees)
            utility = [0.0 if e is None else 1 / (1 + np.sqrt(e)) for e in errors]
            log_r = training_log_rewards(
                exp.baseline, utility, trees, cfg.penalty, cfg.free_nodes, cfg.reward_power
            ).to(exp.device)

            # У дерева единственный обратный путь, поэтому log P_B = 0.
            residual = policy.log_z + policy.log_forward(trace) - log_r
            loss = residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.clip, error_if_nonfinite=True)
            optimizer.step()
            exp.record(step, loss, raw, trees, errors, utility, verbose)
    exp.finish()
    return exp.history
