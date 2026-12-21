"""Evaluate real-domain prefix expressions and fit per-occurrence constants with BFGS."""
from collections import Counter
import warnings

import numpy as np
from scipy.optimize import minimize

OPS = ('+', '-', '*', '/', 'sqrt', 'log', 'exp', 'sin', 'cos', 'square')

FUNCTIONS = dict(zip(OPS,(np.add,np.subtract,np.multiply,np.divide,np.sqrt,np.log,
                          np.exp,np.sin,np.cos,np.square)))
FUNCTIONS['log1p'] = np.log1p
BINARY = set(OPS[:4])


def evaluate(tokens, x, variables, constants):
    stack = []
    j = len(constants)
    with np.errstate(all='ignore'):
        for op in reversed(tokens):
            if op == 'C':
                j -= 1
                stack.append(constants[j])
            elif op in ('1', '2'):
                stack.append(float(op))
            elif op in variables:
                stack.append(x[:,variables.index(op)])
            else:
                left = stack.pop()
                val = FUNCTIONS[op](left,stack.pop()) if op in BINARY else FUNCTIONS[op](left)
                if not np.isfinite(val).all():
                    return None
                stack.append(val)
    return stack[0]


def mse(tokens, x, y, variables, constants):
    pred = evaluate(tokens,x,variables,constants)
    if pred is not None:
        with np.errstate(all='ignore'):
            value = np.mean((y-pred)**2)
        if np.isfinite(value):
            return float(value)
    return None


class Fitter:
    def __init__(self, x,y,variables,seed, *, maxiter=50, refit_every=32):
        self.x,self.y,self.variables = x,y,variables
        self.rng = np.random.default_rng(seed)
        self.maxiter, self.refit_every = maxiter, refit_every
        self.evaluations = 0
        self.cache = {}
        self.visits = Counter()

    def fit(self, tokens):
        self.visits[tokens] += 1
        n = tokens.count('C')
        old = self.cache.get(tokens)
        if old is not None and (not n or self.visits[tokens]%self.refit_every):
            return old
        start = np.ones(n) if old is None else self.rng.normal(size=n)
        def loss(params):
            self.evaluations += 1
            err = mse(tokens,self.x,self.y,self.variables,params)
            return 1.e30 if err is None else err
        params = start
        if n:
            if loss(start)>=1.e30:
                for _ in range(3):
                    start=self.rng.uniform(-2,2,size=n)
                    if loss(start)<1.e30:
                        break
            with warnings.catch_warnings(), np.errstate(all='ignore'):
                warnings.simplefilter('ignore', RuntimeWarning)
                opt = minimize(loss,start,method='BFGS',options={'maxiter':self.maxiter,'gtol':1.e-7})
            params = opt.x if loss(opt.x)<=loss(start) else start
        self.evaluations += 1
        error = mse(tokens,self.x,self.y,self.variables,params)
        candidate = (error,params.tolist())
        if old is not None and old[0] is not None and (error is None or old[0]<error):
            candidate = old
        self.cache[tokens] = candidate
        return candidate


def formula(tokens, constants):
    stack=[]
    j=len(constants)
    for token in reversed(tokens):
        if token in BINARY:
            left,right=stack.pop(),stack.pop()
            stack.append(f'({left} {token} {right})')
        elif token=='square':
            stack.append(f'({stack.pop()})²')
        elif token in FUNCTIONS:
            stack.append(f'{token}({stack.pop()})')
        elif token=='C':
            j-=1
            stack.append(f'{constants[j]:.7g}')
        else:
            stack.append(token)
    return stack[0]


def init_worker(x,y,variables,seed,maxiter):
    global shared
    shared = (x,y,variables,seed,maxiter)

def first_fit(t):
    x,y,v,seed,maxiter = shared
    start = mse(t,x,y,v,np.ones(t.count('C')))
    if start is None or start >= 1e30:
        return None  # draws from the main fitter's RNG must remain ordered
    fit = Fitter(x,y,v,seed,maxiter=maxiter)
    return fit.fit(t), fit.evaluations


def original_mse(error, yscale):
    """Report unrepresentable errors like other undefined MSEs in the archive."""
    if error is None:
        return None
    scaled = float(error) * float(yscale)**2
    return scaled if np.isfinite(scaled) else None

def pooled_losses(fit, trees, pool):
    fresh = list(dict.fromkeys(t for t in trees if t not in fit.cache)) if pool else []
    pending = dict(zip(fresh,pool.map(first_fit,fresh,chunksize=4))) if fresh else {}
    errors = []
    for t in trees:
        item=pending.pop(t,None)
        if item is None:
            err,_=fit.fit(t)
        else:
            result,count=item
            fit.cache[t]=result
            fit.visits[t]+=1
            fit.evaluations+=count
            err=result[0]
        errors.append(err)
    return errors
