"""Reporting in original units and frequency-weighted structural statistics."""
from collections import Counter
from statistics import median

from .grammar import terms, matches
from .fitting import formula


def original_formula(row, scales, yscale):
    """Use original units, preserving the generated terms and parameter order."""
    params = iter(row['constants'])
    parts = []
    for t in terms(tuple(row['skeleton'].split())):
        inner = [next(params) for _ in range(t.count('C'))]
        weight = yscale * next(params)
        if len(t) == 1 and t[0] in scales:
            weight /= scales[t[0]]
            body = t[0]
        else:
            labels = {k: f'({k}/{s:.9g})' for k,s in scales.items() if s != 1.}
            body = formula([labels.get(token, token) for token in t], inner)
        sign = (' − ' if weight < 0 else ' + ') if parts else ('−' if weight < 0 else '')
        parts.append(f'{sign}{abs(weight):.8g}·{body}')
    assert next(params,None) is None
    return ''.join(parts).replace(' * ', '·').replace('+ -','− ').replace('(x)²','x²').replace('(y)²','y²')

def parts(row):
    return terms(tuple(row['skeleton'].split()))


def group_key(row):
    return tuple(sorted(parts(row)))


def summarize(task,run):
    rows = run['rows']
    valid = [r for r in rows if r['after'] is not None]
    groups = Counter()
    example = {}
    for r in valid:
        key = group_key(r['after'])
        groups[key] += r['n']
        example.setdefault(key,r)
    pairs = [r for r in valid if r['test_mse'] is not None and r['after']['test_mse'] is not None]
    def errors(after):
        values = [(r['after'] if after else r)['test_mse'] for r in pairs for _ in range(r['n'])]
        return median(values) if values else None
    def exact(after):
        if task.get('reference_terms') is None:
            return None
        return sum(r['n'] for r in valid
                   if matches((r['after'] if after else r)['skeleton'].split(),task))
    count = sum(r['n'] for r in valid)
    return dict(count=count,groups=groups,example=example,
                shortened=sum(r['n'] for r in valid if len(parts(r['after']))<len(parts(r))),
                before=sum(r['n']*len(parts(r)) for r in valid)/count if count else None,
                after=sum(r['n']*len(parts(r['after'])) for r in valid)/count if count else None,
                mse0=errors(False),mse1=errors(True),match0=exact(False),match1=exact(True),
                paired=sum(r['n'] for r in pairs),
                failed=sum(step[3] for r in valid for step in r['after']['path']))
