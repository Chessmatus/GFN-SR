"""Prefix grammar, structural constraints and additive terms."""
from functools import lru_cache

import numpy as np

from .fitting import OPS, BINARY, evaluate


UNARY = (set(OPS) - BINARY) | {'log1p'}
TRIG = {'sin', 'cos'}
FIXED = {'1', '2'}
NUMBERS = FIXED | {'C'}
# Ordered from complex to simple, with variable order supplied by each task.
ORDER = ('square', 'sqrt', 'sin', 'cos', 'exp', 'log', 'log1p', '+', '-', '*', '/')
FORBID = {
    'square': {'square', 'sqrt', 'exp'},
    'sqrt': {'square', 'sqrt', 'exp'},
    'exp': {'log'},
    'log': {'log', 'log1p', 'sqrt', 'exp', 'sin', 'cos'},
    'log1p': {'log', 'log1p', 'sqrt', 'exp', 'sin', 'cos'},
}


def split(tree):
    """Split a binary prefix at the end of its first operand."""
    slots = 1
    for i, t in enumerate(tree[1:], 2):
        slots += (t in BINARY) - (t not in BINARY and t not in UNARY)
        if not slots:
            return tree[1:i], tree[i:]
    raise ValueError(tree)


@lru_cache(maxsize=32768)
def terms(tree):
    if tree[0] != '+':
        return (tree,)
    a, b = split(tree)
    return terms(a) + terms(b)


def weighted(tree):
    """Insert one independent BFGS parameter per outer term, after sampling."""
    if tree[0] == '+':
        a, b = split(tree)
        return ('+', *weighted(a), *weighted(b))
    return ('*', *tree, 'C')


def same(a, b):
    # Equal syntax with independently fitted parameters need not mean equal values.
    return a == b and 'C' not in a


def scaled(tree):
    if tree[0] == '*':
        a, b = split(tree)
        if b == ('C',):
            return a
    return tree


def free_factor(tree, ops):
    if tree[0] not in ops:
        return tree == ('C',)
    a, b = split(tree)
    return free_factor(a, ops) or free_factor(b, ops)


def redundant(op, a, b):
    # Multiple independent offsets or scales inside the same arithmetic chain.
    if op in ('+', '-'):
        group = ('+', '-')
    else:
        group = ('*', '/')
    if free_factor(a, group) and free_factor(b, group):
        return True
    if same(a, b):
        return True
    if op in ('+', '-') and same(scaled(a), scaled(b)):
        # f +/- C*f or C1*f +/- C2*f
        return True
    if op in ('*', '/') and a[0] == b[0] == 'exp':
        return True
    if op == '+' and a[0] == b[0] == 'square' and {a[1], b[1]} == TRIG and same(a[2:], b[2:]):
        return True
    if a[0] in BINARY:
        x, y = split(a)
        if op == '-' and a[0] == '+' and (same(x, b) or same(y, b)):
            return True
        if op == '/' and a[0] == '*' and (same(x, b) or same(y, b)):
            return True
        if op == '+' and a[0] == '-' and same(y, b):
            return True
        if op == '*' and a[0] == '/' and same(y, b):
            return True
    if b[0] in BINARY:
        x, y = split(b)
        if op == '-' and b[0] == '-' and same(a, x):
            return True
        if op == '+' and b[0] == '-' and same(a, y):
            return True
        if op == '*' and b[0] == '/' and same(a, y):
            return True
    return False


class ConstrainedGrammar:
    """Frames contain an operator and the full left prefix (empty until complete).

    A candidate must have at least one valid completion. This matters when all
    children at the next depth must be leaves, particularly for one input.
    Caches belong to one grammar because numerical tests depend on train X.
    """
    def __init__(self, variables, train_x, max_depth=4):
        self.variables = tuple(variables)
        self.x = train_x
        self.max_depth = max_depth
        self.tokens = OPS + ('log1p',) + self.variables + ('1', '2', 'C')
        self.blank = len(self.tokens)
        self.arity = tuple(2 if t in BINARY else int(t in UNARY) for t in self.tokens)
        self.rank = {t: i for i, t in enumerate(ORDER + self.variables + ('1', '2', 'C'))}
        self.search = self.variables + ('1', '2', 'C') + ORDER
        self.valid = lru_cache(32768)(self._valid)
        self.viable = lru_cache(65536)(self._viable)
        self.allowed = lru_cache(32768)(self._allowed)

    def _valid(self, tree):
        # Unknown coefficients are checked by the fitter, never guessed here.
        return 'C' in tree or evaluate(tree, self.x, self.variables, ()) is not None

    def key(self, tree):
        return (-len(tree), *map(self.rank.__getitem__, tree))

    def advance(self, stack, t):
        """Return None on rejection, () on termination, or the next open frames."""
        parent, left = stack[-1] if stack else (None, ())
        ancestors = tuple(op for op, _ in stack)
        outer = all(op == '+' for op in ancestors)
        if t in NUMBERS:
            if not left or outer or parent not in ('+', '*'):
                return None
            if t == 'C':
                if not any(op in UNARY for op in ancestors):
                    return None
                if sum(a.count('C') for _, a in stack) >= 4:
                    return None
            elif parent != '+':
                return None
            if left[0] == parent and split(left)[1][0] in NUMBERS:
                return None
            # Shifts in exp and scales in square can be absorbed outside.
            for op in reversed(ancestors[:-1]):
                if parent == '+' and op in ('+', '-'):
                    continue
                if parent == '*' and op in ('*', '/'):
                    continue
                if (parent, op) in (('+', 'exp'), ('*', 'square')):
                    return None
                break
            if t == '1' and ancestors[-2:] == ('log', '+'):
                return None
        # Shorter operands go on the right. Bound every unfinished right
        # branch by the size of its complete left sibling before recursing.
        minimum = 1 + (2 if t in BINARY else int(t in UNARY))
        for i in range(len(stack)-1, -1, -1):
            op, a = stack[i]
            if a and (op in ('+', '*') or (op == '-' and i and stack[i-1][0] in ('square', 'cos'))):
                if minimum > len(a):
                    return None
            minimum += 1 + len(a) + int(not a and op in BINARY)
        if t in BINARY or t in UNARY:
            if len(stack) >= self.max_depth or t in FORBID.get(parent, ()):
                return None
            if t in TRIG and TRIG.intersection(ancestors):
                return None
            if t == 'exp' and 'exp' in ancestors:
                return None
            if t == '-' and outer:  # signed outer weights already encode subtraction
                return None
            return stack + ((t, ()),)

        tree = (t,)
        while stack:
            op, a = stack[-1]
            stack = stack[:-1]
            if op in BINARY:
                if not a:
                    # The final outer-sum check below will reject a repeated
                    # term regardless of how the right operand is completed.
                    if op == '+' and stack and all(p == '+' for p, _ in stack):
                        if any(same(x, y) for _, prev in stack if prev
                               for x in terms(prev) for y in terms(tree)):
                            return None
                    return stack + ((op, tree),)
                if redundant(op, a, tree):
                    return None
                if op in ('+', '*') or (op == '-' and stack and stack[-1][0] in ('square', 'cos')):
                    if self.key(a) > self.key(tree):
                        return None
                if op == '+' and all(p == '+' for p, _ in stack):
                    if any(same(x, y) for x in terms(a) for y in terms(tree)):
                        return None
                tree = (op, *a, *tree)
            else:
                tree = (op, *tree)
            if op in ('/', 'sqrt', 'log', 'log1p', 'exp', 'square') and not self.valid(tree):
                return None
        return ()

    def _viable(self, stack):
        if not stack:
            return True
        for t in self.search:
            new = self.advance(stack, t)
            if new is not None and self.viable(new):
                return True
        return False

    def _allowed(self, stack):
        choices = []
        for t in self.tokens:
            new = self.advance(stack, t)
            choices.append(new is not None and self.viable(new))
        if not any(choices):
            raise RuntimeError(f'No valid completion for {stack}')
        return np.array(choices, dtype=bool)


def matches(skeleton, task):
    """Match the outer basis, ignoring order. A reference is optional."""
    target = task.get('reference_terms')
    if target is None:
        return None
    return sorted(' '.join(t) for t in terms(tuple(skeleton))) == sorted(target)
