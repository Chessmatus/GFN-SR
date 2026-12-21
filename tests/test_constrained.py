"""Regression tests for the separate constrained experiment."""
import numpy as np
import pytest
import torch

from symbolic_gfn.grammar import ConstrainedGrammar, weighted
from symbolic_gfn.fitting import Fitter, evaluate
from symbolic_gfn.policy import Policy


def accepts(g, expression):
    stack = ()
    tokens = expression.split()
    for i, t in enumerate(tokens):
        if not g.allowed(stack)[g.tokens.index(t)]:
            return False
        stack = g.advance(stack, t)
        if not stack:
            return i == len(tokens)-1
    return False


@pytest.fixture(scope='module')
def grammar():
    return ConstrainedGrammar(('x', 'y'), np.array([[.2, .5], [.8, .3]]))


@pytest.mark.parametrize('bad', [
    'C', '1', '* x C', '+ x C', '/ x C', '- x C', 'sin C', 'sin - x C',
    '+ x x', '* x x', 'sin - x x', '/ sin x sin x', '+ y x', '* y x',
    'square - y x', 'cos - y x', 'sin cos x', 'sin + cos x x',
    'square square x', 'square sqrt x', 'square exp x', 'square * x C',
    'sqrt sqrt x', 'sqrt square x', 'sqrt exp x',
    'log log x', 'log sqrt x', 'log sin x', 'log cos x', 'log exp x',
    'log + x 1', 'exp log x', 'exp exp x', 'exp + exp x y', 'exp + x C',
    'sin + + x C C', 'sin * * x C C', 'sin + * x C * x C',
    'sin + * x C x', 'sin * * x C * y C', 'sin + - x y y',
    'sin - + x y x', 'sin - x - x y', '/ * x y x',
    '+ square sin x square cos x', '* exp x exp y', '/ exp x exp y',
    '+ + square x y y', 'sin + x + y C',
])
def test_forbidden(grammar, bad):
    assert not accepts(grammar, bad)


@pytest.mark.parametrize('good', [
    'x', '+ x y', '* x y', 'square - x y', 'cos - x y', 'log square x',
    'log1p y', 'sin * x C', 'exp * x C', 'sin + x C', '* sin x cos x',
    'sin + * x C * y C', 'sin + x 2', 'exp x', 'sqrt x',
    '+ sin * x C sin * x C', 'sin + + x y C',
])
def test_allowed(grammar, good):
    assert accepts(grammar, good)


def test_train_domain_and_single_input_no_dead_ends():
    g = ConstrainedGrammar(('x',), np.array([[-1.], [0.], [1.]]))
    for expression in ['sqrt x', 'log x', 'log1p x', 'log square x', '/ sin x x']:
        assert not accepts(g, expression)
    assert accepts(g, 'log1p square x')
    assert not accepts(ConstrainedGrammar(('x',), np.array([[900.]])), 'exp x')
    # No pair of distinct variables at the leaves in a one-variable problem.
    small = ConstrainedGrammar(('x',), g.x, max_depth=1)
    assert all(not small.allowed(())[small.tokens.index(t)] for t in '+-*/')


def test_train_fit():
    x = np.linspace(.1, 1, 60)[:, None]
    tree = weighted(('+', 'log1p', 'x', 'x'))
    y = -2.3*np.log1p(x[:, 0])+.5*x[:, 0]
    error, c = Fitter(x, y, ('x',), 17).fit(tree)
    assert error < 1e-10
    np.testing.assert_allclose(c, [-2.3, .5], atol=1e-4)
    np.testing.assert_allclose(evaluate(tree, x, ('x',), c), y, atol=1e-5)


def test_all_reference_families_reachable():
    from pathlib import Path
    from symbolic_gfn.data import load_task
    from symbolic_gfn.grammar import matches
    files = sorted((Path(__file__).resolve().parents[1]/"code"/"tasks").glob("*.json"))
    assert len(files) == 11
    for path in files:
        task = load_task(path)
        basis = task["reference_terms"]
        expression = "+ " * (len(basis) - 1) + " ".join(basis)
        grammar = ConstrainedGrammar(task["variables"], task["splits"]["train"][0])
        assert accepts(grammar, expression), task["name"]
        assert matches(expression.split(), task)


def test_trace_reuses_exact_mask():
    torch.manual_seed(17)
    for variables in [('x',), ('x', 'y')]:
        g = ConstrainedGrammar(variables, np.array([[-.5, .2], [.3, .7]])[:, :len(variables)])
        policy = Policy(g, width=8)
        draws, trace = policy.draw(128)
        context, mask, actions, active = trace
        for i, tree in enumerate(draws):
            assert accepts(g, ' '.join(tree))
            stack = ()
            for j, t in enumerate(tree):
                np.testing.assert_array_equal(mask[i,j].numpy(), g.allowed(stack))
                stack = g.advance(stack, t)
        logits, _ = policy.logits(context)
        prob = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        assert (prob[~mask] == 0).all()
        chosen = prob.gather(-1,actions.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(policy.log_forward(trace), (chosen.log()*active).sum(1))
        policy.log_forward(trace).mean().backward()
        assert torch.isfinite(policy.head.weight.grad).all()


def test_mse_overflow_in_measurement_units():
    from symbolic_gfn.fitting import original_mse
    assert original_mse(None, 400.) is None
    assert original_mse(1e306, 400.) is None
    assert original_mse(1.5, 2.) == 6.


def test_repeated_outer_term_rejected_before_completing_its_sibling(grammar):
    # The left side already contains x. No right sibling could remove the
    # duplicate from the outer sum. It is still legal to use x inside a term.
    state = ()
    for token in '+ + square x x +'.split():
        state = grammar.advance(state, token)
    assert grammar.advance(state, 'x') is None
    assert grammar.advance(state, 'sin') is not None
    assert accepts(grammar, '+ + square x x + sin x y')
