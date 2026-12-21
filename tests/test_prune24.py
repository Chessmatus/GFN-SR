"""Regression checks for the executed notebook and its readable companion files."""
import json
import math

import nbformat
import numpy as np
import pytest

from symbolic_gfn.grammar import terms, weighted
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "code"
OUT = FILES / "gfn_sr_beta24.ipynb"
from symbolic_gfn.selection import select_components as reduce_graph
from symbolic_gfn.metrics import group_key


def test_remove_one_term_keeps_test_out_of_selection():
    x = np.linspace(-1.,1.,51)[:,None]
    y = -3.2*x[:,0]**2
    task = dict(variables=['x'],yscale=1.,splits={k:(x,y) for k in ('train','validation','test')})
    error = float(np.mean((.001*x[:,0])**2))
    row = dict(skeleton='+ square x x',constants=[-3.2,.001],train_mse=error,validation_mse=error)
    result = reduce_graph(row,task,details=True)
    assert result['skeleton']=='square x'
    assert len(result['steps'][0]['trials'])==2
    assert result['path'][0][:2]==[1,True]
    task['splits']['test'] = (x,y+10.)
    other = reduce_graph(row,task,details=True)
    assert other.pop('test_mse')==pytest.approx(100.)
    assert result.pop('test_mse')==pytest.approx(0.)
    assert other==result
    assert reduce_graph(dict(row,validation_mse=None),task) is None


def test_only_outer_sums_are_unordered():
    assert group_key(dict(skeleton='+ x sin + y C'))==group_key(dict(skeleton='+ sin + y C x'))
    assert group_key(dict(skeleton='sin + y C'))!=group_key(dict(skeleton='sin + C y'))


def test_executed_archive():
    b=nbformat.read(OUT,as_version=4)
    nbformat.validate(b)
    cells={c.metadata.tags[0]:c for c in b.cells if c.cell_type=='code'}
    assert all(c.execution_count and not any(o.output_type=='error' for o in c.outputs) for c in cells.values())
    assert not any(token in OUT.read_text() for token in ('base64','WORKER_SOURCE','image/png'))
    assert all(len(line)<180 for c in cells.values() for line in c.source.splitlines())
    assert not cells['data'].metadata.get('jupyter',{}).get('source_hidden')
    assert not cells['archive'].metadata.get('jupyter',{}).get('source_hidden')
    count=shortened=skipped=0
    for n in range(1,12):
        assert '2000/2000' in ''.join(o.get('text','') for o in cells[f'train_{n:02d}'].outputs)
        outputs=cells[f'compare_{n:02d}'].outputs
        assert any('image/svg+xml' in o.get('data',{}) for o in outputs)
        assert any('После отбора' in o.get('data',{}).get('text/html','') for o in outputs)
        d=json.loads((FILES/'runs'/f'{n:02d}.json').read_text(encoding='utf-8'))
        config=d['config']
        assert (config['equation'],config['steps'],config['batch'],config['seed'])==(n,2000,250,17)
        assert (config['lr_z'],config['reward_power'],config['penalty'])==(.05,24.,0.)
        assert [h['step'] for h in d['history']]==list(range(1,2001))
        rows=d['rows']
        assert sum(r['n'] for r in rows)==d['total']==1024
        assert sum(math.exp(r['logp']) for r in rows)<=1.00001
        assert rows==sorted(rows,key=lambda r:(-r['n'],-r['logp'],r['skeleton']))
        count+=len(rows)
        for r in rows:
            a=r['after']
            assert (a is None)==(r['train_mse'] is None or r['validation_mse'] is None)
            if a is None:
                skipped+=r['n']
                continue
            keep=dict(enumerate(terms(tuple(r['skeleton'].split()))))
            before=len(keep)
            limit=r['validation_mse']*1.01
            for i,(j,ok,v,fail) in enumerate(a['path']):
                assert ok==(v is not None and v<=limit)
                assert ok or i==len(a['path'])-1
                assert fail<=len(keep)
                if ok:
                    del keep[j]
            tree=tuple(a['skeleton'].split())
            assert tuple(keep.values())==terms(tree)
            assert len(a['constants'])==weighted(tree).count('C')
            assert a['validation_mse']<=limit
            assert len(keep)==1 or not a['path'][-1][1]
            shortened+=r['n']*(len(keep)<before)
    assert (count,shortened,skipped)==(10235,9567,6)


def test_readable_inputs_match_the_archives():
    from symbolic_gfn.data import load_task, load_run
    from symbolic_gfn.fitting import mse, original_mse
    for n in range(1,12):
        task = load_task(FILES/"tasks"/f"{n:02d}.json")
        run = load_run(FILES/"runs"/f"{n:02d}.json")
        for row in run["rows"]:
            for model in (row, row["after"]):
                if not model or model["train_mse"] is None:
                    continue
                prefix = weighted(tuple(model["skeleton"].split()))
                for part, (x, y) in task["splits"].items():
                    err = mse(prefix, x, y, task["variables"], model["constants"])
                    measured = original_mse(err, task["yscale"])
                    expected = model[part + "_mse"]
                    if expected is None:
                        assert measured is None
                    else:
                        assert measured == pytest.approx(expected, rel=1e-8, abs=1e-14)
