"""Checks on the actual paired diagrams saved for all tasks."""
from collections import Counter
import re
from xml.etree import ElementTree

import nbformat

from symbolic_gfn.data import load_task, load_run
from symbolic_gfn.metrics import group_key, parts
from symbolic_gfn.report import tree_gallery
from symbolic_gfn.trees import popular_pairs, tree_svg
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "code"
OUT = FILES / "gfn_sr_beta24.ipynb"


def test_saved_pairs_show_popular_trees_and_groups():
    notebook = nbformat.read(OUT, as_version=4)
    cells = {c.metadata.tags[0]: c for c in notebook.cells if c.cell_type == "code"}
    for n in range(1, 12):
        task = load_task(FILES/"tasks"/f"{n:02d}.json")
        run = load_run(FILES/"runs"/f"{n:02d}.json")
        html = cells[f"trees_{n:02d}"].outputs[0].data["text/html"]
        assert html == tree_gallery(task, run)
        pairs = list(popular_pairs(task, run))
        rows = run["rows"]
        groups = Counter()
        for row in rows:
            if row["after"]:
                groups[group_key(row["after"])] += row["n"]
        shown = {r["skeleton"] for r, _, _ in pairs}
        assert len(pairs) == len(shown) == html.count("<details")
        assert shown.issuperset(r["skeleton"] for r in rows[:5])
        assert all(r["skeleton"] in shown for r in rows if r["rank"] == 1 and r["n"] > 1)
        shown_groups = {group_key(r["after"]) for r, _, _ in pairs if r["after"]}
        assert shown_groups.issuperset(key for key, _ in groups.most_common(3))
        for (r, count, pos), card in zip(pairs, re.findall(r"<details.*?</details>", html), strict=True):
            assert f"{r['n']}/{run['total']}" in card
            if pos == 1:
                assert card.startswith("<details open")
            after = r["after"]
            if not after:
                assert "Отбор пропущен" in card and card.count("<svg") == 1
                continue
            assert count == groups[group_key(after)] and f"Группа {count}/{run['total']}" in card
            before_svg, after_svg = re.findall("<svg.*?</svg>", card)
            assert ElementTree.fromstring(before_svg).get("aria-label") == r["skeleton"]
            assert ElementTree.fromstring(after_svg).get("aria-label") == after["skeleton"]
            removed = {i for i, accepted, _, _ in after["path"] if accepted}
            assert tuple(t for i, t in enumerate(parts(r)) if i not in removed) == parts(after)
            assert before_svg.count("· удалено") == sum(len(parts(r)[i]) for i in removed)
            assert "· удалено" not in after_svg


def test_nested_sum_and_expanded_constants():
    row = dict(skeleton="+ sin + z C square z", constants=[.5, 1., 2.])
    for expanded, expected in [(False, 7), (True, 11)]:
        svg = tree_svg(row, expanded=expanded, removed=[0])
        root = ElementTree.fromstring(svg)
        assert len(root.findall("{*}g")) == expected
        assert svg.count("· удалено") == (6 if expanded else 4)
        assert (">0.5</text>" in svg) == expanded
        boxes = {}
        for rect in root.findall(".//{*}rect"):
            x, y = float(rect.get("x")), float(rect.get("y"))
            boxes.setdefault(y, []).append((x, x + float(rect.get("width"))))
        for band in boxes.values():
            band.sort()
            assert all(a[1] < b[0] for a, b in zip(band, band[1:]))
