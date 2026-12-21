"""Static expression trees for notebooks. No browser scripts or graph libraries."""
from dataclasses import dataclass
from html import escape

from .grammar import BINARY, UNARY, weighted
from .metrics import group_key, summarize


@dataclass
class _Node:
    label: str
    token: str
    term: int | None
    children: list
    x: float = 0

    @property
    def half(self):
        return max(15, 5 + len(self.label) * 4.5)


def _tree(row, expanded):
    """Number only outer terms, in the same order used by the deletion algorithm."""
    raw = tuple(row["skeleton"].split())
    tokens = iter(weighted(raw) if expanded else raw)
    params = iter(row["constants"])
    term_id = 0

    def parse(term=None):
        nonlocal term_id
        token = next(tokens)
        if term is None and token != "+":
            term = term_id
            term_id += 1
        arity = 2 if token in BINARY else int(token in UNARY)
        label = {"square": "u²", "sqrt": "√", "*": "×", "/": "÷", "-": "−"}.get(token, token)
        if token == "C" and expanded:
            label = f"{next(params):.4g}"
        return _Node(label, token, term, [parse(term) for _ in range(arity)])

    root = parse()
    if next(tokens, None) is not None or (expanded and next(params, None) is not None):
        raise ValueError("Malformed prefix or unused coefficients")
    return root


def _layout(node):
    """Pack sibling subtrees by their actual left/right extents at each depth."""
    profiles = [_layout(c) for c in node.children]
    edges = [(-node.half, node.half)]
    if not profiles:
        return edges
    if len(profiles) == 1:
        return edges + profiles[0]
    left, right = profiles
    offset = max(r - l + 9 for (_, r), (l, _) in zip(left, right)) / 2
    node.children[0].x, node.children[1].x = -offset, offset
    for level in range(max(len(left), len(right))):
        spans = [(p[level][0] + c.x, p[level][1] + c.x)
                 for p, c in zip(profiles, node.children) if level < len(p)]
        edges.append((min(a for a, _ in spans), max(b for _, b in spans)))
    return edges


def tree_svg(row, expanded=True, removed=()):
    """Render a tree. 'removed' contains original zero-based term positions."""
    root = _tree(row, expanded)
    profile = _layout(root)
    x0 = 7 - min(a for a, _ in profile)
    width = x0 + max(b for _, b in profile) + 7
    height = (len(profile) - 1) * 48 + 42
    edges, nodes = [], []
    removed = set(removed)

    def visit(node, x, y):
        gone = node.term in removed
        if gone:
            fill, ink, border = "#fff0eb", "#a63521", "#da7961"
        elif node.term is None:
            fill, ink, border = "#213e59", "#ffffff", "#213e59"
        elif node.children:
            fill, ink, border = "#dcf4ef", "#075c52", "#81bcb2"
        elif node.token == "C":
            fill, ink, border = "#fff1cf", "#855411", "#ddbc73"
        else:
            fill, ink, border = "#edf3fb", "#1a4166", "#a5bfd8"
        for child in node.children:
            dx = child.x
            color = "#c96750" if child.term in removed else "#829bb0"
            dash = ' stroke-dasharray="4 3"' if child.term in removed else ""
            edges.append(f'<path d="M{x:g} {y+12} L{x+dx:g} {y+36}" stroke="{color}"'
                         f' stroke-width="1.6" fill="none"{dash}/>')
            visit(child, x+dx, y+48)
        dash = ' stroke-dasharray="4 2"' if gone else ""
        title = node.token if node.term is None else f"Слагаемое {node.term + 1} · {node.token}"
        if gone:
            title += " · удалено"
        nodes.append(
            f'<g><title>{escape(title)}</title>'
            f'<rect x="{x-node.half:g}" y="{y-13}" width="{2*node.half:g}" height="26" '
            f'rx="8" fill="{fill}" stroke="{border}"{dash}/>'
            f'<text x="{x:g}" y="{y+4.5:g}" text-anchor="middle" fill="{ink}" '
            f'font-family="Arial, sans-serif" font-size="14" font-weight="600">{escape(node.label)}</text></g>'
        )

    visit(root, x0, 21)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(row["skeleton"])}" '
            f'viewBox="0 0 {width:g} {height}" width="{width:g}" height="{height}" '
            f'style="display:block;margin:auto;max-width:100%;height:auto;min-width:{width*.85:g}px">'
            + "".join(edges+nodes) + "</svg>")


def popular_pairs(task, run, show=5, show_after=3):
    """Union of raw leaders and one original representative per popular final group."""
    if show < 1 or show_after < 1:
        raise ValueError("Expected positive numbers of trees and groups")
    rows = run["rows"]
    stats = summarize(task, run)
    top = rows[0]
    limit = max(show, top["ties"] if top["n"] > 1 else 0)
    groups = stats["groups"]
    leaders = groups.most_common(show_after)
    final = {}
    ranks = {}
    for i, (key, count) in enumerate(leaders, 1):
        final[stats["example"][key]["skeleton"]] = ranks.setdefault(count, i)
    # Put the two leaders first. Do not redraw a pair already shown in either list.
    selected = [top] + [stats["example"][k] for k, _ in leaders[:1]]
    selected += rows[1:limit] + [stats["example"][k] for k, _ in leaders[1:]]
    indices = {r["skeleton"]: i for i, r in enumerate(rows, 1)}
    seen = set()
    for row in selected:
        key = row["skeleton"]
        if key in seen:
            continue
        seen.add(key)
        count = groups[group_key(row["after"])] if row["after"] else None
        yield dict(row, index=indices[key]), count, final.get(key)
