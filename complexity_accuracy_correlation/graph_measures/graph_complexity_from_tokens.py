"""
graph_complexity_from_tokens.py

Graph-complexity measures of a construction's dependency graph (built by
token_graph.py: one node per token, one edge per head -> dependent relation,
rooted at the main verb). The measures use only the graph's shape: no
dependency labels, no tags, no token order. METRICS.md (same folder) defines
each one.

Usage
-----
    python3 graph_complexity_from_tokens.py "det n_p rel aux_p v_intrans aux_p v_intrans"

    from graph_complexity_from_tokens import METRICS, graph_metrics
    graph_metrics("<type string>")   # -> {metric: value}
"""

import math
import os
import sys
from collections import Counter, deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from token_graph import build_graph  # noqa: E402

# sentence_length stays first: it is the control the xlsx sheets compare with
METRICS = [
    "sentence_length",
    "height",
    "mean_depth",
    "n_leaves",
    "leaf_ratio",
    "max_out_degree",
    "mean_out_degree_internal",
    "out_degree_entropy",
    "diameter",
    "mean_shortest_path",
    "wiener_index",
    "n_distinct_subtree_shapes",
    "strahler_number",
]


def _depths(children, root):
    depth = {root: 0}
    q = deque([root])
    while q:
        u = q.popleft()
        for c in children[u]:
            depth[c] = depth[u] + 1
            q.append(c)
    return depth


def _undirected_distances(nodes, edges):
    adj = {i: [] for i in nodes}
    for h, d in edges:
        adj[h].append(d)
        adj[d].append(h)
    dist = {}
    for s in nodes:
        seen = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen[v] = seen[u] + 1
                    q.append(v)
        dist[s] = seen
    return dist


def _subtree_shapes(children, root):
    """Canonical string of every node's unlabeled rooted subtree
    (AHU encoding: children's codes sorted, so child order is ignored)."""
    code = {}

    def enc(u):
        code[u] = "(" + "".join(sorted(enc(c) for c in children[u])) + ")"
        return code[u]

    enc(root)
    return code


def _strahler(children, u):
    if not children[u]:
        return 1
    ks = sorted((_strahler(children, c) for c in children[u]), reverse=True)
    # standard Horton-Strahler: the top value, +1 if at least two children tie it
    return ks[0] + 1 if len(ks) > 1 and ks[0] == ks[1] else ks[0]


def graph_metrics(token_string):
    g = build_graph(token_string)
    nodes = [i for i, _ in g["nodes"]]
    children, root = g["children"], g["root"]
    n = len(nodes)

    depth = _depths(children, root)
    out_deg = [len(children[i]) for i in nodes]
    internal = [d for d in out_deg if d > 0]
    leaves = n - len(internal)

    deg_counts = Counter(out_deg)
    entropy = -sum((c / n) * math.log2(c / n) for c in deg_counts.values())

    dist = _undirected_distances(nodes, g["edges"])
    pair_d = [dist[a][b] for i, a in enumerate(nodes) for b in nodes[i + 1:]]
    wiener = sum(pair_d)

    return {
        "sentence_length": n,
        "height": max(depth.values()),
        "mean_depth": sum(depth.values()) / n,
        "n_leaves": leaves,
        "leaf_ratio": leaves / n,
        "max_out_degree": max(out_deg),
        "mean_out_degree_internal": sum(internal) / len(internal),
        "out_degree_entropy": entropy + 0.0,  # avoid -0.0
        "diameter": max(pair_d) if pair_d else 0,
        "mean_shortest_path": wiener / len(pair_d) if pair_d else 0.0,
        "wiener_index": wiener,
        "n_distinct_subtree_shapes": len(set(_subtree_shapes(children, root).values())),
        "strahler_number": _strahler(children, root),
    }


def main():
    token_string = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
    if not token_string.strip():
        print("usage: python3 graph_complexity_from_tokens.py '<tag string>'", file=sys.stderr)
        sys.exit(1)
    for k, v in graph_metrics(token_string).items():
        print(f"{k:<28} {v:.4f}" if isinstance(v, float) else f"{k:<28} {v}")


if __name__ == "__main__":
    main()
