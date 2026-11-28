"""
token_graph.py

Turns a construction (a tag string such as "det n_p rel aux_p v_intrans
aux_p v_intrans") into a plain graph: one node per token, one edge per
dependency relation (head -> dependent). The parse comes from
dependency_distance_from_tokens.py, so the edges are exactly the ones the
other metrics use. There are no edge labels and no syntactic categories
beyond the tag that names each node.

The graph is a rooted tree (the main verb is the root), so it always has
n nodes and n - 1 edges. Graph measures that depend only on the edge set,
not on token order, give the same value for the declarative and for its
question: moving the auxiliary changes positions, not the edges.

Usage
-----
    python3 token_graph.py "det n_p rel aux_p v_intrans aux_p v_intrans"
    python3 token_graph.py --dot "<tag string>"      # Graphviz DOT output

    # from Python:
    from token_graph import build_graph
    g = build_graph("det n_p aux_p v_intrans")
    g["nodes"]   # [(0, 'det'), (1, 'n_p'), (2, 'aux_p'), (3, 'v_intrans')]
    g["edges"]   # [(1, 0), (3, 1), (3, 2)]   (head, dependent)
    g["root"]    # 3
"""

import os
import sys

# the parser lives one folder up, in complexity_accuracy_correlation/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dependency_distance_from_tokens import (  # noqa: E402
    GrammarError,
    build_head_map,
    extract_declarative_tags,
    parse_sentence,
)


def build_graph(token_string):
    """Return {"nodes": [(id, tag)], "edges": [(head, dep)], "root": id,
    "children": {id: [dep, ...]}} for the declarative half of
    `token_string`."""
    tags = extract_declarative_tags(token_string)
    heads = build_head_map(*parse_sentence(tags))
    nodes = list(enumerate(tags))
    edges = sorted((h, d) for d, h in heads.items() if h is not None)
    root = next(d for d, h in heads.items() if h is None)
    children = {i: [] for i, _ in nodes}
    for h, d in edges:
        children[h].append(d)
    return dict(nodes=nodes, edges=edges, root=root, children=children)


def to_networkx(graph, directed=True):
    """Same graph as a networkx (Di)Graph; needs networkx installed."""
    import networkx as nx

    g = nx.DiGraph() if directed else nx.Graph()
    for i, tag in graph["nodes"]:
        g.add_node(i, tag=tag)
    g.add_edges_from(graph["edges"])
    return g


def to_dot(graph):
    lines = ["digraph construction {", "  rankdir=TB;"]
    for i, tag in graph["nodes"]:
        lines.append(f'  {i} [label="{i}:{tag}"];')
    for h, d in graph["edges"]:
        lines.append(f"  {h} -> {d};")
    lines.append("}")
    return "\n".join(lines)


def to_text_tree(graph):
    tags = dict(graph["nodes"])
    out = []

    def walk(node, prefix, is_last, is_root):
        connector = "" if is_root else ("└─ " if is_last else "├─ ")
        out.append(f"{prefix}{connector}{node}:{tags[node]}")
        kids = graph["children"][node]
        child_prefix = prefix if is_root else prefix + ("   " if is_last else "│  ")
        for k, c in enumerate(kids):
            walk(c, child_prefix, k == len(kids) - 1, False)

    walk(graph["root"], "", True, True)
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    dot = "--dot" in args
    args = [a for a in args if a != "--dot"]
    token_string = " ".join(args) if args else sys.stdin.read()
    if not token_string.strip():
        print("usage: python3 token_graph.py [--dot] '<tag string>'", file=sys.stderr)
        sys.exit(1)
    try:
        graph = build_graph(token_string)
    except GrammarError as e:
        print(f"Could not parse this tag string: {e}", file=sys.stderr)
        sys.exit(1)

    if dot:
        print(to_dot(graph))
        return
    print(f"nodes ({len(graph['nodes'])}): " + " ".join(f"{i}:{t}" for i, t in graph["nodes"]))
    print(f"edges ({len(graph['edges'])}, head->dep): " + " ".join(f"{h}->{d}" for h, d in graph["edges"]))
    print()
    print(to_text_tree(graph))


if __name__ == "__main__":
    main()
