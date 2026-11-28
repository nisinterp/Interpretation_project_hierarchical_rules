"""
visualize_trees.py

Draws a construction's dependency graph (token_graph.py) as a tree picture.

Layouts
-------
    linear (default)  x = token position in the declarative, y = depth below
                      the main verb. Shows both the graph and the word order,
                      so long edges (large dependency distance) are visible.
    tree              tidy top-down tree: children are spread under their
                      head, word order is ignored. This is the "pure graph"
                      view the measures in METRICS.md see.

Nodes are coloured by word class (verb / noun / function word); every node is
also labelled with its position and tag. With --metrics the graph measures
of graph_complexity_from_tokens.py are printed under the picture.

Usage
-----
    # one construction
    python visualize_trees.py "det n_p rel aux_p v_intrans aux_p v_intrans" -o tree.png
    python visualize_trees.py --layout tree --metrics "<type string>" -o tree.svg

    # every distinct type in a CSV with a "type" column (results files,
    # *_per_type_metrics.csv, ...): one image per type + index.csv
    python visualize_trees.py --csv ../data/allseeds_new/results_allseeds_new_per_type.csv \\
        --outdir trees/allseeds_new [--limit 20] [--layout tree] [--metrics] [--format png]

Needs matplotlib (e.g. ~/miniforge3/envs/hiergenv/bin/python).
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from graph_complexity_from_tokens import graph_metrics  # noqa: E402
from token_graph import build_graph  # noqa: E402

# word-class colours (validated categorical slots 1-3); tags are always
# written next to the node, so colour is never the only cue
CLASS_COLOR = {"verb": "#257de0", "noun": "#f47230", "function": "#00b894"}
INK, INK_2, EDGE = "#1f1f1f", "#6b6b6b", "#9c9c9c"


def word_class(tag):
    if tag.startswith("v_"):
        return "verb"
    if tag.startswith("n_"):
        return "noun"
    return "function"


def _depths(g):
    depth, stack = {g["root"]: 0}, [g["root"]]
    while stack:
        u = stack.pop()
        for c in g["children"][u]:
            depth[c] = depth[u] + 1
            stack.append(c)
    return depth


def layout_linear(g):
    depth = _depths(g)
    return {i: (float(i), -float(depth[i])) for i, _ in g["nodes"]}


def layout_tree(g):
    """Leaves get consecutive x slots (children kept in sentence order, which
    only fixes left/right placement); a head sits above its children's mean."""
    depth = _depths(g)
    x, nxt = {}, [0.0]

    def place(u):
        kids = g["children"][u]
        if not kids:
            x[u] = nxt[0]
            nxt[0] += 1.0
        else:
            for c in kids:
                place(c)
            x[u] = sum(x[c] for c in kids) / len(kids)

    place(g["root"])
    return {i: (x[i], -float(depth[i])) for i, _ in g["nodes"]}


def draw(token_string, out_path, layout="linear", show_metrics=False, title=None):
    g = build_graph(token_string)
    pos = (layout_tree if layout == "tree" else layout_linear)(g)
    tags = dict(g["nodes"])
    n = len(tags)
    height = -min(y for _, y in pos.values())
    width_units = max(x for x, _ in pos.values()) + 1

    fig_w = max(4.0, 0.62 * width_units + 1.2)
    fig_h = 1.0 * (height + 1) + 1.6 + (0.55 if show_metrics else 0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    for h, d in g["edges"]:
        (x1, y1), (x2, y2) = pos[h], pos[d]
        ax.plot([x1, x2], [y1, y2], color=EDGE, lw=1.4, zorder=1, solid_capstyle="round")

    for i, tag in tags.items():
        x, y = pos[i]
        is_root = i == g["root"]
        ax.scatter([x], [y], s=150 if is_root else 110, color=CLASS_COLOR[word_class(tag)],
                   edgecolor=INK if is_root else "white", linewidth=1.6 if is_root else 2.0,
                   zorder=3)
        # white box so edges passing below the node never run through the text
        ax.annotate(f"{tag}", (x, y), xytext=(0, -12), textcoords="offset points",
                    ha="center", va="top", fontsize=8.5, color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
        ax.annotate(f"{i}", (x, y), xytext=(-8, 7), textcoords="offset points",
                    ha="right", va="bottom", fontsize=7, color=INK_2, zorder=4)

    if layout == "linear":
        ax.set_ylabel("depth", color=INK_2, fontsize=8)
        ax.set_yticks([-d for d in range(int(height) + 1)])
        ax.set_yticklabels([str(d) for d in range(int(height) + 1)], fontsize=7, color=INK_2)
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(EDGE)
        ax.tick_params(axis="y", color=EDGE, length=3)
    else:
        ax.axis("off")

    ax.set_xlim(-0.7, width_units - 0.3)
    ax.set_ylim(-height - 0.65, 0.45)

    legend = [Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor=c,
                     markeredgecolor="white", label=k) for k, c in CLASS_COLOR.items()]
    legend.append(Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="white",
                         markeredgecolor=INK, label="root (main verb)"))
    # legend on its own row under the title, so a long title cannot overlap it
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.3 / fig_h),
               ncol=4, frameon=False, fontsize=7.5, labelcolor=INK,
               handletextpad=0.2, columnspacing=1.0)

    decl = " ".join(tags[i] for i in range(n))
    fig.text(0.01, 0.985, title or decl, ha="left", va="top", fontsize=9, color=INK,
             wrap=True)

    if show_metrics:
        m = graph_metrics(token_string)
        txt = "   ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in m.items())
        fig.text(0.01, 0.01, txt, ha="left", va="bottom", fontsize=6.5, color=INK_2, wrap=True)

    top = 1 - 0.85 / fig_h
    bottom = (0.65 if show_metrics else 0.15) / fig_h
    fig.subplots_adjust(left=(0.6 if layout == "linear" else 0.1) / fig_w, right=0.99, top=top, bottom=bottom)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="*", help="tag string (declarative, or a full 'type' field)")
    ap.add_argument("-o", "--out", default="tree.png", help="output file for a single tag string")
    ap.add_argument("--csv", help="CSV with a 'type' column: draw every distinct type")
    ap.add_argument("--outdir", default="trees", help="output folder for --csv")
    ap.add_argument("--limit", type=int, help="draw at most this many types (--csv)")
    ap.add_argument("--format", default="png", choices=["png", "svg", "pdf"])
    ap.add_argument("--layout", default="linear", choices=["linear", "tree"])
    ap.add_argument("--metrics", action="store_true", help="print graph measures under the tree")
    a = ap.parse_args()

    if a.csv:
        types = []
        with open(a.csv, newline="") as f:
            for r in csv.DictReader(f):
                t = r["type"].strip()
                if t not in types:
                    types.append(t)
        if a.limit:
            types = types[: a.limit]
        os.makedirs(a.outdir, exist_ok=True)
        with open(os.path.join(a.outdir, "index.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "type"])
            for k, t in enumerate(types):
                name = f"type_{k:04d}.{a.format}"
                draw(t, os.path.join(a.outdir, name), a.layout, a.metrics)
                w.writerow([name, t])
        print(f"wrote {len(types)} trees + index.csv to {a.outdir}")
        return

    token_string = " ".join(a.tags).strip()
    if not token_string:
        ap.error("give a tag string or --csv")
    draw(token_string, a.out, a.layout, a.metrics)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
