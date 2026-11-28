"""
correlate_graph_measures.py

Per-seed correlation of graph-complexity measures with per-type accuracy.
Same evaluation pipeline as ../correlate_allseeds.py (same input layout,
output files, statistics and xlsx layout); only the metric set changes, to
the graph measures of graph_complexity_from_tokens.py (see METRICS.md).

Input: a combined results file, layout checkpoint,type,acc,n
(e.g. results_allseeds_new_per_type.csv from
jacoblvovski/jail_lexicon_attitude_study).

Output (in <out_dir>)
------
    <prefix>_per_type_metrics.csv   one row per (seed, type): n, acc, measures
    <prefix>_correlations.csv       one row per (seed, measure): Pearson r and
                                    Spearman rho with two-sided p-values,
                                    unweighted (one point per construction)
    <prefix>_correlations.xlsx      sheet "correlations" (= the CSV) plus one
                                    sheet per measure comparing it, per seed,
                                    with the sentence_length control

Usage
-----
    python3 correlate_graph_measures.py <results_csv> [out_dir] [prefix]

    # the two runs in results/:
    python3 correlate_graph_measures.py ../data/allseeds_new/results_allseeds_new_per_type.csv results graph_allseeds_new
    python3 correlate_graph_measures.py ../data/allseeds_longer_pp/results_new_allseeds_longer_pp_per_type.csv results graph_allseeds_longer_pp

Needs openpyxl for the xlsx file.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from correlate_allseeds import run  # noqa: E402
from graph_complexity_from_tokens import METRICS, graph_metrics  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    in_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "results"
    prefix = sys.argv[3] if len(sys.argv) > 3 else "graph"
    run(in_path, out_dir, prefix, metrics=METRICS, compute=graph_metrics,
        control="sentence_length")


if __name__ == "__main__":
    main()
