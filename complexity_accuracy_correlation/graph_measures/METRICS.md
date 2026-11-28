# Graph-complexity measures

This folder measures how complex a construction is purely as a graph, with no
syntactic categories, and correlates that with per-type accuracy. The
evaluation pipeline is the same one used for the syntactic metrics
(`../correlate_allseeds.py`); only the metric set is different.

## From a construction to a graph

A construction is the `type` tag string, e.g.

    det n_p rel aux_p v_intrans aux_p v_intrans quest aux_p det n_p rel aux_p v_intrans v_intrans

`token_graph.py` keeps the declarative half (before `quest`), parses it with
the grammar in `../dependency_distance_from_tokens.py` and builds:

- **nodes**: one per token (7 above)
- **edges**: one per dependency, head → dependent, with no label
- **root**: the main verb

The resulting graph is always a rooted tree: connected, acyclic, with n nodes
and n − 1 edges. All the measures below use only the shape of this tree. They
ignore tags, dependency labels and token order. Two consequences follow:

- The question and its declarative have the same graph. Fronting the
  auxiliary changes token positions, not edges, so the measures are the same
  whichever half is used.
- Unlike the average dependency distance, these measures cannot see how far
  apart two linked tokens are in the string.

Because every graph is a tree, measures based on cycles or density (cyclomatic
number, edge density, edges/nodes) are fixed by the sentence length and are
left out.

The worked example in the table is the tree for
`det n_p rel aux_p v_intrans aux_p v_intrans`:

```
6:v_intrans              (root)
├─ 1:n_p
│  ├─ 0:det
│  └─ 4:v_intrans        (subject relative clause)
│     ├─ 2:rel
│     └─ 3:aux_p
└─ 5:aux_p
```

## Measures

Notation: n is the number of nodes; depth(v) is the number of edges from the
root to v; d(u, v) is the number of edges on the path between u and v when
edge direction is ignored; out(v) is the number of dependents of v.

| Measure | Definition | Example | Range in `question.test` | Range in longer-PP |
|---|---|---|---|---|
| `sentence_length` | n, the number of nodes (tokens). Used as the **control**: each measure's xlsx sheet compares it with this one | 7 | 7–14 | 7–20 |
| `height` | max over v of depth(v): the depth of the deepest token below the main verb | 3 | 3–4 | 3–7 |
| `mean_depth` | (1/n) · Σ depth(v): the average depth of a token, root included | 1.714 | 1.67–2.14 | 1.67–3.89 |
| `n_leaves` | number of nodes with no dependents | 4 | 4–8 | 4–12 |
| `leaf_ratio` | n_leaves / n. A high value means a flat, bushy tree; a low value means long chains | 0.571 | 0.55–0.58 | 0.55–0.63 |
| `max_out_degree` | max over v of out(v): the most dependents any one head has | 2 | 2–3 | 2–3 |
| `mean_out_degree_internal` | average of out(v) over nodes with at least one dependent (the branching factor of the heads). Averaged over all nodes it would be (n−1)/n, so that version is not reported | 2.0 | 2–2.2 | 2–2.5 |
| `out_degree_entropy` | Shannon entropy, in bits, of the distribution of out(v) over all nodes. It measures how varied the branching is | 0.985 | 0.99–1.69 | 0.99–1.69 |
| `diameter` | max over u, v of d(u, v): the longest path between any two tokens | 4 | 4–7 | 4–9 |
| `mean_shortest_path` | average of d(u, v) over all n(n−1)/2 unordered pairs: how far apart two tokens are in the tree, on average | 2.190 | 2.19–3.30 | 2.19–4.02 |
| `wiener_index` | Σ d(u, v) over all unordered pairs, a classic topological index. It grows roughly with n² · mean_shortest_path | 46 | 46–300 | 46–763 |
| `n_distinct_subtree_shapes` | number of different unlabeled shapes among the n subtrees (one rooted at each node). Shapes are compared with the AHU canonical encoding, where children are unordered. It counts how many kinds of building block the tree uses, so repeated structure (a PP chain) adds few new shapes | 4 | 4–7 | 4–9 |
| `strahler_number` | Horton–Strahler number. A leaf has 1. An internal node takes the largest value among its children, plus 1 if at least two children share that largest value. It measures how deep the *balanced* branching goes; a long chain of single branches keeps it low | 2 | 2–3 | 2–3 |

The definitions are implemented in `graph_complexity_from_tokens.py`. On all
892 types in the two datasets, `wiener_index`, `diameter`, `height` and
`n_leaves` were checked against networkx and match it exactly.

## Data and evaluation

Inputs are the two files from jacoblvovski/jail_lexicon_attitude_study. The
copies in `../data/` are byte-identical to those on GitHub.

| Run (prefix) | Input | Test set | Seeds | Types |
|---|---|---|---|---|
| `graph_allseeds_new` | `results_allseeds_new_per_type.csv` | `question.test` | 36 | 56 |
| `graph_allseeds_longer_pp` | `results_new_allseeds_longer_pp_per_type.csv` | `question_extended_pp_d3.test` | 36 | 836 |

The pipeline is the same as for the syntactic metrics:

- For each seed, correlate each measure with per-type accuracy across
  constructions. Each construction is one point, unweighted by `n`.
- Report Pearson r and Spearman ρ, each with a two-sided p-value.
- Leave a correlation blank when a measure takes a single value within a test
  set.

Output in `results/` for each prefix:

| File | Content |
|---|---|
| `<prefix>_per_type_metrics.csv` | one row per (seed, type): `n`, `acc` and every measure |
| `<prefix>_correlations.csv` | one row per (seed, measure): `n_types`, `n_distinct_metric_values`, `mean_acc`, `pearson_r`, `pearson_p`, `spearman_rho`, `spearman_p` |
| `<prefix>_correlations.xlsx` | sheet `correlations` (same as the CSV), plus one sheet per measure listing, for each seed, its r / ρ, the r / ρ of `sentence_length`, and `diff = r(sentence_length) − r(measure)` |

## Results (median over the 36 seeds)

| Measure | `question.test`: median r | p < .05 | longer-PP: median r | p < .05 |
|---|---|---|---|---|
| sentence_length | −0.08 | 2/36 | −0.08 | 22/36 |
| height | −0.08 | 9/36 | **−0.25** | 33/36 |
| mean_depth | −0.10 | 5/36 | **−0.27** | 34/36 |
| n_leaves | −0.06 | 1/36 | −0.10 | 26/36 |
| leaf_ratio | −0.03 | 0/36 | −0.19 | 33/36 |
| max_out_degree | −0.04 | 2/36 | −0.05 | 0/36 |
| mean_out_degree_internal | −0.04 | 0/36 | −0.19 | 31/36 |
| out_degree_entropy | −0.08 | 4/36 | +0.06 | 15/36 |
| diameter | −0.09 | 3/36 | +0.10 | 29/36 |
| mean_shortest_path | −0.04 | 2/36 | +0.12 | 31/36 |
| wiener_index | −0.08 | 2/36 | −0.02 | 6/36 |
| n_distinct_subtree_shapes | −0.10 | 5/36 | −0.03 | 13/36 |
| strahler_number | −0.04 | 0/36 | **+0.25** | 34/36 |

For reference, the average dependency distance on the same files has median
r = −0.38 on `question.test` and −0.27 on longer-PP
(`../results/allseeds_*_correlations.csv`).

- **`question.test`.** No graph measure correlates consistently. With 56
  types, most measures take only 2–6 distinct values. Individual seeds still
  vary widely (e.g. `height` ranges from −0.60 to +0.35).
- **Longer-PP.** The depth measures are the most consistent: `height` and
  `mean_depth` have median r ≈ −0.25 and are negative for almost every seed.
  Deeper trees, meaning longer PP chains, have lower accuracy, beyond what
  sentence length alone explains (median r = −0.08).
- **The positive `strahler_number` correlation is largely the depth effect
  seen from the other side.** In this test set, the 560 types with Strahler
  number 3 have a mean height of 4.5, against 6.2 for the 276 types with
  Strahler number 2. Across types, height and Strahler number correlate at
  r = −0.72, and across the 36 seeds the per-seed r(height) and
  r(strahler_number) correlate at −0.92.

### Caveats

- With 836 types per seed, even r ≈ 0.07 gives p < .05. The types also share
  structure, so they are not independent. Read the p-value counts as a rough
  consistency check, not as a test.
- Several measures are strongly correlated with each other, and with
  `sentence_length` (e.g. `wiener_index`, `n_leaves`). The xlsx `diff`
  columns show how much each one adds over length alone.

## Files

| File | What it does |
|---|---|
| `token_graph.py` | Tag string → graph (nodes, head → dependent edges, root). Can print a text tree, Graphviz DOT (`--dot`), or a networkx graph via `to_networkx()` |
| `graph_complexity_from_tokens.py` | The measures above, for one tag string (CLI) or via `graph_metrics()` |
| `correlate_graph_measures.py` | Runs the evaluation pipeline with the graph measures |
| `visualize_trees.py` | Draws trees as PNG, SVG or PDF, for one tag string or for every type in a CSV (`--csv`, `--outdir`, `--limit`). Two layouts: `linear` (x = token position, y = depth) and `tree` (top-down tree, word order ignored). `--metrics` prints the measures under the picture |
| `results/` | Outputs of the two runs |

## Reproduce

```bash
cd complexity_accuracy_correlation/graph_measures
python3 correlate_graph_measures.py ../data/allseeds_new/results_allseeds_new_per_type.csv results graph_allseeds_new
python3 correlate_graph_measures.py ../data/allseeds_longer_pp/results_new_allseeds_longer_pp_per_type.csv results graph_allseeds_longer_pp

# trees (needs matplotlib, e.g. the hiergenv conda env)
~/miniforge3/envs/hiergenv/bin/python visualize_trees.py --csv ../data/allseeds_new/results_allseeds_new_per_type.csv --outdir trees/allseeds_new
~/miniforge3/envs/hiergenv/bin/python visualize_trees.py --layout tree --metrics "det n_p rel aux_p v_intrans aux_p v_intrans" -o tree.png
```

The correlation scripts use only the standard library plus openpyxl.
