# Graph instances

Two sets, each 100 instances per size, each with every `networkx` seed recorded
in its `meta.json` so the files can be regenerated exactly
(see [`generators/`](generators/)).

Every `.pkl` is a plain `pickle` of a **list of 100 `networkx.Graph` objects**,
labelled `0 … n-1`:

```python
import pickle
graphs = pickle.load(open("nontrivial/3_regular/shot3_n18.pkl", "rb"))
len(graphs)                      # 100
graphs[0].number_of_nodes()      # 18
```

---

## `standard/` — the broad ensemble

100 connected instances per size, **n = 10, 14, 18, 22, 26, 30, 34**.
Filtered for **connectivity only**.

| family | file prefix | degree |
|---|---|---|
| `3_regular/` | `rdr3_100_n{N}.pkl` | 3 |
| `5_regular/` | `rdr5_100_n{N}.pkl` | 5 |
| `erdos/` | `erdos03_100_n{N}.pkl` | G(n, p=0.3) |

### ⚠️ No isomorphism filter — small sizes are degenerate

The number of connected cubic graphs on n vertices (OEIS A002851) is 19 at
n = 10, 85 at n = 12 and 509 at n = 14, so 100 *distinct* 3-regular graphs are
**impossible** below n = 14. Measured in these files:

| | 100 graphs contain |
|---|---|
| 3-regular n = 10 | **17** non-isomorphic classes |
| 3-regular n = 14 | **90** non-isomorphic classes |

So any statistic computed on `standard/3_regular` at n ≤ 14 is over far fewer
effective instances than the file count implies, and its error bars are
correspondingly optimistic. From n = 18 upward this stops mattering.

### ⚠️ G(n, 0.3) is not a fixed-density family

Mean degree is 0.3(n−1), so **n and density move together** in this set:

| n | 10 | 18 | 34 |
|---|---|---|---|
| mean degree | 2.97 | 5.20 | 9.83 |
| mean edges | 14.8 | 46.8 | 167.1 |

A size trend measured on the Erdős set is therefore a size *and* density trend,
which the regular families do not confound. Keep that in mind when comparing
scaling curves across families.

---

## `nontrivial/` — the harder instances

100 instances per size, **n = 14, 16, 18, …, 30**, filtered to be

1. connected,
2. **non-isomorphic within each size**, and
3. to have a **non-trivial first decision**.

| family | mean degree at n = 14 / 22 / 30 |
|---|---|
| `3_regular/` | 3.00 / 3.00 / 3.00 |
| `5_regular/` | 5.00 / 5.00 / 5.00 |
| `erdos/` | 4.05 / 6.33 / 8.67 |

### ⚠️ Filename gotcha

**All three families use the prefix `shot3_`.** `shot3` does *not* mean
3-regular — the family is the directory name, and `meta.json["family"]`. This is
deliberate: the runners take `--graph-dir` and nothing else, so a family is
swapped by changing one path, with no edit to any script.

### What "non-trivial first decision" means

A decimation round is **trivial** when *every* live vertex is safe — that is,
every vertex lies in at least one minimum vertex cover — so any first pick is
automatically correct and the round cannot distinguish a good algorithm from a
bad one. Those instances are rejected here.

Rejection rates during generation:

| family | fraction of candidates rejected as trivial |
|---|---|
| 3-regular | 49 – 69 % |
| 5-regular | 49 – 77 % |
| Erdős p=0.3 | 12 – 26 % |

### ⚠️ This is a conditioned ensemble, not a random one

Measured fraction of safe vertices at step 0:

| ensemble | frac_safe |
|---|---|
| unfiltered cubic | **0.87** |
| `nontrivial/3_regular` | **0.64 – 0.74** |

Every success rate measured on this set is **conditioned on a hard first
decision** and would be *higher* on a uniform ensemble. Report it as
"performance on instances with a non-trivial first decision", never as
"performance on random 3-regular graphs".

Note that the regular families are heavily conditioned (half to three-quarters
of candidates discarded) while the Erdős family barely is (12–26%). The Erdős
set therefore stays much closer to its parent ensemble, and the three families
are *not* conditioned to a comparable degree — a confound when comparing across
them.

---

## Cost planning

The subspace backend's memory and runtime are set by the **number of feasible
vertex covers**, not by n. Median at n = 30:

| family | median #covers at n = 30 |
|---|---|
| 3-regular | ~456,000 |
| 5-regular | ~69,000 |
| Erdős p=0.3 | ~12,000 |

So **3-regular is the expensive family** by a wide margin, and Erdős is cheap
despite being the densest. Denser graphs have fewer valid covers, because each
extra edge is another constraint.

---

## Regenerating

```bash
cd generators
python make_shot_graphs.py      # nontrivial/3_regular
python make_family_graphs.py    # nontrivial/5_regular and nontrivial/erdos
python generate_graph_sets.py   # standard/*
```

Each writes a `meta.json` recording the base seed and every per-graph
`networkx` seed, so regeneration is exact.
