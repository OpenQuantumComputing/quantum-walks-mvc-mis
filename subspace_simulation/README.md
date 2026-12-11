# Subspace simulation

Exact simulation of the continuous-time quantum walk restricted to the
**feasible vertex covers** of the graph. `numpy`, `scipy.sparse` and
`networkx` only — no Qiskit.

This is the engine behind the large-scale results. The Qiskit implementation
in `src/quantum_greedy_mvc/` is the reference definition; this is the same
algorithm in a representation that reaches **n ≈ 30** instead of **n ≈ 20**.

## Why it is exact, and why it is fast

The mixer is neighbour-controlled: a vertex may only flip out of the cover when
all of its neighbours are in the cover. So the walk can never leave the set of
valid covers, and all amplitude outside that set is permanently zero. Carrying
it is waste.

| n | feasible covers | 2ⁿ | saving |
|---|---|---|---|
| 14 | 399 | 16,384 | 41× |
| 18 | 2,459 | 262,144 | 107× |
| 22 | 13,992 | 4,194,304 | 300× |
| 26 | 72,111 | 67,108,864 | 931× |
| 30 | ~456,000 (median) | 1,073,741,824 | ~2400× |

A change of basis, not an approximation.

## Usage

```python
import numpy as np, networkx as nx
from ctqw_subspace import qpg_ldf_subspace, qeg_ldf_subspace

G = nx.random_regular_graph(3, 18, seed=0)
T = 10 * np.pi / 16             # the walk time -- pass it explicitly

qpg_ldf_subspace(G, p=8, t=T)                       # scalar
qeg_ldf_subspace(G, t=T, p=8)                       # scalar, or a per-vertex dict
qeg_ldf_subspace(G, t={v: T for v in G}, p=8)
```

`t` is the **walk time**. Earlier versions of this module called the same
argument `beta`, after the QAOA mixer angle. The old keyword names (`beta`,
`beta_schedule`, `beta_values_init`) are still accepted everywhere and mean
exactly the same thing, so existing call sites keep working; passing both names
at once raises `TypeError`.

`run_subspace.ipynb` is the worked demonstration: it loads one instance from
`graphs/` and runs QEG-LDF on it, then the other three variants, then a
20-instance sample giving mean AR and P(optimal).

## The four variants

|  | LDF — argmin, take that vertex | SDF — argmax, take its neighbours |
|---|---|---|
| **QPG** (marginal, 1 state/step) | `qpg_ldf_subspace` | `qpg_sdf_subspace` |
| **QEG** (pinned trial energy, n states/step) | `qeg_ldf_subspace` | `qeg_sdf_subspace` |

LDF / SDF name the **vertex-selection rule**, not the gate ordering.

## Vertex cover *or* independent set

All four solve **both** problems. `C` is a vertex cover of `G` iff `V \ C` is an
independent set — the two statements are the same statement — so a minimum cover
and a maximum independent set are one object seen from two sides.

```python
from ctqw_subspace import (qeg_ldf_subspace, qeg_ldf_mis, solve,
                           cover_to_independent_set)

qeg_ldf_subspace(G, t=T, p=8)                      # 13     -- the cover SIZE
qeg_ldf_subspace(G, t=T, p=8, return_cover=True)   # {0,2,...}  the cover itself
qeg_ldf_mis(G, t=T, p=8)                           # {1,3,...}  the complement

solve(G, "qeg_ldf", problem="mis", t=T, p=8)       # by name; "mvc" is the default
```

| | MVC | MIS |
|---|---|---|
| `qpg_ldf_subspace` | `qpg_ldf_mis` | |
| `qpg_sdf_subspace` | `qpg_sdf_mis` | |
| `qeg_ldf_subspace` | `qeg_ldf_mis` | |
| `qeg_sdf_subspace` | `qeg_sdf_mis` | |

Helpers: `is_vertex_cover`, `is_independent_set`, `cover_to_independent_set`,
`independent_set_to_cover`. `MVC_SOLVERS` / `MIS_SOLVERS` are name → function
dicts, and `solve(G, method, problem)` dispatches over them.

**The default return is unchanged.** Without `return_cover=True` every function
returns the cover size exactly as before, so no existing call site or number
moves.

### ⚠️ The approximation ratio does not carry over

One extra vertex in the cover is one missing vertex from the independent set,
but the denominators are different numbers. Measured on the n = 22 instance in
`run_subspace.ipynb` (OPT = 13, so the MIS optimum is 9):

| | cover | ratio | ind. set | ratio |
|---|---|---|---|---|
| QEG-LDF | 13 | 1.0000 | 9 | 1.0000 |
| QPG-SDF | 14 | **1.0769** | 8 | **0.8889** |

The same answer is 7.7% off as a cover and 11.1% off as an independent set.
Quote MIS quality against the MIS optimum; never convert a cover ratio.

### ⚠️ Blindness is invisible at finite `p`

On a **vertex-transitive** graph the true walk is exactly blind: every vertex is
equivalent, so every marginal is equal. The `tol` early exit then fires at once
and the cover comes back **empty**.

| Petersen, step-0 marginal spread | |
|---|---|
| `p = 8` | `1.4e-01` |
| `p = "inf"` | `4.4e-16` |

Finite `p` is only *apparently* fine — Trotterisation applies the layers in a
fixed vertex order, which breaks the symmetry artificially. So

```python
qpg_ldf_subspace(nx.petersen_graph(), p="inf", t=T)   # 0  -- a size-0 "cover"
qpg_ldf_mis(nx.petersen_graph(), p="inf", t=T)        # RuntimeError, names tol
qpg_ldf_mis(nx.petersen_graph(), p="inf", t=T, tol=0) # the optimal MIS, |I| = 4
```

The size-returning calls cannot detect this. `return_cover=True` and the
`*_mis` entry points validate the result and raise with a message naming `tol`.

## ⚠️ Operating point — do not use the defaults

The walk time is `t = k·π/16`.

**The established point is `k = 10`, i.e. `t = 10*np.pi/16 ≈ 1.9635`.**

> The module default is `t = np.pi/4`, which is **k = 4** and outside the
> useful window. There the algorithm gets *worse* with increasing depth,
> inverting the real trend. Measured, QPG LDF, 20 × 3-regular n=18, mean cover:
>
> | k | p=1 | p=2 | p=4 | p=8 | p=1→p=8 |
> |---|---|---|---|---|---|
> | 4 | 10.950 | 11.150 | 11.100 | 11.050 | **+0.100** |
> | 10 | 10.750 | 10.650 | 10.500 | 10.450 | −0.300 |

**Depth:** `p = 8`, or `p = "inf"` for the exact limit. **`p = 1` is not a
meaningful operating point.**

**At `p = "inf"` pass `tol = 0`.** The marginals become exactly degenerate
there and the default `1e-8` early exit returns *invalid* covers.

## Relation to the Qiskit solver in this repository

Same algorithm, two representations. The Qiskit path builds explicit
neighbour-controlled `RX` gates with per-layer angle `2t/p`; this one
propagates a sparse operator over the cover set. **`evolution_time` there and
`t` here are the same quantity** — so the canonical value is ≈ 1.9635.

Two details differ and can make finite-`p` results diverge even at the same
operating point: the Qiskit solver adds a degree tie-break to the arg-min, and
the two apply their Trotter layers in different vertex orders. Both vanish as
`p → ∞`.

## Dependencies

`numpy`, `scipy`, `networkx`. Note **scipy** is not currently in the
repository's base dependencies — it would need adding for this folder.
