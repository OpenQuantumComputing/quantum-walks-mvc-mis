# Classical baselines

Five reference methods for minimum vertex cover — and, by complementation, for
maximum independent set. All share one signature

```python
method(G, ...) -> set   # a vertex cover of G
```

so they drop into the same comparison harness as the quantum solvers. Only
`networkx` and `numpy` — no scipy, no qiskit.

```python
from benchmarks import solve, METHODS
cover = solve(G, "bp_energy")                    # asserts the result is a cover
iset = solve(G, "bp_energy", problem="mis")      # the complement, V \ cover
```

`C` covers `G` iff `V \ C` is independent, so all five methods answer both
problems and `problem="mis"` just complements the cover. Helpers:
`is_vertex_cover`, `is_independent_set`, `cover_to_independent_set`,
`independent_set_to_cover`.

Two caveats. **The approximation ratio does not carry over** — one extra cover
vertex is one missing independent-set vertex, but the denominators differ, so
measure MIS quality against the MIS optimum rather than converting a cover
ratio. And **`fastvc` is stochastic**: calling it once per problem gives two
unrelated runs, so pass a `seed=` or complement one run yourself.

| name | method | budget per decimation step |
|---|---|---|
| `greedy_ldf` | degree greedy, largest degree first | n |
| `greedy_sdf` | degree greedy, smallest degree first (all-neighbour) | n |
| `bp` | BP marginal decimation | n BP runs |
| `bp_energy` | BP pin-and-re-evaluate | n² BP runs |
| `fastvc` | FastVC local search (Cai, IJCAI 2015) | local search over covers |

`compare.ipynb` runs all five and demonstrates each caveat below.

## The shared decimation shell

`greedy_*`, `bp` and `bp_energy` run the **same loop**: score every live
vertex, commit the arg-max, delete it, then delete anything left isolated (its
edges are already covered). Only the score differs. That is deliberate — it is
the shell the quantum solvers use, so a difference between methods is a
difference between scores and nothing else.

`fastvc` is not a decimation method; it is local search over complete covers.

## ⚠️ Budget classes — what is a fair comparison

Two of these are **matched analogues** of the quantum methods, which is why
they are here rather than any generic solver:

```
QPG  <->  bp           n scoring calls per step
QEG  <->  bp_energy    n² scoring calls per step
```

`bp_energy` pins each candidate into the cover and re-evaluates the global
expected cover size, mirroring QEG's trial state with that vertex fixed.
**Comparing QEG against `bp` hands the quantum method n times the budget** and
does not mean anything.

`fastvc` is matched to nothing — it is a strong reference point, not an
analogue.

## ⚠️ Tie-breaking is the whole story on regular graphs

On a d-regular graph every degree is d, so for the greedy methods the first
decision — and after decimation many later ones — is a pure tie. Breaking it
by vertex index is deterministic but arbitrary: the number then says as much
about the labelling as about the algorithm.

Measured, 20 × 3-regular n = 16:

| | single deterministic run | best of 10 random tie-breaks |
|---|---|---|
| `greedy_ldf` | 9.75 | **9.40** |
| `greedy_sdf` | 9.60 | **9.30** |

Use `best_of_random(greedy_ldf, G, restarts=10)`. Quoting the deterministic
number understates the classical side by a third of a vertex.

## ⚠️ BP is blind on a regular graph

Plain BP gives **every vertex an identical marginal** on a regular graph —
measured spread exactly `0.000e+00` on 3-regular n = 14. There is no signal at
all on the first decision and the choice falls through to the index tie-break.

Remove a single vertex and the spread jumps to ~`2.6e-01`: the regularity is
broken and BP is a competitive ranker from then on. So a headline BP accuracy
on regular instances is dominated by one blind move, and should **not** be read
as "BP cannot rank".

`bp_energy` does not have this problem on a generic regular graph, because
`G − v` is not regular. But it **is** exactly blind on a *vertex-transitive*
graph, where `G − v` is isomorphic for every `v`:

| graph | `bp_energy` spread | |
|---|---|---|
| random 3-regular n=14 | 5.5e-02 | informative |
| Petersen | 8.9e-16 | **blind** |
| Heawood | 1.8e-15 | **blind** |
| Möbius–Kantor | 3.6e-15 | **blind** |
| K₃,₃ | 0.0 | **blind** |

Check `|Aut(G)|` before using a structured instance as a benchmark.

## ⚠️ `beta` must be swept

`beta` is the inverse temperature of the hard-core model BP runs on. On
3-regular graphs the threshold gives `beta_c = ln 4 ≈ 1.386`, which is right
for *per-decision* scoring but not automatically for end-to-end decimation at a
fixed budget.

Measured, 20 × 3-regular n = 20, mean approximation ratio:

| beta | `bp` | `bp_energy` |
|---|---|---|
| 0.5 | 1.0223 | 1.0182 |
| **1.386** (ln 4) | 1.0223 | **1.0000** |
| 2.0 | 1.0223 | **1.0000** |
| 3.0 | 1.0223 | **1.0000** |
| 5.0 | 1.0265 | 1.0398 |
| 8.0 | 1.0307 | 1.0652 |

`bp_energy` has a clear interior optimum and is 6.5% worse at `beta = 8`;
`bp` degrades monotonically past ~3. Note the plateau: a narrow sweep around
`ln 4` would show nothing at all and wrongly suggest insensitivity.

## Other notes

- `greedy_sdf` commits a whole neighbourhood per step, so it is **not** the
  mirror image of `greedy_ldf`.
- `fastvc` uses `k = 3`, not the paper's `k = 50`. The published value is tuned
  for million-vertex graphs; at a few dozen vertices it returns the true
  arg-min-loss vertex almost surely and destroys the diversification the
  algorithm depends on.
- The notebook generates instances from `networkx` seeds so it is
  self-contained. Reproducing the paper's numbers needs the paper's instance
  files, not these.
