"""
Classical baselines for minimum vertex cover -- and, by complementation, for
maximum independent set.

Five reference methods, all with the same signature

    method(G, ...) -> set of vertices forming a vertex cover of G

so they can be dropped into the same comparison harness as the quantum
solvers.  Only `networkx` and `numpy` are needed -- no scipy, no qiskit.

For MIS, call `solve(G, method, problem="mis")`, or complement any cover with
`cover_to_independent_set`: C covers G iff V \\ C is independent, so a minimum
cover and a maximum independent set are the same object seen twice.  Note the
approximation ratio does NOT transfer -- see `solve`.

    greedy_ldf            degree greedy, largest degree first
    greedy_sdf            degree greedy, smallest degree first (all-neighbour)
    bp_decimation         belief-propagation marginal decimation
    bp_energy_decimation  BP with pin-and-re-evaluate scoring
    fastvc                FastVC local search (Cai, IJCAI 2015)

THE DECIMATION SHELL
--------------------
`greedy_*`, `bp_decimation` and `bp_energy_decimation` all run the same loop:
score every live vertex, commit the argmax, delete it, then delete any vertex
left isolated (its edges are already covered).  Only the score differs.  That
is deliberate -- it is the same shell the quantum solvers use, so a difference
between methods is a difference between scores and nothing else.

`fastvc` is not a decimation method; it is local search over complete covers.

BUDGET CLASSES -- what is a fair comparison
-------------------------------------------
Two of these are *matched analogues* of the quantum methods, and that is the
reason they are here rather than any generic classical solver:

    QPG  <->  bp_decimation          n scoring calls per decimation step
    QEG  <->  bp_energy_decimation   n^2 scoring calls per decimation step

`bp_energy_decimation` pins each candidate vertex into the cover and
re-evaluates the global expected cover size, which mirrors QEG's trial state
with that vertex fixed.  Comparing QEG against `bp_decimation` instead would
give the quantum method n times the budget and would not mean anything.

TIE-BREAKING IS THE WHOLE STORY ON REGULAR GRAPHS
-------------------------------------------------
On a d-regular graph every degree equals d, so for `greedy_*` the first
decision -- and after decimation many later ones -- is a pure tie.  Resolving
it by vertex index is deterministic but arbitrary, and the resulting number
says as much about the labelling as about the algorithm.  Pass an `rng` to
break ties at random, and use `best_of_random` to report the strictly stronger
"best of k restarts" baseline.

The same blindness hits BP harder: on a regular graph plain BP gives *every*
vertex an identical marginal, so `bp_decimation` has no signal at all on the
first decision.  `bp_energy_decimation` does not, because removing one vertex
breaks the regularity.  This is a property of the instances, not a bug -- see
`README.md`.
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Iterable

import networkx as nx
import numpy as np

__all__ = [
    "greedy_ldf",
    "greedy_sdf",
    "bp_decimation",
    "bp_energy_decimation",
    "fastvc",
    "best_of_random",
    "solve",
    "is_vertex_cover",
    "is_independent_set",
    "cover_to_independent_set",
    "independent_set_to_cover",
    "METHODS",
]


# ───────────────────────────── helpers ──────────────────────────────────────

def is_vertex_cover(G: nx.Graph, cover: Iterable[Any]) -> bool:
    """True iff every edge of G has at least one endpoint in `cover`."""
    cover = set(cover)
    return all(u in cover or v in cover for u, v in G.edges())


def is_independent_set(G: nx.Graph, iset: Iterable[Any]) -> bool:
    """True iff no edge of G has both endpoints in `iset`."""
    iset = set(iset)
    return not any(u in iset and v in iset for u, v in G.edges())


def cover_to_independent_set(G: nx.Graph, cover: Iterable[Any]) -> set:
    """V \\ cover. Independent for any vertex cover of G -- the MVC/MIS dual."""
    iset = set(G.nodes()) - set(cover)
    assert is_independent_set(G, iset), "complement of a non-cover is not independent"
    return iset


def independent_set_to_cover(G: nx.Graph, iset: Iterable[Any]) -> set:
    """V \\ iset. A vertex cover for any independent set of G."""
    cover = set(G.nodes()) - set(iset)
    assert is_vertex_cover(G, cover), "complement of a non-independent set is not a cover"
    return cover


def _strip_isolated(H: nx.Graph) -> list:
    """Delete degree-0 vertices and return them. Their edges are already
    covered, so they never need to enter the cover."""
    dead = [v for v in list(H) if H.degree(v) == 0]
    H.remove_nodes_from(dead)
    return dead


# ─────────────────────────── degree greedy ──────────────────────────────────

def greedy_ldf(G: nx.Graph, rng: random.Random | None = None) -> set:
    """Largest Degree First: repeatedly commit the highest-degree live vertex.

    The classic 'greedy max' baseline. `rng` breaks degree ties at random;
    without it ties go to the lowest vertex index.
    """
    H = G.copy()
    cover: set = set()
    _strip_isolated(H)
    while H.number_of_edges() > 0:
        nodes = list(H.nodes())
        deg = np.array([H.degree(u) for u in nodes], dtype=float)
        if rng is not None:
            deg = deg + np.array([rng.uniform(0, 0.5) for _ in nodes])
        v = nodes[int(np.argmax(deg))]
        cover.add(v)
        H.remove_node(v)
        _strip_isolated(H)
    return cover


def greedy_sdf(G: nx.Graph, rng: random.Random | None = None) -> set:
    """Smallest Degree First, all-neighbour variant.

    Pick the lowest-degree live vertex, then commit ALL of its neighbours and
    delete v together with N(v). This is the independent-set complement move:
    v is kept OUT of the cover, which forces every neighbour in.

    Note this commits several vertices per step, so it is not simply the
    mirror image of `greedy_ldf`.
    """
    H = G.copy()
    cover: set = set()
    _strip_isolated(H)
    while H.number_of_edges() > 0:
        nodes = list(H.nodes())
        deg = np.array([H.degree(u) for u in nodes], dtype=float)
        if rng is not None:
            deg = deg + np.array([rng.uniform(0, 0.5) for _ in nodes])
        v = nodes[int(np.argmin(deg))]
        nbrs = list(H.neighbors(v))
        if not nbrs:                      # isolated: nothing to cover
            H.remove_node(v)
            continue
        cover.update(nbrs)
        H.remove_nodes_from([v] + nbrs)
        _strip_isolated(H)
    return cover


# ──────────────────────── belief propagation ────────────────────────────────

def bp_marginals(H: nx.Graph, beta: float, iters: int = 250,
                 damp: float = 0.5, tol: float = 1e-11) -> dict:
    """Marginal probability that each vertex is IN the cover, under the
    hard-core model at inverse temperature `beta`.

    Damped parallel message passing on the cavity messages
    nu[i->j] = P(i is OUT of the cover | j removed). Returns {vertex: P(in)}.

    `beta` controls how sharply small covers are favoured. On 3-regular graphs
    the hardcore threshold gives beta_c = ln 4 ~ 1.386, but the best value for
    end-to-end decimation is budget- and family-dependent and is generally
    higher; 3.0 is a reasonable default here. Sweep it before quoting BP as a
    baseline -- an untuned BP understates the classical side.
    """
    adj = {i: list(H.neighbors(i)) for i in H}
    nu = {(i, j): 0.5 for i in adj for j in adj[i]}
    eb = math.exp(-beta)
    for _ in range(iters):
        new = {}
        for (i, j) in nu:
            p0 = 1.0
            for k in adj[i]:
                if k != j:
                    p0 *= nu[(k, i)]
            new[(i, j)] = eb / (p0 + eb)
        res = max((abs(new[k] - nu[k]) for k in nu), default=0.0)
        for k in nu:
            nu[k] = damp * nu[k] + (1 - damp) * new[k]
        if res < tol:
            break
    out = {}
    for i in adj:
        p0 = 1.0
        for k in adj[i]:
            p0 *= nu[(k, i)]
        out[i] = eb / (p0 + eb)
    return out


def _decimate(G: nx.Graph, score: Callable[[nx.Graph], dict]) -> set:
    """Shared shell: commit argmax of `score`, delete it, strip isolated."""
    H = G.copy()
    cover: set = set()
    _strip_isolated(H)
    while H.number_of_edges() > 0:
        s = score(H)
        v = max(H.nodes(), key=lambda u: (s[u], u))   # index breaks exact ties
        cover.add(v)
        H.remove_node(v)
        _strip_isolated(H)
    return cover


def bp_decimation(G: nx.Graph, beta: float = 3.0) -> set:
    """BP marginal decimation -- the n-call classical analogue of QPG.

    Commits the vertex with the highest marginal probability of lying in the
    cover, one BP run per decimation step.

    ON REGULAR GRAPHS THIS IS BLIND ON THE FIRST DECISION. Every vertex is
    symmetric, so every marginal is identical and the choice falls through to
    the index tie-break. One vertex removed breaks the regularity and BP is
    informative from then on, but its headline accuracy on regular instances
    is dominated by that first blind move. Interpret accordingly.
    """
    return _decimate(G, lambda H: bp_marginals(H, beta))


def bp_energy_decimation(G: nx.Graph, beta: float = 3.0) -> set:
    """BP pin-and-re-evaluate -- the n^2-call classical analogue of QEG.

    For each candidate v: commit v, strip the vertices that leaves isolated,
    and score v by minus the expected cover size of what remains. Mirrors
    QEG's trial state with v pinned into the cover.

    Not blind on a generic regular graph, because G - v is not regular. It IS
    exactly blind on a VERTEX-TRANSITIVE graph (Petersen, Heawood,
    Moebius-Kantor, K_3,3), where G - v is isomorphic for every v -- check
    |Aut(G)| before using a structured instance as a benchmark.
    """
    def score(H: nx.Graph) -> dict:
        out = {}
        for v in list(H):
            H2 = H.copy()
            H2.remove_node(v)
            _strip_isolated(H2)
            energy = 1.0 + (sum(bp_marginals(H2, beta).values())
                            if H2.number_of_edges() else 0.0)
            out[v] = -energy                      # argmax of -E = argmin of E
        return out
    return _decimate(G, score)


# ───────────────────────────── FastVC ───────────────────────────────────────

def fastvc(G: nx.Graph, max_steps: int = 10000, k: int = 3,
           seed: int | None = None) -> set:
    """FastVC local search (Cai, IJCAI 2015, Algorithm 1).

    Builds a cover greedily, then repeatedly removes a vertex and exchanges
    one endpoint of an uncovered edge, keeping the best complete cover seen.
    Unlike the decimation methods this explores complete covers, so it is not
    budget-matched to anything quantum -- it is here as a strong reference
    point, not as a matched analogue.

    BMS SAMPLE SIZE. The paper's k = 50 is tuned for million-vertex graphs and
    is wrong by two orders of magnitude at these sizes: with |C| ~ 20 it
    returns the true argmin-loss vertex almost surely, which destroys the
    diversification FastVC depends on. k = 3 is the retuned value for graphs
    of a few dozen vertices.
    """
    rng = random.Random(seed)
    adj = {v: set(G[v]) for v in G}

    def e(u, v):
        return (u, v) if str(u) <= str(v) else (v, u)

    # ConstructVC: extend, then shrink
    cover: set = set()
    for u, v in G.edges():
        if u not in cover and v not in cover:
            cover.add(u if G.degree[u] >= G.degree[v] else v)

    loss = {v: 0 for v in cover}
    for u, v in G.edges():
        if u in cover and v not in cover:
            loss[u] += 1
        elif v in cover and u not in cover:
            loss[v] += 1

    for v in list(cover):
        if loss[v] == 0:
            cover.remove(v)
            del loss[v]
            for nb in adj[v]:
                if nb in cover:
                    loss[nb] += 1

    gain = {v: 0 for v in G.nodes() if v not in cover}
    age = {v: 0 for v in G.nodes()}
    uncov: set = set()
    best_cover = set(cover)

    def remove_vertex(v, step):
        cover.remove(v)
        del loss[v]
        gain[v] = 0
        age[v] = step
        for nb in adj[v]:
            if nb in cover:
                loss[nb] += 1
            else:
                gain[nb] += 1
                gain[v] += 1
                uncov.add(e(v, nb))

    def add_vertex(v, step):
        cover.add(v)
        del gain[v]
        loss[v] = 0
        age[v] = step
        for nb in adj[v]:
            if nb in cover:
                loss[nb] -= 1
            else:
                gain[nb] -= 1
                loss[v] += 1
                uncov.discard(e(v, nb))

    def choose_rm_vertex():                       # Algorithm 3: BMS
        cover_list = list(cover)
        best = rng.choice(cover_list)
        for _ in range(k - 1):
            r = rng.choice(cover_list)
            if loss[r] < loss[best]:
                best = r
        return best

    if not cover:                                 # edgeless graph
        return set()

    for step in range(1, max_steps + 1):
        if not uncov:
            if len(cover) < len(best_cover):
                best_cover = set(cover)
            v_rm = min(cover, key=lambda x: loss[x])
            remove_vertex(v_rm, step)
        else:
            remove_vertex(choose_rm_vertex(), step)
            if uncov:
                eu, ev = rng.choice(tuple(uncov))
                gu, gv = gain[eu], gain[ev]
                if gu > gv:
                    v_add = eu
                elif gv > gu:
                    v_add = ev
                else:
                    v_add = eu if age[eu] >= age[ev] else ev
                add_vertex(v_add, step)
        if not cover:
            break

    return best_cover


# ────────────────────────── restarts & dispatch ─────────────────────────────

def best_of_random(method: Callable, G: nx.Graph, restarts: int = 10,
                   seed: int = 0, **kwargs) -> set:
    """Smallest cover over `restarts` random tie-breaks.

    Only meaningful for methods that accept an `rng` (the degree greedies) or
    a `seed` (FastVC). A strictly stronger baseline than a single
    deterministic run, and the honest one to quote on regular graphs where the
    deterministic answer is an artefact of the labelling.
    """
    best = None
    for i in range(restarts):
        if "seed" in method.__code__.co_varnames:
            cov = method(G, seed=seed + i, **kwargs)
        else:
            cov = method(G, rng=random.Random(seed + i), **kwargs)
        if best is None or len(cov) < len(best):
            best = cov
    return best if best is not None else set()


METHODS: dict[str, Callable] = {
    "greedy_ldf": greedy_ldf,
    "greedy_sdf": greedy_sdf,
    "bp": bp_decimation,
    "bp_energy": bp_energy_decimation,
    "fastvc": fastvc,
}


def solve(G: nx.Graph, method: str = "greedy_ldf", problem: str = "mvc",
          **kwargs) -> set:
    """Dispatch by name. `method` is one of METHODS.

    `problem` is "mvc" (a vertex cover, the default) or "mis" (a maximum
    independent set). All five methods answer both: a set C covers G iff
    V \\ C is independent, so the two problems are exact complements and
    `problem="mis"` simply returns V \\ C.

    The approximation RATIO does not carry over, though -- the denominators
    differ. A cover one vertex above optimum is an independent set one vertex
    below optimum, but |C*| and n - |C*| are different numbers, so measure MIS
    quality against the MIS optimum rather than converting a cover ratio.

    `fastvc` is stochastic: two calls, one per problem, are two different runs
    and their answers will not generally be complements of each other. Pass a
    `seed=` if you need the matching pair, or complement one run yourself with
    `cover_to_independent_set`."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    if problem not in ("mvc", "mis"):
        raise ValueError(f"problem must be 'mvc' or 'mis', got {problem!r}")
    cover = METHODS[method](G, **kwargs)
    assert is_vertex_cover(G, cover), f"{method} returned something that is not a cover"
    return cover_to_independent_set(G, cover) if problem == "mis" else cover
