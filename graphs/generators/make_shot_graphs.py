#!/usr/bin/env python3
"""
Build graphs/shot_graphs/ : a larger, CLEAN set of random 3-regular graphs for
the shot-budget and scaling studies.

Every graph satisfies three filters, all of which matter and two of which the
existing 100_3_regular_n10_34 set does NOT:

  connected      resampled until nx.is_connected.
  NON-TRIVIAL    the FIRST decimation decision must be discriminative -- i.e.
                 at least one live vertex lies in NO minimum cover.  If every
                 live vertex is safe, no algorithm can be wrong there and the
                 graph contributes nothing.  Measured yield is 25-60%, so most
                 candidates are thrown away.
  NON-ISOMORPHIC deduplicated within each size (adjacency-spectrum bucket, then
                 exact VF2 inside a bucket).  This is not cosmetic: the current
                 n=10 set has 100 graphs but only 17 isomorphism classes, which
                 previously made one structural failure look like six.

Sizes 14..30 in steps of 2.  n=10 and n=12 are deliberately excluded: only 19
and 85 connected cubic graphs exist at those sizes (OEIS A002851), so a "larger
set" is not possible there.

Reproducible: every graph is generated from a recorded seed and meta.json holds
the full provenance.

Usage
  python make_shot_graphs.py                      # defaults below
  python make_shot_graphs.py --counts 14:400,30:40
  python make_shot_graphs.py --sizes 14,16,18 --default-count 200
"""
from __future__ import annotations
import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np
import networkx as nx

HERE = Path(__file__).resolve().parent
CANON = HERE.parent / "greedy_algorithms" / "p_greedy" / "Last_repo"
sys.path.insert(0, str(CANON))
from ctqw_subspace import enumerate_covers                     # noqa: E402

SIZES = [14, 16, 18, 20, 22, 24, 26, 28, 30]
# Tapered: the cost of USING these graphs grows ~8x per +4 in n (QEG dominates),
# so a flat count would put all the compute into n=30 and starve the rest.
# n=14 has only 509 connected cubic graphs and ~40% pass the non-trivial filter,
# so the reachable ceiling there is ~200 -- asking for more just spins.
DEFAULT_COUNTS = {14: 150, 16: 250, 18: 250, 20: 200, 22: 150,
                  24: 120, 26: 80, 28: 30, 30: 20}
BASE_SEED = 20260904
MAX_TRIES_PER_GRAPH = 4000


def safe_set_of(G):
    """{v : v lies in at least one MINIMUM vertex cover}.  Exact, by enumeration."""
    covers, _, _ = enumerate_covers(G)
    pops = [bin(c).count("1") for c in covers]
    m = min(pops)
    mins = np.array([c for c, p in zip(covers, pops) if p == m], dtype=np.int64)
    n = G.number_of_nodes()
    return {v for v in range(n) if int(((mins >> np.int64(v)) & 1).any())}, m, len(mins)


def is_nontrivial(G):
    """True iff the first decision can distinguish algorithms."""
    live = [v for v in G if G.degree(v) > 0]
    safe, opt, nmin = safe_set_of(G)
    return len(safe & set(live)) < len(live), opt, nmin


def dedup_key(G):
    return tuple(np.round(np.sort(np.linalg.eigvalsh(nx.to_numpy_array(G))), 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default=",".join(map(str, SIZES)))
    ap.add_argument("--counts", type=str, default="",
                    help="per-size overrides, e.g. '14:400,30:40'")
    ap.add_argument("--default-count", type=int, default=0,
                    help="use this count for every size instead of the tapered default")
    ap.add_argument("--stall", type=int, default=3000,
                    help="give up on a size after this many consecutive rejections; the "
                         "small sizes have a hard ceiling (509 classes at n=14) and would "
                         "otherwise spin forever")
    ap.add_argument("--out", type=str, default=str(HERE / "shot_graphs"))
    args = ap.parse_args()

    sizes = [int(x) for x in args.sizes.split(",")]
    counts = dict(DEFAULT_COUNTS)
    if args.default_count:
        counts = {n: args.default_count for n in sizes}
    for kv in filter(None, args.counts.split(",")):
        k, v = kv.split(":"); counts[int(k)] = int(v)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "base_seed": BASE_SEED,
            "degree": 3, "filters": ["connected", "non-trivial first decision",
                                     "non-isomorphic within size"], "files": {}}
    t00 = time.time()
    for n in sizes:
        want = counts.get(n, 100)
        rng = np.random.default_rng(BASE_SEED + 1000 * n)
        graphs, seeds, buckets, tried, t0 = [], [], {}, 0, time.time()
        n_disconnected = n_trivial = n_iso = since = 0
        stalled = False
        while len(graphs) < want and tried < want * MAX_TRIES_PER_GRAPH:
            if since >= args.stall:
                stalled = True; break
            tried += 1; since += 1
            s = int(rng.integers(1, 2**31 - 1))
            G = nx.random_regular_graph(3, n, seed=s)
            if not nx.is_connected(G):
                n_disconnected += 1; continue
            k = dedup_key(G)                          # cheap invariant first
            if any(nx.is_isomorphic(G, h) for h in buckets.get(k, [])):
                n_iso += 1; continue
            ok, opt, nmin = is_nontrivial(G)
            if not ok:
                n_trivial += 1; continue
            buckets.setdefault(k, []).append(G)
            graphs.append(G); seeds.append(s); since = 0
        fn = "shot3_n%d.pkl" % n
        pickle.dump(graphs, open(out / fn, "wb"))
        meta["files"][fn] = dict(n=n, count=len(graphs), requested=want, stalled=stalled,
                                 candidates_tried=tried, rejected_disconnected=n_disconnected,
                                 rejected_trivial=n_trivial, rejected_isomorphic=n_iso,
                                 nx_seeds=seeds)
        print("n=%-3d kept %4d/%-4d  (tried %6d | trivial %6d | iso %5d | disc %3d)%s  [%.0fs]"
              % (n, len(graphs), want, tried, n_trivial, n_iso, n_disconnected,
                 "  STALLED - ensemble ceiling reached" if stalled else "",
                 time.time() - t0), flush=True)
        json.dump(meta, open(out / "meta.json", "w"), indent=1)

    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print("\nwrote %s  [%.0fs total]" % (out, time.time() - t00))


if __name__ == "__main__":
    main()
