#!/usr/bin/env python3
"""
Build shot-study graph sets for families OTHER than 3-regular, using exactly the
filters that produced graphs/shot_graphs/ :

  connected      resampled until nx.is_connected.
  NON-TRIVIAL    the FIRST decimation decision must be discriminative -- at least
                 one live vertex lies in NO minimum cover. If every live vertex is
                 safe, no algorithm can be wrong there and the graph teaches nothing.
  NON-ISOMORPHIC deduplicated within each size (adjacency-spectrum bucket, then
                 exact VF2 inside the bucket).

Families
  5reg    random 5-regular            -> shot_graphs_5reg/   shot3_n{N}.pkl
  erdos   G(n, p) with p=0.3 default  -> shot_graphs_erdos/  shot3_n{N}.pkl

The file prefix is deliberately "shot3" for EVERY family: the cluster runners
hardcode shot3_n{N}.pkl, and keeping the name lets a new family be dropped in by
changing --graph-dir alone, with no script upload. The prefix therefore does not
indicate degree -- the folder name and meta.json["family"] do.

Both are CHEAPER than 3-regular to build and to use: denser graphs have fewer
independent sets, so the cover subspace the CTQW runs in is much smaller
(median #covers at n=30: 3-reg 456k, 5-reg 67k, erdos 12k).

NOTE on erdos: p is fixed, so the family changes character with n -- mean degree
is 0.3*(n-1), i.e. 3.9 at n=14 but 8.7 at n=30. That is inherent to fixed-p G(n,p)
and means "size" and "density" vary together in this set, unlike the regular ones.

Usage
  python make_family_graphs.py --family 5reg
  python make_family_graphs.py --family erdos --p 0.3
"""
from __future__ import annotations
import argparse, json, pickle, sys, time, zlib
from pathlib import Path
import numpy as np, networkx as nx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "greedy_algorithms" / "p_greedy" / "Last_repo"))
from ctqw_subspace import enumerate_covers                     # noqa: E402

SIZES = [14, 16, 18, 20, 22, 24, 26, 28, 30]
BASE_SEED = 20260910
MAX_TRIES_PER_GRAPH = 4000

def safe_set_of(G):
    covers, _, _ = enumerate_covers(G)
    pops = [bin(c).count("1") for c in covers]
    m = min(pops)
    mins = np.array([c for c, p in zip(covers, pops) if p == m], dtype=np.int64)
    n = G.number_of_nodes()
    return ({v for v in range(n) if int(((mins >> np.int64(v)) & 1).any())},
            m, len(mins), len(covers))

def is_nontrivial(G):
    live = [v for v in G if G.degree(v) > 0]
    safe, opt, nmin, ncov = safe_set_of(G)
    return len(safe & set(live)) < len(live), opt, nmin, ncov

def dedup_key(G):
    return tuple(np.round(np.sort(np.linalg.eigvalsh(nx.to_numpy_array(G))), 6))

FAMILIES = {
    "3reg":  dict(prefix="shot3",  dirname="shot_graphs",
                  make=lambda n, s, p: nx.random_regular_graph(3, n, seed=s)),
    "5reg":  dict(prefix="shot3",  dirname="shot_graphs_5reg",
                  make=lambda n, s, p: nx.random_regular_graph(5, n, seed=s)),
    "erdos": dict(prefix="shot3", dirname="shot_graphs_erdos",
                  make=lambda n, s, p: nx.gnp_random_graph(n, p, seed=s)),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(FAMILIES), required=True)
    ap.add_argument("--p", type=float, default=0.3, help="edge probability, erdos only")
    ap.add_argument("--sizes", type=str, default=",".join(map(str, SIZES)))
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--stall", type=int, default=4000)
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()

    fam = FAMILIES[a.family]
    out = Path(a.out) if a.out else HERE / fam["dirname"]
    out.mkdir(parents=True, exist_ok=True)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "base_seed": BASE_SEED,
            "family": a.family, "p": (a.p if a.family == "erdos" else None),
            "degree": (5 if a.family == "5reg" else 3 if a.family == "3reg" else None),
            "filters": ["connected", "non-trivial first decision",
                        "non-isomorphic within size"], "files": {}}
    t00 = time.time()
    for n in [int(x) for x in a.sizes.split(",")]:
        # zlib.crc32, NOT hash(): Python randomises string hashes per process,
        # which would make the recorded seeds unreproducible across runs.
        rng = np.random.default_rng(BASE_SEED + 1000 * n
                                    + zlib.crc32(a.family.encode()) % 1000)
        graphs, seeds, buckets = [], [], {}
        tried = n_disc = n_triv = n_iso = since = 0
        opts, ncovs, nmins = [], [], []
        stalled = False; t0 = time.time()
        while len(graphs) < a.count and tried < a.count * MAX_TRIES_PER_GRAPH:
            if since >= a.stall:
                stalled = True; break
            tried += 1; since += 1
            s = int(rng.integers(1, 2**31 - 1))
            G = fam["make"](n, s, a.p)
            if not nx.is_connected(G):
                n_disc += 1; continue
            k = dedup_key(G)
            if any(nx.is_isomorphic(G, h) for h in buckets.get(k, [])):
                n_iso += 1; continue
            ok, opt, nmin, ncov = is_nontrivial(G)
            if not ok:
                n_triv += 1; continue
            buckets.setdefault(k, []).append(G)
            graphs.append(G); seeds.append(s); since = 0
            opts.append(opt); ncovs.append(ncov); nmins.append(nmin)
        fn = "%s_n%d.pkl" % (fam["prefix"], n)
        pickle.dump(graphs, open(out / fn, "wb"))
        meta["files"][fn] = dict(
            n=n, count=len(graphs), requested=a.count, stalled=stalled,
            candidates_tried=tried, rejected_disconnected=n_disc,
            rejected_trivial=n_triv, rejected_isomorphic=n_iso,
            opt_mean=round(float(np.mean(opts)), 3) if opts else None,
            covers_median=int(np.median(ncovs)) if ncovs else None,
            mincovers_median=int(np.median(nmins)) if nmins else None,
            mean_degree=round(float(np.mean([d for _, d in graphs[0].degree()])), 2)
                        if graphs else None,
            nx_seeds=seeds)
        print("n=%-3d kept %4d/%-4d (tried %6d | trivial %5d | iso %4d | disc %4d)%s "
              "| OPT %.1f | #covers med %d  [%.0fs]"
              % (n, len(graphs), a.count, tried, n_triv, n_iso, n_disc,
                 "  STALLED" if stalled else "",
                 np.mean(opts) if opts else -1,
                 int(np.median(ncovs)) if ncovs else -1, time.time() - t0), flush=True)
        json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print("\nwrote %s  [%.0fs total]" % (out, time.time() - t00))

if __name__ == "__main__":
    main()
