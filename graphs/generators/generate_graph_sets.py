#!/usr/bin/env python3
"""
Generate seeded, guaranteed-connected random graph sets for the 2pi t-sweep
experiments (n = 10 ... 30).

Families:
  3_regular : random 3-regular
  5_regular : random 5-regular
  erdos     : Erdos-Renyi G(n, p=0.3)

For each family and each size in {10, 14, 18, 22, 26, 30}, 100 graphs are
generated. Every graph is resampled until nx.is_connected(G) is True, so no
instance consists of two or more disconnected components.

Output layout (matches the existing 100_* pickle convention: one .pkl per
size holding a plain list of nx.Graph):
  graphs/3_regular/100_3_regular_n10_30/rdr3_100_n{N}.pkl
  graphs/5_regular/100_5_regular_n10_30/rdr5_100_n{N}.pkl
  graphs/erdos/100_erdos_p03_n10_30/erdos03_100_n{N}.pkl

A meta.json with the generation seeds/parameters is written next to the
pickles so every instance is reproducible.

Usage:
  python generate_graph_sets.py            # writes into this script's folder
  python generate_graph_sets.py --base-dir /some/other/graphs
"""
import argparse
import json
from pathlib import Path
import pickle

import networkx as nx

SIZES = [10, 14, 18, 22, 26, 30]
K = 100          # graphs per (family, size)
BASE_SEED = 2026
MAX_ATTEMPTS = 5000

FAMILIES = {
    "3_regular": dict(kind="regular", degree=3, offset=0,
                      dirname="3_regular/100_3_regular_n10_34",
                      fname="rdr3_100_n{n}.pkl"),
    "5_regular": dict(kind="regular", degree=5, offset=100_000,
                      dirname="5_regular/100_5_regular_n10_34",
                      fname="rdr5_100_n{n}.pkl"),
    "erdos":     dict(kind="erdos", p=0.3, offset=200_000,
                      dirname="erdos/100_erdos_p03_n10_34",
                      fname="erdos03_100_n{n}.pkl"),
}


def make_connected_graph(spec, n, seed):
    """One connected graph of the requested family; deterministic in seed."""
    for attempt in range(MAX_ATTEMPTS):
        s = seed * MAX_ATTEMPTS + attempt
        if spec["kind"] == "regular":
            G = nx.random_regular_graph(spec["degree"], n, seed=s)
        else:
            G = nx.gnp_random_graph(n, spec["p"], seed=s)
        if nx.is_connected(G):
            return G, s
    raise RuntimeError(f"no connected graph after {MAX_ATTEMPTS} attempts "
                       f"(family spec {spec}, n={n}, seed={seed})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=None,
                    help="graphs root (default: folder of this script)")
    ap.add_argument("--families", nargs="+", choices=list(FAMILIES),
                    default=list(FAMILIES))
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    args = ap.parse_args()

    base = Path(args.base_dir) if args.base_dir else Path(__file__).parent

    for fam in args.families:
        spec = FAMILIES[fam]
        out_dir = base / spec["dirname"]
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {"family": fam, "spec": {k: v for k, v in spec.items()
                                        if k in ("kind", "degree", "p")},
                "k": args.k, "base_seed": args.seed, "files": {}}
        # merge with an existing meta so partial runs (e.g. --sizes 34)
        # don't drop the seed records of previously generated sizes
        meta_file = out_dir / "meta.json"
        if meta_file.exists():
            try:
                with open(meta_file) as f:
                    meta["files"] = json.load(f).get("files", {})
            except Exception:
                pass

        for n in args.sizes:
            graphs, used_seeds = [], []
            for i in range(args.k):
                # unique, reproducible seed per (family, size, instance)
                seed = args.seed + spec["offset"] + n * 100 + i
                G, s_used = make_connected_graph(spec, n, seed)
                assert nx.is_connected(G) and G.number_of_nodes() == n
                graphs.append(G)
                used_seeds.append(s_used)

            fpath = out_dir / spec["fname"].format(n=n)
            with open(fpath, "wb") as f:
                pickle.dump(graphs, f)
            meta["files"][fpath.name] = {"n": n, "count": len(graphs),
                                         "nx_seeds": used_seeds}
            m = [g.number_of_edges() for g in graphs]
            print(f"{fam:10s} n={n:2d}: {len(graphs)} connected graphs "
                  f"(edges {min(m)}-{max(m)}) -> {fpath}")

        with open(out_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=1)
        print(f"{fam:10s} meta -> {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
