# Results section figures

The three figures and one table of the paper's **Comparison and benchmarking**
section, redrawn in matplotlib. Hardware results are not included.

```bash
jupyter lab plot_paper_results.ipynb
```

Pure plotting — no simulation, no QPU, a few seconds end to end. Running it
writes the PNGs to `figures/`, which is not checked in.

| paper | notebook § | data |
|---|---|---|
| Fig. `comparison_p4` — ratio + success rate vs n, three families | 1 | `scaling.csv` |
| Tab. `firstdecision` — first-decision outcomes, 900 instances | 2 | `first_decision_breakdown.csv`, `first_decision.csv` |
| Fig. `gaps` — decision margin vs n | 3 | `gaps.csv` |
| Fig. `shots` — measurement budget | 4 | `shots.csv`, `shots_exact_reference.csv` |

## `data/` — six tidy tables

One row per observation, explicit columns, nothing encoded in filenames or row
order. 24 KB in total.

| file | rows | |
|---|---|---|
| `scaling.csv` | 189 | P(optimal) + ratio vs n — 3 families × 9 methods × 7 sizes (n = 10…34) |
| `gaps.csv` | 27 | normalised margin vs n — 3 methods × 9 sizes, median + IQR |
| `shots.csv` | 18 | both metrics vs budget 64…8192, plus the infinite-shot rows |
| `shots_exact_reference.csv` | 4 | infinite-shot value per scorer (also gives the flat BP / BP-energy lines) |
| `first_decision_breakdown.csv` | 16 | the four-way top-two outcome split |
| `first_decision.csv` | 40 | top-1 / top-2 rates, pooled and per-n |

Two conventions worth knowing:

- **`gaps.csv`** carries both forms of the error bar: `err_minus` / `err_plus`
  are offsets from the median, as the original pgfplots source used them
  (`y error plus=..._hi, y error minus=..._lo`), and `iqr_lo` / `iqr_hi` are
  the same thing as absolute edges. Use whichever your plotting call expects.
- **`shots.csv`** has an `exact` boolean. The original encoded infinite shots
  as `shots = -1`, which is easy to plot as a real budget by mistake. Those
  rows now carry `exact = True`, `shots = NA`, and reproduce
  `shots_exact_reference.csv` exactly.

These are reduced summaries; the underlying sweeps are several hundred MB and
are not included.

## ⚠️ The centre column of Fig. `comparison_p4`

The paper's caption reads *"3-regular (left), 4-regular (centre)"*, but
`alg_compare.tex` reads `prob/5-regular/` and `ratio/5-regular/`, and the
underlying runs are 5-regular. The data here is 5-regular and the panel is
labelled accordingly. **The caption appears to need correcting.**

## ⚠️ Caveats on the instances

**§1 uses the broad ensemble**, filtered for connectivity only — **no
isomorphism filter**. Only 19 connected cubic graphs exist on 10 vertices and
509 on 14, so the n = 10 files hold about **17 distinct graphs** among their
100. Error bars at n ≤ 14 are optimistic; the paper's per-vertex section
excludes n < 14 for exactly this reason.

**G(n, ρ=0.3) is not fixed-density** — mean degree is 0.3(n−1), so that
column's x-axis is a size *and* density axis. The regular families do not
confound the two.

**§2–4 use the non-trivial ensemble**, conditioned so a wrong first pick always
exists. The filter discards 51–64% of candidates, and the mean compatible
fraction at the first decision falls from **0.87** to **0.64–0.74**. Every rate
in those sections would be higher on a uniform ensemble.
