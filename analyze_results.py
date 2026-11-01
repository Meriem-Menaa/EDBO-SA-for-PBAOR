#!/usr/bin/env python
"""Builds the statistics of Sect. 5.4 from the CSV written by run_experiments.py.

Outputs (in --out):
    table12_descriptive.csv   best / worst / mean / std / median of the final cost and mean CPU per instance and algorithm
    table13_wilcoxon.csv      mean relative gain and paired Wilcoxon signed-rank p-value
                              (EDBO vs Standard DBO, EDBO-SA vs EDBO), pairs formed by seed

Gain (%) = 100 * (mean cost of the first algorithm - mean cost of the second) / mean cost of the first,
so a positive gain means that the second algorithm is better.

Example
-------
    python scripts/analyze_results.py results/runs.csv --out results
"""
from __future__ import annotations

import argparse
import os

import pandas as pd
from scipy.stats import wilcoxon

ORDER = ["dbo", "edbo", "edbo_sa"]
LABEL = {"dbo": "Standard DBO", "edbo": "EDBO", "edbo_sa": "EDBO-SA"}
PAIRS = [("dbo", "edbo"), ("edbo", "edbo_sa")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    os.makedirs(a.out, exist_ok=True)

    if (df["violations"] > 0).any():
        bad = df[df["violations"] > 0][["instance", "algo", "seed", "violations"]]
        print("WARNING: runs with hard-constraint violations:\n", bad.to_string(index=False), "\n")

    # ---- Table 12 ----
    rows = []
    for inst, g in df.groupby("instance"):
        for algo in ORDER:
            c = g[g["algo"] == algo]
            if c.empty:
                continue
            rows.append(dict(instance=inst, algorithm=LABEL[algo], runs=len(c), best=c["cost"].min(),
                             worst=c["cost"].max(), mean=round(c["cost"].mean(), 1), std=round(c["cost"].std(ddof=1), 1),
                             median=c["cost"].median(), cpu_s=round(c["cpu_s"].mean(), 1)))
    t12 = pd.DataFrame(rows)
    t12.to_csv(os.path.join(a.out, "table12_descriptive.csv"), index=False)
    print("Descriptive statistics of the final cost\n", t12.to_string(index=False), "\n")

    # ---- Table 13 ----
    rows = []
    for inst, g in df.groupby("instance"):
        piv = g.pivot(index="seed", columns="algo", values="cost")
        for first, second in PAIRS:
            if first not in piv or second not in piv:
                continue
            pair = piv[[first, second]].dropna()
            if len(pair) < 2:
                continue
            gain = 100.0 * (pair[first].mean() - pair[second].mean()) / pair[first].mean()
            try:
                p = wilcoxon(pair[first], pair[second]).pvalue
            except ValueError:          # all differences are zero
                p = float("nan")
            rows.append(dict(instance=inst, comparison=f"{LABEL[second]} vs {LABEL[first]}", pairs=len(pair),
                             mean_gain_pct=round(gain, 2), p_value=p))
    t13 = pd.DataFrame(rows)
    t13.to_csv(os.path.join(a.out, "table13_wilcoxon.csv"), index=False)
    print("Paired Wilcoxon signed-rank tests\n", t13.to_string(index=False))


if __name__ == "__main__":
    main()
