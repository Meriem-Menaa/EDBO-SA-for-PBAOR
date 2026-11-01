#!/usr/bin/env python
"""Independent runs of the three algorithms (Sect. 5.4): Standard DBO, EDBO and hybrid EDBO-SA, seeds 1..30 by default.

The same seed is used by the three algorithms, so the comparison is paired. Each run writes one row to the CSV as soon
as it finishes; if the file already exists the runs already present are skipped, so an interrupted experiment can simply
be relaunched with the same command (resume).

Cost  = final cost of the realised plan recomputed by the validator port on the exported XML.
CPU   = process time of the complete dynamic run (all daily solves), validation excluded.

Example
-------
    python scripts/run_experiments.py \
        --instances data/instances/or_pas_dept2_short00.xml data/instances/or_pas_dept2_long00.xml \
        --algos dbo edbo edbo_sa --seeds 1-30 --workers 4 --out results/runs.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

FIELDS = ["instance", "algo", "seed", "cost", "violations", "cpu_s", "wall_s",
          "PRC", "Gender_D", "Transfer", "Delay", "Risk", "IdleRoom", "IdleOR", "Overtime"]


def parse_seeds(spec: str):
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def _job(args):
    inst_path, algo, seed, overrides, sol_dir = args
    from dpbaor import Instance, evaluate_plan, make_params, run_dynamic   # imported in the worker

    inst = Instance(inst_path)
    prm = make_params(algo, **overrides)
    cpu0, t0 = time.process_time(), time.time()
    plan, _info = run_dynamic(inst, prm, seed=seed, verbose=False)
    cpu, wall = time.process_time() - cpu0, time.time() - t0
    ev = evaluate_plan(inst, plan, sol_dir, tag=f"{algo}-s{seed}", gender_prop=prm.gender_prop)
    row = dict(instance=os.path.splitext(os.path.basename(inst_path))[0], algo=algo, seed=seed,
               cost=ev["py"]["total"], violations=ev["py"]["violations"],
               cpu_s=round(cpu, 2), wall_s=round(wall, 2))
    row.update(ev["py"]["comps"])
    return row


def main():
    from dpbaor import ALGORITHMS, parse_overrides

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", nargs="+", required=True, help="one or more XML instances")
    ap.add_argument("--algos", nargs="+", default=["dbo", "edbo", "edbo_sa"], choices=sorted(ALGORITHMS))
    ap.add_argument("--seeds", default="1-30", help="e.g. 1-30 or 1,2,5")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default="results/runs.csv")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()

    overrides = parse_overrides(a.overrides)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    sol_dir = os.path.join(out_dir, "solutions")

    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["instance"], r["algo"], int(r["seed"])))

    jobs = []
    for path in a.instances:
        stem = os.path.splitext(os.path.basename(path))[0]
        for seed in parse_seeds(a.seeds):
            for algo in a.algos:
                if (stem, algo, seed) not in done:
                    jobs.append((path, algo, seed, overrides, sol_dir))
    print(f"{len(jobs)} runs to do ({len(done)} already in {a.out}), {a.workers} workers", flush=True)
    if not jobs:
        return

    new_file = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, ProcessPoolExecutor(max_workers=a.workers) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futs = {ex.submit(_job, j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:   # keep going: the failed run is simply missing from the CSV and will be redone on resume
                print(f"[{k}/{len(jobs)}] FAILED {os.path.basename(j[0])} {j[1]} seed={j[2]}: {exc!r}", flush=True)
                continue
            w.writerow(row)
            f.flush()
            print(f"[{k}/{len(jobs)}] {row['instance']} {row['algo']:8s} seed={row['seed']:2d} cost={row['cost']} "
                  f"viol={row['violations']} cpu={row['cpu_s']}s", flush=True)


if __name__ == "__main__":
    main()
