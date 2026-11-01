#!/usr/bin/env python
"""Solve one instance with one algorithm and one seed, export the solution XML and validate it.

Examples
--------
    python scripts/solve.py data/instances/or_pas_dept2_long00.xml --algo edbo_sa --seed 1
    python scripts/solve.py tests/data/toy_instance.xml --algo dbo --seed 3 --set N=30 --set T_max=20
    python scripts/solve.py <instance.xml> --cpp-src or_pas_validator.cc      # also run the original C++ validator
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from dpbaor import ALGORITHMS, Instance, build_cpp_validator, evaluate_plan, make_params, parse_overrides, run_dynamic  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instance", help="XML instance (or-pas benchmark format)")
    ap.add_argument("--algo", choices=sorted(ALGORITHMS), default="edbo_sa",
                    help="dbo = standard DBO, edbo = DBO + crossover, edbo_sa = hybrid EDBO-SA (default)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE",
                    help="override a SearchParams field, e.g. --set N=60 --set roles=15,15,35,35")
    ap.add_argument("--cpp-src", default=None, help="or_pas_validator.cc: compile and run the original C++ validator")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    inst = Instance(a.instance)
    prm = make_params(a.algo, **parse_overrides(a.overrides))
    print(inst)
    print(f"algorithm={a.algo} seed={a.seed} N={prm.N} T_max={prm.T_max} roles={prm.roles} "
          f"cx_on={prm.cx_on} use_sa={prm.use_sa} T0={prm.T0} Tmin={prm.Tmin} alpha={prm.alpha} per_temp={prm.per_temp}",
          flush=True)

    cpu0, t0 = time.process_time(), time.time()
    plan, info = run_dynamic(inst, prm, seed=a.seed, verbose=not a.quiet)
    cpu, wall = time.process_time() - cpu0, time.time() - t0

    sol_dir = os.path.join(a.out, "solutions")
    cpp = build_cpp_validator(a.cpp_src, os.path.join(a.out, "or_pas_validator")) if a.cpp_src else None
    ev = evaluate_plan(inst, plan, sol_dir, tag=f"{a.algo}-s{a.seed}", cpp_exe=cpp, gender_prop=prm.gender_prop)

    print(f"\ncost of the last daily solve (engine)    : {info['final_cost']:.1f}")
    print(f"cost of the realised plan (validator port): {ev['py']['total']}   violations={ev['py']['violations']}")
    if ev["cpp"]:
        print(f"cost of the realised plan (C++ validator) : {ev['cpp'].get('total')}   violations={ev['cpp'].get('violations')}")
    print("cost components:", ev["py"]["comps"])
    bad = {k: v for k, (v, _rule) in ev["hard"].items() if v}
    print("hard-constraint violations:", bad or "none")
    if abs(info["final_cost"] - ev["py"]["total"]) > 1e-6:
        print("WARNING: engine cost and validator cost differ (the cost model flags may not match, see README)")
    print(f"CPU {cpu:.1f}s  wall {wall:.1f}s  solution: {ev['path']}")

    os.makedirs(a.out, exist_ok=True)
    stem = f"{inst.name}-{a.algo}-s{a.seed}"
    info["logs"].to_csv(os.path.join(a.out, f"{stem}-daily.csv"), index=False)
    with open(os.path.join(a.out, f"{stem}-summary.json"), "w") as f:
        json.dump(dict(instance=inst.name, algo=a.algo, seed=a.seed, cost=ev["py"]["total"],
                       violations=ev["py"]["violations"], comps=ev["py"]["comps"], cpu_s=cpu, wall_s=wall,
                       overrides=a.overrides), f, indent=2)


if __name__ == "__main__":
    main()
