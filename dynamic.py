"""Dynamic procedure (Algorithm 4 / 5 of the paper).

    for d in 0 .. H-1:
        InsertPatients(d)     # patients with registration <= d become known
        Solve(d)              # scoring init -> EDBO (Phase I) -> SA (Phase II) on the whole 2H-day plan of the known patients
        UpdateSolution(d)     # patients admitted on d become initial (frozen), discharged patients disappear

The room chosen on day d is frozen for every patient present on day d; pending patients keep being re-optimised
until they are admitted. After the last solve the remaining days of the plan (including the extended half of the
validator horizon) are those of the last solution, so the cost of the last solve is the cost of the realised plan.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import SearchParams
from .edbo import edbo
from .instance import Instance
from .subproblem import SubProblem


def init_state(inst: Instance):
    state = {p.idx: dict(status="admitted", y=p.A) if p.initial else dict(status="pending", y=None) for p in inst.pat}
    return state, {p.idx: {} for p in inst.pat}


def run_dynamic(inst: Instance, prm: SearchParams, seed: int = 0, verbose: bool = True):
    """Runs the full dynamic procedure. Returns (plan, info) where plan[p.idx] = dict(y=admission day, rooms={day: room})."""
    rng = np.random.default_rng(seed)
    state, hist = init_state(inst)
    logs = []
    t0 = time.time()
    last = None
    for d in range(inst.H):
        ts = time.time()
        sp = SubProblem(inst, d, state, hist, gender_prop=prm.gender_prop)
        if sp.n == 0:
            logs.append(dict(day=d, known=len(inst.known(d)), variable=0, cost=np.nan, edbo_cost=np.nan, sec=0.0))
            continue

        # Phase I
        room, delta, f1, info = edbo(sp, prm, rng, seed * 100003 + d * 1009)
        # Phase II
        if prm.use_sa and bool(sp.free.any()):
            room2, delta2, f2, sinfo = sp.sa(room, delta, prm, seed * 7919 + d)
        else:
            room2, delta2, f2, sinfo = room, delta, f1, dict(iters=0, accepted=0, accepted_worse=0, T_end=prm.T0)
        if f2 > f1:
            room2, delta2, f2 = room, delta, f1

        logs.append(dict(
            day=d, known=len(inst.known(d)), variable=sp.n, init_cost=info["f_init"], edbo_cost=f1, cost=f2,
            edbo_evals=info["nev"], cx_h=info["cx_h"], cx_v=info["cx_v"],
            sa_iters=sinfo["iters"], sa_acc=sinfo["accepted"], sa_acc_worse=sinfo["accepted_worse"],
            sec=time.time() - ts))
        if verbose:
            print(f"day {d}: known={logs[-1]['known']:3d} movable={sp.n:3d}  init={info['f_init']:10.1f}  "
                  f"EDBO={f1:10.1f}  SA={f2:10.1f}  ({logs[-1]['sec']:.1f}s)", flush=True)

        # ---- UpdateSolution(d) ----
        for k, pid in enumerate(sp.pid):
            st = state[pid]
            y = int(sp.A[k] + delta2[k])
            r = int(room2[k])
            if st["status"] == "admitted":
                hist[pid][d] = r
            elif y == d:
                st.update(status="admitted", y=y)
                hist[pid][d] = r
            else:
                st["plan"] = (y, r)
        last = (sp, room2, delta2, f2)

        # ---- last day: write the tail of the plan (days >= d) from the last solution ----
        if d == inst.H - 1:
            for k, pid in enumerate(sp.pid):
                p = inst.pat[pid]
                y = int(sp.A[k] + delta2[k])
                r = int(room2[k])
                st = state[pid]
                if st["status"] != "admitted":
                    st.update(status="admitted", y=y)
                for t in range(max(y, d), y + p.L):
                    hist[pid][t] = r

    plan = {p.idx: dict(y=state[p.idx]["y"], rooms=dict(hist[p.idx])) for p in inst.pat}
    final_cost = last[3] if last is not None else float("nan")
    return plan, dict(last=last, logs=pd.DataFrame(logs), seconds=time.time() - t0, final_cost=final_cost)
