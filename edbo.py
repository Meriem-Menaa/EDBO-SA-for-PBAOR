"""Phase I: (Enhanced) Dung Beetle Optimizer.

Standard DBO (Algorithm 3, Table 3): four agent types -- ball-rolling beetles, brood balls, small beetles and thieves.
Enhanced DBO (EDBO): standard DBO + horizontal and vertical crossover (Sect. 5.3). `SearchParams.cx_on = False`
gives the standard DBO.

* Initial population: scoring heuristic (individual 0 noise-free, the others with Gaussian noise and random delays).
* Every decoded position goes through the repair operator and is written back (Lamarckian), so the continuous search
  explores feasible plans.
* The best-so-far solution is kept outside the population, so the unconditional replacement of the crossover can
  never lose it.
"""
from __future__ import annotations

import numpy as np

from .config import SearchParams
from .subproblem import SubProblem


def edbo(sp: SubProblem, prm: SearchParams, rng: np.random.Generator, seed0: int):
    """Returns (room, delta, best_cost, info)."""
    n, D, N = sp.n, 2 * sp.n, prm.N
    free = sp.free
    log = dict(cx_h=0, cx_v=0, gens=0)

    # ---- initial population -------------------------------------------------------------------------------------
    pop = np.empty((N, D))
    fit = np.empty(N)
    for j in range(N):
        r, dl = sp.scoring(0.0 if j == 0 else prm.init_noise, 0.0 if j == 0 else prm.init_delay_prob, seed0 + j)
        u = sp.encode(r, dl)
        fit[j] = sp.eval_u(u)
        pop[j] = u
    gi = int(np.argmin(fit))
    Xg, fg = pop[gi].copy(), fit[gi]
    f_init = fg

    # ---- agent roles --------------------------------------------------------------------------------------------
    cnt = np.array(prm.roles, float)
    cnt = np.floor(cnt / cnt.sum() * N).astype(int)
    cnt[3] += N - cnt.sum()
    b1, b2, b3 = cnt[0], cnt[0] + cnt[1], cnt[0] + cnt[1] + cnt[2]
    roll, brood, small, thief = range(0, b1), range(b1, b2), range(b2, b3), range(b3, N)
    prev = pop.copy()

    def clip(u, ref):
        return np.where(free, np.clip(u, 0.0, 1.0), ref)

    def ev(u):
        """Evaluates (and repairs) u in place, tracks the best-so-far."""
        nonlocal Xg, fg
        f = sp.eval_u(u)
        if f < fg:
            Xg, fg = u.copy(), f
        return f

    def dbo_move(j, u):
        u = clip(u, pop[j])
        f = ev(u)
        if f < fit[j]:
            pop[j], fit[j] = u, f

    if not prm.use_edbo or not free.any():
        return sp.decode(Xg) + (fg, dict(f_init=f_init, nev=sp.nev, **log))

    # ---- main loop ----------------------------------------------------------------------------------------------
    for t in range(prm.T_max):
        Rt = 1 - t / prm.T_max
        Xl = pop[int(np.argmin(fit))].copy()   # local best
        Xw = pop[int(np.argmax(fit))].copy()   # worst
        cur = pop.copy()

        # ball-rolling beetles (Algorithms 1 and 3)
        for j in roll:
            if rng.random() < 1 - prm.p_dance:
                al = 1.0 if rng.random() > prm.lam else -1.0
                u = cur[j] + al * prm.k * prev[j] + prm.b * np.abs(cur[j] - Xw)
            else:
                th = rng.uniform(0, np.pi)
                u = cur[j] + np.tan(th) * np.abs(cur[j] - prev[j]) if th not in (0.0, np.pi / 2, np.pi) else cur[j]
            dbo_move(j, u)

        # brood balls
        lb, ub = np.maximum(Xl * (1 - Rt), 0), np.minimum(Xl * (1 + Rt), 1)
        for j in brood:
            dbo_move(j, Xl + rng.normal() * (cur[j] - lb) + rng.random(D) * (cur[j] - ub))

        # small beetles
        lbb, ubb = np.maximum(Xg * (1 - Rt), 0), np.minimum(Xg * (1 + Rt), 1)
        for j in small:
            dbo_move(j, cur[j] + rng.normal() * (cur[j] - lbb) + rng.random(D) * (cur[j] - ubb))

        # thieves
        for j in thief:
            dbo_move(j, Xg + prm.S * rng.normal(size=D) * (np.abs(cur[j] - Xl) + np.abs(cur[j] - Xg)))

        prev = cur

        if prm.cx_on:
            # ---------- horizontal crossover ----------
            if prm.cx_select == "sequential":
                firsts = [next((j for j in range(N) if rng.random() <= prm.p_cx_h), None)]
            else:
                firsts = [j for j in range(N) if rng.random() <= prm.p_cx_h]
            for p1 in firsts:
                if p1 is None:
                    continue
                p2 = int(rng.choice([j for j in range(N) if j != p1]))
                A_, B_ = pop[p1], pop[p2]
                e1, e2, c1, c2 = rng.random(4)
                m1, m2 = rng.random(D) < 0.5, rng.random(D) < 0.5
                o1 = np.where(m1, e1 * A_ + (1 - e1) * B_ + c1 * (A_ - B_), A_)
                o2 = np.where(m2, e2 * B_ + (1 - e2) * A_ + c2 * (B_ - A_), B_)
                o1, o2 = clip(o1, A_), clip(o2, B_)
                f1, f2 = ev(o1), ev(o2)
                log["cx_h"] += 1
                bo, bf = (o1, f1) if f1 <= f2 else (o2, f2)
                if prm.cx_replace == "thesis" or bf < fit[p1]:
                    pop[p1], fit[p1] = bo, bf

            # ---------- vertical crossover (two dimensions of the same kind) ----------
            if prm.cx_select == "sequential":
                firsts = [next((j for j in range(N) if rng.random() <= prm.p_cx_v), None)]
            else:
                firsts = [j for j in range(N) if rng.random() <= prm.p_cx_v]
            kinds = [np.where(free[:n])[0], n + np.where(free[n:])[0]]
            kinds = [k for k in kinds if len(k) >= 2]
            for j in firsts:
                if j is None or not kinds:
                    continue
                kd = kinds[int(rng.integers(len(kinds)))]
                k1, k2 = rng.choice(kd, 2, replace=False)
                u = pop[j].copy()
                e = rng.random()
                u[k1] = e * u[k1] + (1 - e) * u[k2]
                u = clip(u, pop[j])
                f = ev(u)
                log["cx_v"] += 1
                if prm.cx_replace == "thesis" or f < fit[j]:
                    pop[j], fit[j] = u, f
        log["gens"] += 1

    return sp.decode(Xg) + (fg, dict(f_init=f_init, nev=sp.nev, **log))
