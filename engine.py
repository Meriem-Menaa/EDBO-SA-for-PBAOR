"""Numba kernels: validator-exact incremental cost engine, repair/decoding, scoring initialisation and the SA kernel.

The cost of a complete plan is a sum of *cell terms* (room x day, specialism x day, day) and *patient terms*.
The numeric constants below are the validator weights of Table 2 (see config.VALIDATOR_WEIGHTS); they are hard-coded
here because numba compiles them as constants.

Per-patient integer attributes are stored in the matrix PI (columns C_*), the scalars of the sub-problem in SCI:
    SCI = [d, ND, H, R, S, gender_prop]
"""
from __future__ import annotations

import math

import numpy as np

from ._jit import jit

C_L, C_MALE, C_RISK, C_ADM, C_SOFF, C_ULEN, C_EL, C_SPEC, C_A, C_DMIN, C_DMAX, C_PREV = range(12)


# ---------------------------------------------------------------------------------------------------------------------
# cell terms
# ---------------------------------------------------------------------------------------------------------------------
@jit
def _cell_room(r, t, occ, gm, gf, rl, cap, pol, H, lamrc, gp):
    o = occ[r, t]
    c = cap[r]
    v = 0.0
    if pol[r] == 3 and gm[r, t] > 0 and gf[r, t] > 0:
        if gp == 1:
            v += 50.0 * min(gm[r, t], gf[r, t])   # validator: proportional to the smaller gender group
        else:
            v += 50.0                              # once per room-day with both genders
    pot = o + rl[r, t]
    if t >= 1 and pot > c:
        v += 1.0 * (pot - c)                       # overcrowd risk (validator loops d = 1..ND-1)
    if t < H and o <= c:
        v -= 20.0 * o                              # idle-room term (original horizon only)
    if o > c:
        v += lamrc * (o - c)                       # search-only penalty (never reported)
    return v


@jit
def _cell_spec(s, t, orel, mss, admot, H, lamor):
    e = orel[s, t]
    m = mss[s, t]
    ao = admot[s, t]
    v = 0.0
    if e > m:
        x = e - m
        v += 3.0 * (x if x < ao else ao)
        if x > ao:
            v += lamor * (x - ao)
    if t < H:
        v -= 10.0 * (e if e < m else m)
    return v


@jit
def _cell_day(t, oral, tot, lamor):
    a = oral[t]
    m = tot[t]
    v = 0.0
    if a > m:
        x = a - m
        v += 3.0 * (x if x < 60 else 60)
        if x > 60:
            v += lamor * (x - 60)
    return v


# ---------------------------------------------------------------------------------------------------------------------
# state update / incremental evaluation
# ---------------------------------------------------------------------------------------------------------------------
@jit
def _apply(i, sg, r, y, PI, SCI, occ, gm, gf, rl, orel, oral):
    d0 = SCI[0]
    ND = SCI[1]
    fs = y if y > d0 else d0
    e = y + PI[i, C_L]
    for t in range(fs, e):
        occ[r, t] += sg
        if PI[i, C_MALE] == 1:
            gm[r, t] += sg
        else:
            gf[r, t] += sg
    if PI[i, C_RISK] == 1 and e < ND:
        rl[r, e] += sg
    if PI[i, C_ADM] == 0 and PI[i, C_SOFF] >= 0:
        t = y + PI[i, C_SOFF]
        oral[t] += sg * PI[i, C_ULEN]
        if PI[i, C_EL] == 1:
            orel[PI[i, C_SPEC], t] += sg * PI[i, C_ULEN]


@jit
def _pcost(i, r, y, PI, Wf, SCI):
    d0 = SCI[0]
    fs = y if y > d0 else d0
    e = y + PI[i, C_L]
    v = float(Wf[i, r] * (e - fs))
    pv = PI[i, C_PREV]
    if pv >= 0 and r != pv:
        v += 100.0
    if PI[i, C_ADM] == 0:
        v += 5.0 * (y - PI[i, C_A])
    return v


@jit
def _cells(i, r, y, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD):
    cap, pol, mss, admot, tot = IN
    d0 = SCI[0]
    ND = SCI[1]
    H = SCI[2]
    gp = SCI[5]
    fs = y if y > d0 else d0
    e = y + PI[i, C_L]
    v = 0.0
    for t in range(fs, e):
        if stR[r, t] != st:
            stR[r, t] = st
            v += _cell_room(r, t, occ, gm, gf, rl, cap, pol, H, LAM[0], gp)
    if PI[i, C_RISK] == 1 and e < ND:
        if stR[r, e] != st:
            stR[r, e] = st
            v += _cell_room(r, e, occ, gm, gf, rl, cap, pol, H, LAM[0], gp)
    if PI[i, C_ADM] == 0 and PI[i, C_SOFF] >= 0:
        t = y + PI[i, C_SOFF]
        s = PI[i, C_SPEC]
        if stS[s, t] != st:
            stS[s, t] = st
            v += _cell_spec(s, t, orel, mss, admot, H, LAM[1])
        if stD[t] != st:
            stD[t] = st
            v += _cell_day(t, oral, tot, LAM[1])
    return v


@jit
def _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral):
    cap, pol, mss, admot, tot = IN
    n = PI.shape[0]
    R = occ.shape[0]
    ND = occ.shape[1]
    S = orel.shape[0]
    H = SCI[2]
    gp = SCI[5]
    v = 0.0
    for i in range(n):
        v += _pcost(i, room[i], PI[i, C_A] + delta[i], PI, Wf, SCI)
    rcv = 0.0
    orv = 0.0
    for r in range(R):
        for t in range(ND):
            v += _cell_room(r, t, occ, gm, gf, rl, cap, pol, H, LAM[0], gp)
            if occ[r, t] > cap[r]:
                rcv += occ[r, t] - cap[r]
    for s in range(S):
        for t in range(ND):
            v += _cell_spec(s, t, orel, mss, admot, H, LAM[1])
            x = orel[s, t] - mss[s, t] - admot[s, t]
            if x > 0:
                orv += x
    for t in range(ND):
        v += _cell_day(t, oral, tot, LAM[1])
        x = oral[t] - tot[t] - 60
        if x > 0:
            orv += x
    return v, rcv, orv


@jit
def _feasible(i, r, y, PI, IN, SCI, occ, orel, oral):
    cap, pol, mss, admot, tot = IN
    d0 = SCI[0]
    fs = y if y > d0 else d0
    e = y + PI[i, C_L]
    for t in range(fs, e):
        if occ[r, t] >= cap[r]:
            return False
    if PI[i, C_ADM] == 0 and PI[i, C_SOFF] >= 0:
        t = y + PI[i, C_SOFF]
        u = PI[i, C_ULEN]
        if oral[t] + u > tot[t] + 60:
            return False
        if PI[i, C_EL] == 1 and orel[PI[i, C_SPEC], t] + u > mss[PI[i, C_SPEC], t] + admot[PI[i, C_SPEC], t]:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------------
# repair operator / decoding of a beetle position
# ---------------------------------------------------------------------------------------------------------------------
@jit
def _order(PI, delta):
    n = PI.shape[0]
    key = np.empty(n)
    for i in range(n):
        y = PI[i, C_A] + delta[i]
        key[i] = (0.0 if PI[i, C_ADM] == 1 else 1e7) + (0.0 if PI[i, C_DMAX] == PI[i, C_DMIN] else 1e6) + y * 1e3 + i
    return np.argsort(key)


@jit
def _repair_eval(room, delta, PI, Wf, CA, NC, IN, SCI, LAM, B):
    """Sequential insertion that keeps the decoded choice whenever it is feasible and otherwise moves the patient
    to the best feasible room / (later) admission day. Returns [cost, rc violation, or violation];
    room/delta are modified in place."""
    occ = B[0].copy()
    gm = B[1].copy()
    gf = B[2].copy()
    rl = B[3].copy()
    orel = B[4].copy()
    oral = B[5].copy()
    for idx in _order(PI, delta):
        i = idx
        r0 = room[i]
        d0_ = delta[i]
        placed = False
        lo = PI[i, C_DMIN]
        hi = PI[i, C_DMAX]
        for dd in range(d0_, hi + 1):
            y = PI[i, C_A] + dd
            if _feasible(i, r0, y, PI, IN, SCI, occ, orel, oral):
                room[i] = r0
                delta[i] = dd
                placed = True
                break
            for k in range(NC[i]):
                rr = CA[i, k]
                if rr != r0 and _feasible(i, rr, y, PI, IN, SCI, occ, orel, oral):
                    room[i] = rr
                    delta[i] = dd
                    placed = True
                    break
            if placed:
                break
        if not placed:
            for dd in range(lo, d0_):
                y = PI[i, C_A] + dd
                for k in range(NC[i]):
                    rr = CA[i, k]
                    if _feasible(i, rr, y, PI, IN, SCI, occ, orel, oral):
                        room[i] = rr
                        delta[i] = dd
                        placed = True
                        break
                if placed:
                    break
        _apply(i, 1, room[i], PI[i, C_A] + delta[i], PI, SCI, occ, gm, gf, rl, orel, oral)
    tv, rcv, orv = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    out = np.empty(3)
    out[0] = tv
    out[1] = rcv
    out[2] = orv
    return out


@jit
def _decode_eval(u, room, delta, PI, Wf, CA, NC, CP, IN, SCI, LAM, B):
    """u in [0,1]^(2n): first n coordinates = room rank, last n = admission delay. Decodes, repairs, evaluates and
    writes the repaired solution back into u (Lamarckian)."""
    n = PI.shape[0]
    for i in range(n):
        k = int(u[i] * NC[i])
        k = NC[i] - 1 if k > NC[i] - 1 else k
        room[i] = CA[i, k]
        span = PI[i, C_DMAX] - PI[i, C_DMIN] + 1
        kd = int(u[n + i] * span)
        kd = span - 1 if kd > span - 1 else kd
        delta[i] = PI[i, C_DMIN] + kd
    out = _repair_eval(room, delta, PI, Wf, CA, NC, IN, SCI, LAM, B)
    for i in range(n):
        span = PI[i, C_DMAX] - PI[i, C_DMIN] + 1
        u[i] = (CP[i, room[i]] + 0.5) / NC[i]
        u[n + i] = (delta[i] - PI[i, C_DMIN] + 0.5) / span
    return out


# ---------------------------------------------------------------------------------------------------------------------
# scoring initialisation
# ---------------------------------------------------------------------------------------------------------------------
@jit
def _scoring(noise, p_delay, seed, PI, Wf, CA, NC, IN, SCI, B):
    """Greedy scoring construction: base score 100, minus the room/patient mismatch cost, minus 50 when a D room already
    holds the other gender, minus 100 when an already-present patient would leave its room, minus an occupancy-rate
    term; rooms without a free bed are heavily penalised. Individual 0 of the population is noise-free."""
    cap, pol, mss, admot, tot = IN
    np.random.seed(seed)
    occ = B[0].copy()
    gm = B[1].copy()
    gf = B[2].copy()
    n = PI.shape[0]
    room = np.zeros(n, np.int64)
    delta = np.zeros(n, np.int64)
    for i in range(n):
        delta[i] = PI[i, C_DMIN]
    if p_delay > 0:
        for i in range(n):
            if PI[i, C_DMAX] > PI[i, C_DMIN] and np.random.random() < p_delay:
                delta[i] = PI[i, C_DMIN] + int(np.random.random() * (PI[i, C_DMAX] - PI[i, C_DMIN] + 1))
    key = np.empty(n)
    for i in range(n):
        key[i] = (
            (0.0 if PI[i, C_ADM] == 1 else 1e7)
            + (PI[i, C_A] + delta[i]) * 1e3
            + (np.random.random() if noise > 0 else 0.0) * 10
            + i * 1e-3
        )
    d0 = SCI[0]
    for i in np.argsort(key):
        y = PI[i, C_A] + delta[i]
        fs = y if y > d0 else d0
        e = y + PI[i, C_L]
        best = -1e18
        br = CA[i, 0]
        for k in range(NC[i]):
            r = CA[i, k]
            peak = 0
            for t in range(fs, e):
                if occ[r, t] > peak:
                    peak = occ[r, t]
            s = 100.0 - Wf[i, r] - 20.0 * peak / cap[r]
            if peak >= cap[r]:
                s -= 1000.0
            if pol[r] == 3:
                for t in range(fs, e):
                    if (gf[r, t] > 0 if PI[i, C_MALE] == 1 else gm[r, t] > 0):
                        s -= 50.0
                        break
            if PI[i, C_PREV] >= 0 and r != PI[i, C_PREV]:
                s -= 100.0
            if noise > 0:
                s += np.random.normal() * noise
            if s > best:
                best = s
                br = r
        room[i] = br
        for t in range(fs, e):
            occ[br, t] += 1
            if PI[i, C_MALE] == 1:
                gm[br, t] += 1
            else:
                gf[br, t] += 1
    return room, delta


# ---------------------------------------------------------------------------------------------------------------------
# Phase II: simulated annealing with the Ceschia-Schaerf composite neighbourhood
# ---------------------------------------------------------------------------------------------------------------------
@jit
def _sa(room, delta, PI, Wf, CA, NC, CP, IN, SCI, LAM, B, prm, seed):
    """SA with the moves CR (change room), SR (swap rooms of two overlapping patients), ShA (shift admission) and
    SwA (swap admissions), with delta evaluation. Improving and sideways moves are always accepted; worsening moves
    with probability exp(-dE/T). T <- alpha*T after `per_temp` iterations; stop when T <= Tmin.
    prm = [T0, Tmin, alpha, per_temp, max_iters, pCR, pSR, pShA].
    Returns best room/delta, best cost, current cost, recomputed cost, iterations, accepted, accepted-worse, final T."""
    np.random.seed(seed)
    cap, pol, mss, admot, tot = IN
    n = PI.shape[0]
    R = B[0].shape[0]
    ND = B[0].shape[1]
    S = B[4].shape[0]
    d0 = SCI[0]
    occ = B[0].copy()
    gm = B[1].copy()
    gf = B[2].copy()
    rl = B[3].copy()
    orel = B[4].copy()
    oral = B[5].copy()
    stR = np.zeros((R, ND), np.int64)
    stS = np.zeros((S, ND), np.int64)
    stD = np.zeros(ND, np.int64)
    st = 0
    for i in range(n):
        _apply(i, 1, room[i], PI[i, C_A] + delta[i], PI, SCI, occ, gm, gf, rl, orel, oral)
    cur, _a, _b = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    best = cur
    broom = room.copy()
    bdelta = delta.copy()
    pend = np.where(PI[:, C_ADM] == 0)[0]
    npend = len(pend)
    T = prm[0]
    it = 0
    acc = 0
    accw = 0
    max_it = int(prm[4])
    per = int(prm[3])
    pCR = prm[5]
    pSR = prm[5] + prm[6]
    pSh = prm[5] + prm[6] + prm[7]
    while T > prm[1] and it < max_it:
        for _rep in range(per):
            if it >= max_it:
                break
            it += 1
            mv = np.random.random()
            typ = -1
            i = int(np.random.random() * n)
            j = -1
            ri = room[i]
            yi = PI[i, C_A] + delta[i]
            rj = 0
            yj = 0
            nri = ri
            nyi = yi
            nrj = 0
            nyj = 0
            if mv < pCR:                                                    # CR: change room
                if NC[i] >= 2:
                    k = int(np.random.random() * (NC[i] - 1))
                    cp = CP[i, ri]
                    if k >= cp:
                        k += 1
                    nri = CA[i, k]
                    typ = 0
            elif mv < pSR:                                                  # SR: swap rooms of two overlapping patients
                j = int(np.random.random() * n)
                if j != i:
                    rj = room[j]
                    yj = PI[j, C_A] + delta[j]
                    fsi = yi if yi > d0 else d0
                    fsj = yj if yj > d0 else d0
                    if rj != ri and fsi < yj + PI[j, C_L] and fsj < yi + PI[i, C_L] and CP[i, rj] >= 0 and CP[j, ri] >= 0:
                        nri = rj
                        nrj = ri
                        nyi = yi
                        nyj = yj
                        typ = 1
            elif mv < pSh:                                                  # ShA: shift admission day
                if npend > 0:
                    i = pend[int(np.random.random() * npend)]
                    ri = room[i]
                    yi = PI[i, C_A] + delta[i]
                    nri = ri
                    span = PI[i, C_DMAX] - PI[i, C_DMIN] + 1
                    if span >= 2:
                        k = int(np.random.random() * (span - 1))
                        cd = delta[i] - PI[i, C_DMIN]
                        if k >= cd:
                            k += 1
                        nyi = PI[i, C_A] + PI[i, C_DMIN] + k
                        typ = 2
            else:                                                           # SwA: swap admission days (and rooms)
                if npend >= 2:
                    i = pend[int(np.random.random() * npend)]
                    j = pend[int(np.random.random() * npend)]
                    if i != j:
                        ri = room[i]
                        rj = room[j]
                        yi = PI[i, C_A] + delta[i]
                        yj = PI[j, C_A] + delta[j]
                        di = yj - PI[i, C_A]
                        dj = yi - PI[j, C_A]
                        if (yi != yj and PI[i, C_DMIN] <= di <= PI[i, C_DMAX] and PI[j, C_DMIN] <= dj <= PI[j, C_DMAX]
                                and CP[i, rj] >= 0 and CP[j, ri] >= 0):
                            nri = rj
                            nrj = ri
                            nyi = yj
                            nyj = yi
                            typ = 3
            if typ < 0:
                continue
            two = typ == 1 or typ == 3
            st += 1
            before = _cells(i, ri, yi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            before += _cells(i, nri, nyi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            dp = _pcost(i, nri, nyi, PI, Wf, SCI) - _pcost(i, ri, yi, PI, Wf, SCI)
            if two:
                before += _cells(j, rj, yj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
                before += _cells(j, nrj, nyj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
                dp += _pcost(j, nrj, nyj, PI, Wf, SCI) - _pcost(j, rj, yj, PI, Wf, SCI)
            _apply(i, -1, ri, yi, PI, SCI, occ, gm, gf, rl, orel, oral)
            _apply(i, 1, nri, nyi, PI, SCI, occ, gm, gf, rl, orel, oral)
            if two:
                _apply(j, -1, rj, yj, PI, SCI, occ, gm, gf, rl, orel, oral)
                _apply(j, 1, nrj, nyj, PI, SCI, occ, gm, gf, rl, orel, oral)
            st += 1
            after = _cells(i, ri, yi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            after += _cells(i, nri, nyi, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            if two:
                after += _cells(j, rj, yj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
                after += _cells(j, nrj, nyj, st, PI, IN, SCI, LAM, occ, gm, gf, rl, orel, oral, stR, stS, stD)
            dE = dp + (after - before)
            if dE <= 0.0 or np.random.random() < math.exp(-dE / T):
                room[i] = nri
                delta[i] = nyi - PI[i, C_A]
                if two:
                    room[j] = nrj
                    delta[j] = nyj - PI[j, C_A]
                cur += dE
                acc += 1
                if dE > 0:
                    accw += 1
                if cur < best - 1e-9:
                    best = cur
                    broom[:] = room
                    bdelta[:] = delta
            else:
                _apply(i, -1, nri, nyi, PI, SCI, occ, gm, gf, rl, orel, oral)
                _apply(i, 1, ri, yi, PI, SCI, occ, gm, gf, rl, orel, oral)
                if two:
                    _apply(j, -1, nrj, nyj, PI, SCI, occ, gm, gf, rl, orel, oral)
                    _apply(j, 1, rj, yj, PI, SCI, occ, gm, gf, rl, orel, oral)
        T *= prm[2]
    chk, _a, _b = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    return broom, bdelta, best, cur, chk, it, acc, accw, T


@jit
def _full_eval_plan(room, delta, PI, Wf, IN, SCI, LAM, B):
    """Evaluate an arbitrary (room, delta) assignment without repair (used by the fidelity tests)."""
    occ = B[0].copy()
    gm = B[1].copy()
    gf = B[2].copy()
    rl = B[3].copy()
    orel = B[4].copy()
    oral = B[5].copy()
    for i in range(PI.shape[0]):
        _apply(i, 1, room[i], PI[i, C_A] + delta[i], PI, SCI, occ, gm, gf, rl, orel, oral)
    out = np.empty(3)
    tv, rcv, orv = _total_from_state(PI, Wf, IN, SCI, LAM, room, delta, occ, gm, gf, rl, orel, oral)
    out[0] = tv
    out[1] = rcv
    out[2] = orv
    return out
