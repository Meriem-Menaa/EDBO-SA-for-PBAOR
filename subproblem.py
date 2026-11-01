"""Daily sub-problem of the dynamic procedure.

On day d the sub-problem is the *whole 2H-day plan* of the patients known on day d. Everything already frozen (the past
days of every patient) lives in baseline arrays; only the patients that can still move are decision variables, so the
sub-problem cost is the validator cost of the plan and the cost of the last daily solve is the cost of the realised plan.

Encoding of a solution (EDBO): u in [0,1]^(2n), one coordinate per movable patient for the room (index in the list of
suitable rooms sorted by their daily cost W[p, r]) and one for the admission delay.
"""
from __future__ import annotations

import numpy as np

from .config import LAM_OR, LAM_RC, VALIDATOR_WEIGHTS as VW, SearchParams
from .engine import (
    C_A, C_ADM, C_DMAX, C_DMIN,
    _decode_eval, _full_eval_plan, _sa, _scoring,
)
from .instance import Instance


class SubProblem:
    def __init__(self, inst: Instance, d: int, state: dict, hist: dict, lam=(LAM_RC, LAM_OR),
                 known=None, gender_prop: bool = True):
        self.inst, self.day = inst, d
        R, S, ND, H = inst.R, inst.S, inst.ND, inst.H
        occ0 = np.zeros((R, ND), np.int64)
        gm0 = np.zeros((R, ND), np.int64)
        gf0 = np.zeros((R, ND), np.int64)
        rl0 = np.zeros((R, ND), np.int64)
        orel0 = np.zeros((S, ND), np.int64)
        oral0 = np.zeros(ND, np.int64)
        const = 0.0
        var = []
        known = inst.known(d) if known is None else known

        # ---- frozen part: past days of the patients already admitted ----
        for p in known:
            st = state[p.idx]
            h = hist[p.idx]
            if st["status"] == "admitted":
                y = st["y"]
                e = y + p.L
                for t in range(y, min(e, d)):
                    r = h[t]
                    occ0[r, t] += 1
                    (gm0 if p.male else gf0)[r, t] += 1
                    const += inst.W[p.idx, r]
                    prev = h[t - 1] if t > y else (p.r0 if (p.initial and t == 0) else -1)
                    if prev >= 0 and prev != r:
                        const += VW["transfer"]
                const += VW["delay"] * (y - p.A)
                if p.has_surg:
                    s_ = y + p.soff
                    oral0[s_] += p.ulen
                    if p.elective:
                        orel0[p.spec, s_] += p.ulen
                if e <= d:
                    if p.risk and e < ND:
                        rl0[h[e - 1], e] += 1
                else:
                    var.append(p)
            else:
                var.append(p)

        self.var = var
        n = self.n = len(var)
        self.const = (
            const
            + VW["idle_room"] * min(inst.total_room_requests(known), inst.beds * H)
            + VW["idle_or"] * min(inst.total_or_requests(known), inst.total_or_slots)
        )

        # ---- free part: movable patients ----
        PI = np.zeros((n, 12), np.int64)
        cands = []
        for k, p in enumerate(var):
            st = state[p.idx]
            adm = st["status"] == "admitted"
            if adm:
                dmin = dmax = st["y"] - p.A
                prev = hist[p.idx][d - 1] if (d - 1) in hist[p.idx] and d - 1 >= st["y"] else (p.r0 if p.initial else -1)
            else:
                dmin = max(0, d - p.A)
                dmax = min(p.M, ND - p.L) - p.A
                dmax = max(dmax, dmin)
                dmax = min(dmax, ND - p.L - p.A)
                dmin = min(dmin, dmax)
                prev = -1
            PI[k] = [p.L, int(p.male), int(p.risk), int(adm), p.soff if p.has_surg else -1, p.ulen,
                     int(p.elective), p.spec, p.A, dmin, dmax, prev]
            ok = np.where(inst.W[p.idx] >= 0)[0]
            cands.append(sorted(ok.tolist(), key=lambda r: (inst.W[p.idx, r], r)))  # best rooms first -> index = quality rank
        K = max([len(c) for c in cands] + [1])
        CA = np.zeros((n, K), np.int64)
        NC = np.zeros(n, np.int64)
        CP = -np.ones((n, R), np.int64)
        for k, c in enumerate(cands):
            NC[k] = len(c)
            CA[k, : len(c)] = c
            CA[k, len(c):] = c[0]
            for q, r in enumerate(c):
                CP[k, r] = q
        self.PI, self.CA, self.NC, self.CP = PI, CA, NC, CP
        self.Wf = inst.W[[p.idx for p in var]] if n else np.zeros((0, R), np.int64)
        self.IN = (inst.cap, inst.pol, inst.mss, inst.admot, inst.tot)
        self.SCI = np.array([d, ND, H, R, S, int(gender_prop)], np.int64)
        self.LAM = np.array(lam, np.float64)
        self.B = (occ0, gm0, gf0, rl0, orel0, oral0)
        self.pid = np.array([p.idx for p in var], np.int64)
        self.A = PI[:, C_A]
        self.adm = PI[:, C_ADM] == 1
        self.free = (
            np.concatenate([NC > 1, PI[:, C_DMAX] > PI[:, C_DMIN]]) if n else np.zeros(0, bool)
        )
        self.nev = 0
        self._room = np.zeros(n, np.int64)
        self._delta = np.zeros(n, np.int64)

    # ---- helpers ------------------------------------------------------------------------------------------------
    def y(self, delta):
        return self.A + delta

    def encode(self, room, delta):
        n = self.n
        u = np.empty(2 * n)
        u[:n] = (self.CP[np.arange(n), room] + 0.5) / self.NC
        u[n:] = (delta - self.PI[:, C_DMIN] + 0.5) / (self.PI[:, C_DMAX] - self.PI[:, C_DMIN] + 1)
        return u

    def eval_u(self, u):
        """decode -> repair -> evaluate; u is rewritten with the repaired solution (Lamarckian).
        Returns the validator cost (+ search penalties if infeasible)."""
        self.nev += 1
        out = _decode_eval(u, self._room, self._delta, self.PI, self.Wf, self.CA, self.NC, self.CP,
                           self.IN, self.SCI, self.LAM, self.B)
        return out[0] + self.const

    def decode(self, u):
        room = np.zeros(self.n, np.int64)
        delta = np.zeros(self.n, np.int64)
        _decode_eval(u.copy(), room, delta, self.PI, self.Wf, self.CA, self.NC, self.CP,
                     self.IN, self.SCI, self.LAM, self.B)
        return room, delta

    def scoring(self, noise, p_delay, seed):
        return _scoring(noise, p_delay, seed, self.PI, self.Wf, self.CA, self.NC, self.IN, self.SCI, self.B)

    def plan_eval(self, room, delta):
        out = _full_eval_plan(np.asarray(room, np.int64), np.asarray(delta, np.int64),
                              self.PI, self.Wf, self.IN, self.SCI, self.LAM, self.B)
        return out[0] + self.const, out[1], out[2]

    # ---- Phase II -----------------------------------------------------------------------------------------------
    def sa(self, room, delta, prm: SearchParams, seed: int):
        m = prm.sa_moves
        tot = sum(m.values())
        max_it = prm.sa_max_iters if prm.sa_max_iters is not None else 10 ** 12
        arr = np.array([prm.T0, prm.Tmin, prm.alpha, prm.per_temp, max_it,
                        m["CR"] / tot, m["SR"] / tot, m["ShA"] / tot], np.float64)
        br, bd, best, cur, chk, it, acc, accw, T = _sa(
            np.array(room, np.int64), np.array(delta, np.int64), self.PI, self.Wf, self.CA, self.NC, self.CP,
            self.IN, self.SCI, self.LAM, self.B, arr, seed)
        assert abs(cur - chk) < 1e-6 * max(1, abs(chk)), f"delta-evaluation drift: {cur} vs {chk}"
        return br, bd, best + self.const, dict(iters=it, accepted=acc, accepted_worse=accw, T_end=T)
