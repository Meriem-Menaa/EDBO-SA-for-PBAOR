"""Instance model: reads an XML instance of Ceschia & Schaerf (or-pas benchmark) with the semantics of the validator.

Facts taken from the C++ validator (or_pas_validator.cc):

* The validator evaluates 2*H days (REPEAT_PLANNING_HORIZON = 2); the master surgical schedule (MSS) is repeated with period H.
* `max_admission` missing  =>  max_admission = 2H - LoS.  A patient is *urgent* iff registration == admission and
  max_admission == admission; everybody else (including the patients already present) is *elective*.
* `preferred_capacity` missing => 6. The capacity preference costs 10/day only if preferred_capacity < room capacity.
* A *needed* feature missing in the room, a specialism at level None, or an age outside the department range make the
  room unavailable (hard). A *preferred* feature missing costs 20 per feature and day. Partial specialism: 20/day.
  Male-only / female-only room with the wrong gender: 50/day.
* Patients with a `room` attribute are already present: admitted on day 0, cannot be delayed.
"""
from __future__ import annotations

import datetime as dt
import math
import xml.etree.ElementTree as ET

import numpy as np

from .config import VALIDATOR_WEIGHTS as VW

POL = {"Any": 0, "MaleOnly": 1, "FemaleOnly": 2, "SameGender": 3}  # 3 = "D" room of the paper


class Pat:
    __slots__ = (
        "idx name age male spec reg A disc L risk M pref_cap r0 initial elective has_surg soff ulen needed preferred"
    ).split()


class Instance:
    def __init__(self, path: str):
        self.path = path
        root = ET.parse(path).getroot()
        hz = root.find("descriptor/Horizon")
        self.start = dt.date.fromisoformat(hz.get("start_day"))
        self.H = int(hz.get("num_days"))
        H = self.H

        def day(s: str) -> int:
            return (dt.date.fromisoformat(s) - self.start).days

        self.day = day

        # Validator horizon: REPEAT*H days with REPEAT = 2. If a stay ends later than that, the original validator aborts;
        # we then extend the repetition factor (MSS still repeated with period H).
        pats_el = root.find("patients")
        last = max(
            [day(e.get("discharge")) for e in pats_el]
            + [day(e.get("max_admission")) for e in pats_el if e.get("max_admission")]
            + [0]
        )
        self.repeat = max(2, math.ceil(last / H))
        self.ND = ND = self.repeat * H
        self.name = root.get("name")

        self.specs = [e.text for e in root.find("specialisms")]
        self.sidx = {s: i for i, s in enumerate(self.specs)}
        self.S = len(self.specs)
        self.feats = [e.text for e in root.find("features")]
        self.fidx = {f: i for i, f in enumerate(self.feats)}

        dep = {}
        for e in root.find("departments"):
            main_el, aux_el = e.find("main_specialisms"), e.find("aux_specialisms")
            dep[e.get("name")] = dict(
                main={x.text for x in (main_el if main_el is not None else [])},
                aux={x.text for x in (aux_el if aux_el is not None else [])},
                min_age=int(e.get("min_age") or 0),
                max_age=int(e.get("max_age") or 120),
            )

        self.rooms = []
        for i, e in enumerate(root.find("rooms")):
            fe = e.find("features")
            self.rooms.append(
                dict(
                    idx=i,
                    name=e.get("name"),
                    cap=int(e.get("capacity")),
                    dept=e.get("department"),
                    pol=POL.get(e.get("gender_policy"), 0),
                    feats=frozenset(x.text for x in fe) if fe is not None else frozenset(),
                )
            )
        self.R = len(self.rooms)
        self.ridx = {r["name"]: r["idx"] for r in self.rooms}
        self.cap = np.array([r["cap"] for r in self.rooms], np.int64)
        self.pol = np.array([r["pol"] for r in self.rooms], np.int64)
        self.beds = int(self.cap.sum())

        # treatment -> (specialism, surgery, OR length in minutes)
        self.tr = {
            t.get("name"): (t.get("specialism"), int(t.get("surgery") or 0), int(t.get("length") or 0))
            for t in root.find("treatments")
        }

        # MSS in minutes, repeated with period H over 2H days (validator: RepeatMSS)
        ors = root.find("or_slots")
        self.slot_len = int(ors.get("slot_length"))
        base = np.zeros((self.S, ND), np.int64)
        for d in ors:
            k = day(d.get("name"))
            for sa in d:
                base[self.sidx[sa.get("name")], k] = int(sa.get("number_or_slots")) * self.slot_len
        self.mss = base.copy()
        for t in range(H, ND):
            self.mss[:, t] = self.mss[:, t % H]
        self.admot = (self.mss // self.slot_len) * VW["adm_ot_per_slot"]  # admitted overtime per specialism / day
        self.tot = self.mss.sum(0)                                         # total OR minutes per day
        self.total_or_slots = int(self.mss[:, :H].sum())

        pats = []
        for i, e in enumerate(pats_el):
            p = Pat()
            p.idx, p.name, p.age = i, e.get("name"), int(e.get("age"))
            p.male = e.get("gender") == "Male"
            spec, _surg, ulen = self.tr[e.get("treatment")]
            p.spec = self.sidx[spec]
            p.reg, p.A, p.disc = day(e.get("registration")), day(e.get("admission")), day(e.get("discharge"))
            p.L = p.disc - p.A
            assert p.A >= p.reg >= 0 and p.disc > p.A, p.name
            p.risk = int(e.get("variability") or 0) != 0
            p.M = day(e.get("max_admission")) if e.get("max_admission") else ND - p.L
            p.pref_cap = int(e.get("preferred_capacity")) if e.get("preferred_capacity") else VW["default_pref_cap"]
            p.initial = e.get("room") is not None
            p.r0 = self.ridx[e.get("room")] if p.initial else -1
            p.elective = not (p.reg == p.A and p.M == p.A)
            sd = e.get("surgery_day")
            p.has_surg = sd is not None
            p.soff = (day(sd) - p.A) if sd else -1
            p.ulen = ulen if sd else 0
            props = e.find("room_properties")
            props = props if props is not None else []
            p.needed = frozenset(r.get("name") for r in props if r.get("type") == "needed")
            p.preferred = frozenset(r.get("name") for r in props if r.get("type") != "needed")
            pats.append(p)
        self.pat = pats
        self.n = len(pats)

        # patient x room daily cost (validator ComputePreprocessing); -1 = unavailable (hard)
        W = np.zeros((self.n, self.R), np.int64)
        for p in pats:
            sname = self.specs[p.spec]
            for r in self.rooms:
                d_ = dep[r["dept"]]
                c, ok = 0, True
                if p.needed - r["feats"]:
                    ok = False
                c += VW["prop"] * len(p.preferred - r["feats"])
                if p.pref_cap < r["cap"]:
                    c += VW["pref_cap"]
                if sname in d_["main"]:
                    pass
                elif sname in d_["aux"]:
                    c += VW["partial"]
                else:
                    ok = False
                if d_["min_age"] != 0 and p.age < d_["min_age"]:
                    ok = False
                if d_["max_age"] != 0 and p.age > d_["max_age"]:
                    ok = False
                if (r["pol"] == 1 and not p.male) or (r["pol"] == 2 and p.male):
                    c += VW["gender_fixed"]
                W[p.idx, r["idx"]] = c if ok else -1
        self.W = W
        for p in pats:
            assert (W[p.idx] >= 0).any(), f"{p.name}: no available room (the validator would print 'Infeasible')"
            assert p.A + p.L <= ND

    # ---- helpers used by the dynamic procedure and by the cost engine ----
    def known(self, d: int):
        """Patients registered on or before day d."""
        return [p for p in self.pat if p.reg <= d]

    def total_room_requests(self, pats):
        """Validator: patient-days inside the ORIGINAL horizon [0, H)."""
        return sum(max(0, min(p.disc, self.H) - max(p.A, 0)) for p in pats)

    def total_or_requests(self, pats):
        """Validator: every patient with a surgery day, urgent or not."""
        return sum(p.ulen for p in pats if p.has_surg)

    def __repr__(self):
        return (f"Instance({self.name!r}: {self.n} patients, {self.R} rooms, {self.S} specialisms, "
                f"H={self.H}, validator horizon={self.ND})")
