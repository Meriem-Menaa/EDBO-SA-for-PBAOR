"""Independent evaluation of a *complete* plan.

Three evaluators exist:
  1. the incremental engine used by the search (engine.py);
  2. `validator_py`, a loop-by-loop Python port of PASU_Manager::ComputeCost of the validator, that reads the exported XML
     exactly as ReadSolution does;
  3. the original C++ validator (optional, needs g++ and libxml++-2.6): see `build_cpp_validator` / `run_cpp`.

The exported solution file follows OrPasu_main_out: one <patient> per patient, one <stay day room/> per night.
`gender_prop=True` (default) charges D rooms 50 x min(#males, #females) per room-day, as the validator does
(paper Sect. 3.3, remark); `False` charges 50 once per room-day hosting both genders.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from .config import VALIDATOR_WEIGHTS as VW
from .instance import Instance


# ---------------------------------------------------------------------------------------------------------------------
# solution XML
# ---------------------------------------------------------------------------------------------------------------------
def export_solution_xml(inst: Instance, plan: dict, path: str, current_day: int | None = None) -> str:
    cd = inst.H - 1 if current_day is None else current_day
    iso = lambda d: (inst.start + dt.timedelta(days=int(d))).isoformat()
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<OrPasu_main_out xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:schemaLocation="http://www.diegm.uniud.it/ceschia/uploads/VRCLP/XML/OrPasu_main_out.xsd" '
        f'name="sol-{inst.name}" instance="{inst.name}">',
        "  <planning_horizon>",
        f"    <start_day>{inst.start.isoformat()}</start_day>",
        f"    <num_days>{inst.ND}</num_days>",
        f"    <current_day>{iso(cd)}</current_day>",
        "  </planning_horizon>",
        "  <patients_scheduling>",
    ]
    for p in inst.pat:
        pl = plan[p.idx]
        y = pl["y"]
        end = y + p.L
        status = "discharged" if end <= cd else "arrived" if y <= cd else "registered"
        out.append(f'    <patient name="{p.name}" status="{status}">')
        for t in range(y, end):
            out.append(f'      <stay day="{iso(t)}" room="{inst.rooms[pl["rooms"][t]]["name"]}"/>')
        out.append("    </patient>")
    out += ["  </patients_scheduling>", "</OrPasu_main_out>"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return path


def parse_solution_xml(inst: Instance, path: str):
    """Same reading rules as PASU_Manager::ReadSolution. Returns (DA, first): DA[p, d] = room or -1, first[p] = first day."""
    root = ET.parse(path).getroot()
    DA = -np.ones((inst.n, inst.ND), np.int64)
    pidx = {p.name: p.idx for p in inst.pat}
    first = {}
    for e in root.find("patients_scheduling"):
        i = pidx[e.get("name")]
        for k, s in enumerate(e.findall("stay")):
            t = inst.day(s.get("day"))
            assert 0 <= t < inst.ND, "stay outside the validator horizon"
            assert DA[i, t] == -1, f"{e.get('name')}: two rooms on day {t}"
            DA[i, t] = inst.ridx[s.get("room")]
            if k == 0:
                first[i] = t
    return DA, first


# ---------------------------------------------------------------------------------------------------------------------
# Python port of the validator
# ---------------------------------------------------------------------------------------------------------------------
def _gender_cost(inst: Instance, DA: np.ndarray, gender_prop: bool) -> int:
    male = np.array([p.male for p in inst.pat], dtype=bool)
    tot = 0
    for r in np.where(inst.pol == 3)[0]:
        inr = DA == r
        m = (inr & male[:, None]).sum(0)
        f = (inr & ~male[:, None]).sum(0)
        both = np.minimum(m, f)
        tot += int(both.sum()) if gender_prop else int((both >= 1).sum())
    return tot * VW["gender_same"]


def validator_py(inst: Instance, DA: np.ndarray, first: dict | None = None, gender_prop: bool = True) -> dict:
    n, R, S, H, ND = inst.n, inst.R, inst.S, inst.H, inst.ND
    Wn = VW
    if first is None:
        first = {i: int(np.argmax(DA[i] >= 0)) for i in range(n) if (DA[i] >= 0).any()}
    arrived = {p.idx: (p.initial or first.get(p.idx, -1) == 0) for p in inst.pat}
    planned = {p.idx: (0 if arrived[p.idx] else (first[p.idx] if p.idx in first else 0)) for p in inst.pat}
    V = dict(unavailable=0, capacity=0, or_room=0, max_adm=0)
    prc = props = pref = dept = fixg = 0
    for p in inst.pat:
        for t in range(ND):
            r = DA[p.idx, t]
            if r < 0:
                continue
            if inst.W[p.idx, r] < 0:
                V["unavailable"] += 1
            else:
                prc += inst.W[p.idx, r]
            room = inst.rooms[r]
            miss = len(p.preferred - room["feats"])
            props += miss
            capv = int(p.pref_cap < room["cap"])
            pref += capv
            fg = int((room["pol"] == 1 and not p.male) or (room["pol"] == 2 and p.male))
            if inst.W[p.idx, r] >= 0 and (inst.W[p.idx, r] - Wn["prop"] * miss - Wn["pref_cap"] * capv
                                          - Wn["gender_fixed"] * fg) == Wn["partial"]:
                dept += 1
            fixg += fg

    occ = np.zeros((R, ND), np.int64)
    for p in inst.pat:
        for t in range(ND):
            if DA[p.idx, t] >= 0:
                occ[DA[p.idx, t], t] += 1
    for r in range(R):
        for t in range(ND):
            if occ[r, t] > inst.cap[r]:
                V["capacity"] += occ[r, t] - inst.cap[r]

    or_occ = np.zeros((ND, S), np.int64)
    day_or = np.zeros(ND, np.int64)
    for p in inst.pat:
        if not p.has_surg or p.idx not in first:
            continue
        t = first[p.idx] + p.soff
        assert t < ND
        if p.elective:
            or_occ[t, p.spec] += p.ulen
        day_or[t] += p.ulen
    overtime = 0
    for t in range(ND):
        for s in range(S):
            m, ao = inst.mss[s, t], inst.admot[s, t]
            if or_occ[t, s] > m + ao:
                V["or_room"] += or_occ[t, s] - m - ao
            if or_occ[t, s] > m:
                overtime += ao if or_occ[t, s] > m + ao else or_occ[t, s] - m
        if day_or[t] > inst.tot[t] + Wn["adm_ot_day"]:
            V["or_room"] += day_or[t] - inst.tot[t] - Wn["adm_ot_day"]
        if day_or[t] > inst.tot[t]:
            overtime += Wn["adm_ot_day"] if day_or[t] > inst.tot[t] + Wn["adm_ot_day"] else day_or[t] - inst.tot[t]
    overtime *= Wn["overtime"]

    gender = _gender_cost(inst, DA, gender_prop)

    transfer = 0
    for p in inst.pat:
        for t in range(ND):
            r1 = p.r0 if t == 0 else DA[p.idx, t - 1]
            r2 = DA[p.idx, t]
            if r1 != -1 and r2 != -1 and r1 != r2:
                transfer += 1
    transfer *= Wn["transfer"]

    delay = sum(planned[p.idx] - p.A for p in inst.pat if planned[p.idx] > p.A) * Wn["delay"]
    for p in inst.pat:
        if planned[p.idx] > p.M:
            V["max_adm"] += planned[p.idx] - p.M

    # overcrowd risk: occupancy + patients with variability leaving the room that day
    leave = np.zeros((R, ND), np.int64)
    for p in inst.pat:
        if not p.risk:
            continue
        for t in range(1, ND):
            if DA[p.idx, t - 1] >= 0 and DA[p.idx, t] == -1:
                leave[DA[p.idx, t - 1], t] += 1
    risk = 0
    for r in range(R):
        for t in range(1, ND):
            pot = occ[r, t] + leave[r, t]
            if pot > inst.cap[r]:
                risk += pot - inst.cap[r]
    risk *= Wn["risk"]

    ios = min(inst.total_or_requests(inst.pat), inst.total_or_slots)
    for t in range(H):
        for s in range(S):
            ios -= min(or_occ[t, s], inst.mss[s, t])
    assert ios >= 0
    ios *= Wn["idle_or"]
    ir = min(inst.total_room_requests(inst.pat), inst.beds * H)
    for t in range(H):
        for r in range(R):
            if occ[r, t] <= inst.cap[r]:
                ir -= occ[r, t]
    assert ir >= 0
    ir *= Wn["idle_room"]

    comps = dict(PRC=int(prc), Gender_D=int(gender), Transfer=int(transfer), Delay=int(delay), Risk=int(risk),
                 IdleRoom=int(ir), IdleOR=int(ios), Overtime=int(overtime))
    viol = int(V["unavailable"] + V["capacity"] + V["or_room"] + V["max_adm"])
    return dict(total=sum(comps.values()), violations=viol, comps=comps,
                detail=dict(feat_viol=props, cap_pref_viol=pref, partial_viol=dept, fixed_gender_viol=fixg,
                            **{k: int(v) for k, v in V.items()}))


# ---------------------------------------------------------------------------------------------------------------------
# independent hard-constraint checks
# ---------------------------------------------------------------------------------------------------------------------
def check_hard(inst: Instance, DA: np.ndarray, first: dict) -> dict:
    """Hard-constraint checks of a realised plan. Returns {name: (violations, rule)}; every count must be 0."""
    ND = inst.ND
    out = {}
    cont = initial = length = avail = beyond = early = win = 0
    for p in inst.pat:
        days = np.where(DA[p.idx] >= 0)[0]
        if len(days) == 0:
            length += 1
            continue
        if len(days) != p.L:
            length += 1
        if not np.array_equal(days, np.arange(days[0], days[0] + len(days))):
            cont += 1
        y = int(days[0])
        if y < p.A:
            early += 1
        if y > min(p.M, ND - p.L):
            win += 1
        if p.initial and y != p.A:
            initial += 1
        avail += sum(1 for t in days if inst.W[p.idx, DA[p.idx, t]] < 0)
        if days[-1] >= ND:
            beyond += 1
    occ = np.zeros((inst.R, ND), int)
    for p in inst.pat:
        for t in np.where(DA[p.idx] >= 0)[0]:
            occ[DA[p.idx, t], t] += 1
    rc = int(np.maximum(occ - inst.cap[:, None], 0).sum())
    ors = np.zeros((ND, inst.S), int)
    ora = np.zeros(ND, int)
    for p in inst.pat:
        if p.has_surg:
            t = first[p.idx] + p.soff
            if p.elective:
                ors[t, p.spec] += p.ulen
            ora[t] += p.ulen
    orsv = int(np.maximum(ors.T - inst.mss - inst.admot, 0).sum())
    ordv = int(np.maximum(ora - inst.tot - VW["adm_ot_day"], 0).sum())

    def put(k, v, rule):
        out[k] = (int(v), rule)

    put("RC  room capacity", rc, "occupancy(r,d) <= capacity(r) for every room and night")
    put("PRS  room suitability", avail, "no needed feature missing, specialism level != None, age inside department range")
    put("Stay continuity", cont + length, "one stay of exactly LoS consecutive nights, one room per night, no gap")
    put("Admission >= expected", early, "a patient is never admitted before the expected admission day")
    put("Admission <= max_admission", win, "admission <= max_admission and stay inside the validator horizon")
    put("Already-present patients", initial, "patients with a `room` attribute are admitted on day 0")
    put("ORU  specialism OR time", orsv, "elective surgery minutes per specialism/day <= slot minutes + 30*#slots")
    put("ORTU  total OR time", ordv, "all surgery minutes per day <= day slot minutes + 60")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# optional: original C++ validator
# ---------------------------------------------------------------------------------------------------------------------
def build_cpp_validator(src: str, out_exe: str = "or_pas_validator") -> str | None:
    """Compiles or_pas_validator(.cc) with g++ and libxml++-2.6. Returns the executable path or None."""
    if not (src and os.path.exists(src) and shutil.which("g++") and shutil.which("pkg-config")):
        return None
    try:
        flags = subprocess.run(["pkg-config", "libxml++-2.6", "--cflags", "--libs"],
                               capture_output=True, text=True, check=True).stdout.split()
        out = os.path.abspath(out_exe)
        r = subprocess.run(["g++", src, "-o", out, "-std=c++11", "-O1"] + flags, capture_output=True, text=True)
        if r.returncode == 0:
            return out
        print("g++ failed:", r.stderr[:300])
    except Exception as ex:  # pragma: no cover
        print("cannot build the C++ validator:", ex)
    return None


def run_cpp(exe: str | None, inst: Instance, sol_path: str) -> dict | None:
    if not exe:
        return None
    env = dict(os.environ, OR_PAS_REPEAT=str(inst.repeat))
    r = subprocess.run([exe, inst.path, sol_path], capture_output=True, text=True, env=env)
    o = r.stdout
    g = lambda pat: int(re.search(pat, o).group(1))
    try:
        comps = dict(
            PRC=g(r"Patient/room total cost = (\d+)"), Gender_D=g(r"Gender cost = (\d+)"),
            Transfer=g(r"Transfer cost = (\d+)"), Delay=g(r"Delay cost = (\d+)"),
            Risk=g(r"Overcrowd risk cost = (\d+)"), IdleRoom=g(r"Idle room cost = (\d+)"),
            IdleOR=g(r"Idle operating room cost = (\d+)"), Overtime=g(r"Operating room overtime cost = (\d+)"))
        m = re.search(r"Total Violations: (\d+), Total Cost: (\d+)", o)
        return dict(total=int(m.group(2)), violations=int(m.group(1)), comps=comps, stderr=r.stderr.strip()[:400])
    except Exception:
        return dict(error=(o + r.stderr)[:600])


# ---------------------------------------------------------------------------------------------------------------------
# one-call evaluation
# ---------------------------------------------------------------------------------------------------------------------
def evaluate_plan(inst: Instance, plan: dict, sol_dir: str, tag: str = "plan", cpp_exe: str | None = None,
                  gender_prop: bool = True) -> dict:
    """Exports the plan to XML, re-reads it, and evaluates it with the Python validator port (and the C++ validator
    when `cpp_exe` is given). Returns dict(path, py, cpp, hard)."""
    path = export_solution_xml(inst, plan, os.path.join(sol_dir, f"sol-{inst.name}-{tag}.xml"))
    DA, first = parse_solution_xml(inst, path)
    return dict(
        path=path,
        py=validator_py(inst, DA, first, gender_prop=gender_prop),
        cpp=run_cpp(cpp_exe, inst, path),
        hard=check_hard(inst, DA, first),
    )
