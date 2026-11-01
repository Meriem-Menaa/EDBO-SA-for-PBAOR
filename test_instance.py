"""Parsing of the toy instance with the semantics of the validator."""
import numpy as np


def test_dimensions(toy_instance):
    inst = toy_instance
    assert (inst.n, inst.R, inst.S, inst.H) == (12, 6, 2, 7)
    assert inst.ND == 14                       # validator horizon = 2 * H
    assert inst.beds == 10
    assert inst.slot_len == 180


def test_patient_classes(toy_instance):
    pats = {p.name: p for p in toy_instance.pat}
    assert sum(p.initial for p in toy_instance.pat) == 3                 # P01, P02, P03 have a `room` attribute
    urgent = [p.name for p in toy_instance.pat if not p.elective]
    assert sorted(urgent) == ["P05", "P09", "P12"]                       # registration = admission = max_admission
    assert pats["P04"].risk and not pats["P01"].risk                     # variability
    assert pats["P06"].has_surg and pats["P06"].soff == 1                # surgery the day after admission
    assert pats["P04"].M == 3                                            # max_admission given
    assert pats["P10"].M == toy_instance.ND - pats["P10"].L              # default max_admission = 2H - LoS


def test_room_suitability(toy_instance):
    inst = toy_instance
    pats = {p.name: p for p in inst.pat}
    avail = lambda name: np.where(inst.W[pats[name].idx] >= 0)[0]
    assert len(avail("P06")) == 1                                        # needed telemetry -> only B1
    assert inst.rooms[avail("P06")[0]]["name"] == "B1"
    assert len(avail("P01")) == inst.R                                   # Gen patient: all rooms (partial in DeptB)
    # Gen patient in DeptB (auxiliary specialism) pays the partial-specialism cost of 20 per day
    b3 = inst.ridx["B3"]
    assert inst.W[pats["P05"].idx, b3] >= 20


def test_or_capacity(toy_instance):
    inst = toy_instance
    s = inst.sidx["Ortho"]
    assert inst.mss[s, 0] == 180 and inst.mss[s, 5] == 0                 # slots on Monday-Friday only
    assert inst.mss[s, 7] == inst.mss[s, 0]                              # MSS repeated with period H
    assert inst.admot[s, 0] == 30                                        # 30 tolerated overtime minutes per slot
    assert inst.total_or_slots == 5 * 180
