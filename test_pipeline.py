"""End-to-end smoke tests on the toy instance with a tiny search budget.

The first run compiles the numba kernels (tens of seconds); later runs use the on-disk cache.
"""
import pytest

from dpbaor import evaluate_plan, make_params, parse_solution_xml, run_dynamic


@pytest.mark.parametrize("algo", ["dbo", "edbo", "edbo_sa"])
def test_full_pipeline(algo, toy_instance, tiny_budget, tmp_path):
    inst = toy_instance
    prm = make_params(algo, **tiny_budget)
    plan, info = run_dynamic(inst, prm, seed=1, verbose=False)

    # every patient has a plan covering exactly its length of stay
    for p in inst.pat:
        pl = plan[p.idx]
        assert pl["y"] is not None
        assert sorted(pl["rooms"]) == list(range(pl["y"], pl["y"] + p.L))

    ev = evaluate_plan(inst, plan, str(tmp_path), tag=f"{algo}-s1", gender_prop=prm.gender_prop)

    # 1. the cost of the last daily solve IS the validator cost of the realised plan
    assert abs(info["final_cost"] - ev["py"]["total"]) < 1e-6
    # 2. feasibility: no validator violation and every hard check is zero
    assert ev["py"]["violations"] == 0
    assert all(v == 0 for v, _rule in ev["hard"].values()), ev["hard"]
    # 3. the total is the sum of its components
    assert ev["py"]["total"] == sum(ev["py"]["comps"].values())


def test_reproducible_with_the_same_seed(toy_instance, tiny_budget):
    prm = make_params("edbo_sa", **tiny_budget)
    _, a = run_dynamic(toy_instance, prm, seed=7, verbose=False)
    _, b = run_dynamic(toy_instance, prm, seed=7, verbose=False)
    assert a["final_cost"] == b["final_cost"]


def test_sa_never_worse_than_edbo(toy_instance, tiny_budget):
    """Phase II starts from the EDBO solution and keeps the best solution found, so it cannot degrade it."""
    prm = make_params("edbo_sa", **tiny_budget)
    _, info = run_dynamic(toy_instance, prm, seed=2, verbose=False)
    logs = info["logs"].dropna(subset=["cost"])
    assert (logs["cost"] <= logs["edbo_cost"] + 1e-9).all()


def test_solution_xml_roundtrip(toy_instance, tiny_budget, tmp_path):
    inst = toy_instance
    plan, _ = run_dynamic(inst, make_params("edbo", **tiny_budget), seed=3, verbose=False)
    ev = evaluate_plan(inst, plan, str(tmp_path), tag="roundtrip")
    DA, first = parse_solution_xml(inst, ev["path"])
    for p in inst.pat:
        assert first[p.idx] == plan[p.idx]["y"]
        for t, r in plan[p.idx]["rooms"].items():
            assert DA[p.idx, t] == r
        assert (DA[p.idx] >= 0).sum() == p.L
