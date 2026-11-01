"""dpbaor -- Hybrid EDBO-SA for the Dynamic Patient Bed Assignment problem with Operating-Room constraints (DPBAOR).

Typical use:

    from dpbaor import Instance, make_params, run_dynamic, evaluate_plan

    inst = Instance("data/instances/or_pas_dept2_long00.xml")
    prm = make_params("edbo_sa")                 # paper configuration; "dbo" and "edbo" are the other two variants
    plan, info = run_dynamic(inst, prm, seed=1)
    ev = evaluate_plan(inst, plan, "results/solutions", tag="edbo_sa-s1")
    print(ev["py"]["total"], ev["py"]["violations"])
"""
from .config import ALGORITHMS, LAM_OR, LAM_RC, VALIDATOR_WEIGHTS, SearchParams, make_params, parse_overrides
from .dynamic import run_dynamic
from .instance import Instance
from .validation import (
    build_cpp_validator, check_hard, evaluate_plan, export_solution_xml, parse_solution_xml, run_cpp, validator_py,
)

__version__ = "0.1.0"

__all__ = [
    "ALGORITHMS", "LAM_OR", "LAM_RC", "VALIDATOR_WEIGHTS", "SearchParams", "make_params", "parse_overrides",
    "run_dynamic", "Instance", "build_cpp_validator", "check_hard", "evaluate_plan", "export_solution_xml",
    "parse_solution_xml", "run_cpp", "validator_py",
]
