"""Objective weights and search parameters.

* VALIDATOR_WEIGHTS define the *objective* (Table 2 of the paper / main() of or_pas_validator.cc). They are not tunable.
* SearchParams define the *search*. Its defaults are exactly the configuration reported in the paper:
    - DBO: population N = 100, agent distribution 25/25/25/25 (ball-rolling / brood / small / thief),
           100 iterations per daily solve (Sect. 5.2.1, 5.2.2, Table 9 test 1),
    - EDBO: horizontal + vertical crossover (Sect. 5.3),
    - SA : parameters of Ceschia & Schaerf, Table 6 (T0 = 154.88, Tmin = 1.54, alpha = 0.999, 1086 it/T,
           moves CR/SR/ShA/SwA = 0.49/0.35/0.01/0.15).
* ALGORITHMS are the three variants compared in Sect. 5.4: Standard DBO, EDBO and EDBO-SA.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Dict, Iterable, Optional

# --- objective ---------------------------------------------------------------------------------------------------
VALIDATOR_WEIGHTS: Dict[str, int] = dict(
    prop=20,             # missing preferred room feature, per patient and day
    pref_cap=10,         # unsatisfied preferred capacity, per patient and day
    partial=20,          # partial specialism level, per patient and day
    gender_fixed=50,     # male-only / female-only room with the wrong gender, per patient and day
    gender_same=50,      # D (same-gender) room hosting both genders, per room and day
    transfer=100,        # room change
    delay=5,             # per day of admission delay
    risk=1,              # overcrowd risk
    idle_or=10,          # idle OR minute
    idle_room=20,        # idle bed-day
    overtime=3,          # OR overtime minute
    adm_ot_per_slot=30,  # tolerated overtime per OR slot (specialism level)
    adm_ot_day=60,       # tolerated overtime per day (hospital level)
    default_pref_cap=6,  # value used when `preferred_capacity` is missing
)

# Penalties used ONLY inside the search to steer towards feasibility (never part of the reported cost)
LAM_RC = 1000.0  # per excess bed-day
LAM_OR = 20.0    # per excess OR minute


# --- search ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SearchParams:
    # ---- Dung Beetle Optimizer (Sect. 4.1, Tables 3-4, 7-9) ----
    N: int = 100                       # population size
    T_max: int = 100                   # iterations per daily solve
    roles: tuple = (25, 25, 25, 25)    # ball-rolling, brood, small, thief
    k: float = 0.2                     # deflection constant
    b: float = 0.2                     # search-scope constant
    S: float = 0.1                     # thief constant
    lam: float = 0.1                   # Algorithm 1: alpha = +1 if rand > lam else -1
    p_dance: float = 0.1               # Algorithm 3: 1 - 0.9 -> probability of the dancing (tan) move
    # ---- crossover of EDBO (Sect. 5.3) ----
    p_cx_h: float = 0.8                # horizontal crossover rate
    p_cx_v: float = 0.8                # vertical crossover rate
    cx_select: str = "per_beetle"      # "per_beetle" (independent test per beetle) | "sequential" (stop at the first one)
    cx_replace: str = "thesis"         # "thesis" (offspring always replaces the parent) | "greedy"
    # ---- initial population (scoring heuristic + noise) ----
    init_noise: float = 20.0
    init_delay_prob: float = 0.1
    # ---- Simulated annealing (Table 6, taken from Ceschia & Schaerf) ----
    T0: float = 154.88
    Tmin: float = 1.54
    alpha: float = 0.999
    per_temp: int = 1086               # iterations per temperature
    sa_max_iters: Optional[int] = None  # None -> run until T <= Tmin (about 5.0e6 iterations per daily solve)
    sa_moves: Dict[str, float] = field(default_factory=lambda: dict(CR=0.49, SR=0.35, ShA=0.01, SwA=0.15))
    # ---- switches of the three variants ----
    use_edbo: bool = True              # False -> the population is only initialised (no DBO phase)
    cx_on: bool = True                 # crossover (EDBO) / no crossover (standard DBO)
    use_sa: bool = True                # Phase II
    # ---- cost model ----
    gender_prop: bool = True           # D-room gender cost = 50 * min(#male, #female) per day (validator, paper Sect. 3.3 remark)

    def with_overrides(self, **kw) -> "SearchParams":
        return replace(self, **kw)


ALGORITHMS: Dict[str, Dict[str, bool]] = {
    "dbo": dict(cx_on=False, use_sa=False),      # Standard DBO
    "edbo": dict(cx_on=True, use_sa=False),      # Enhanced DBO (crossover)
    "edbo_sa": dict(cx_on=True, use_sa=True),    # Hybrid EDBO-SA (proposed method)
}


def make_params(algo: str = "edbo_sa", **overrides) -> SearchParams:
    """Parameters of one of the three algorithms of the paper, optionally with overrides (e.g. N=60, T_max=50)."""
    if algo not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algo!r}; choose one of {sorted(ALGORITHMS)}")
    return SearchParams(**{**ALGORITHMS[algo], **overrides})


def parse_overrides(items: Optional[Iterable[str]]) -> dict:
    """Parse ['N=60', 'roles=15,15,35,35', 'cx_on=false'] into a dict of typed overrides (for the command-line scripts)."""
    names = {f.name for f in fields(SearchParams)}
    defaults = SearchParams()
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like name=value")
        key, val = item.split("=", 1)
        if key not in names:
            raise ValueError(f"unknown parameter {key!r}; valid names: {sorted(names)}")
        cur = getattr(defaults, key)
        if key == "sa_moves":
            raise ValueError("sa_moves cannot be overridden from the command line")
        if isinstance(cur, bool):
            out[key] = val.strip().lower() in ("1", "true", "yes", "y")
        elif isinstance(cur, tuple):
            out[key] = tuple(int(x) for x in val.split(","))
        elif isinstance(cur, int) or cur is None:
            out[key] = int(val)
        elif isinstance(cur, float):
            out[key] = float(val)
        else:
            out[key] = val
    return out
