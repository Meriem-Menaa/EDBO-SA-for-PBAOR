# dpbaor — Hybrid EDBO-SA for the DPBAOR

Code accompanying the paper *Advances in healthcare optimization models and resolution of the dynamic patient bed
assignment with operating room constraints* (Menaa, Tlili, Alshoaibi).

It solves the **Dynamic Patient Bed Assignment problem with Operating-Room constraints (DPBAOR)** of
Ceschia & Schaerf on the or-pas benchmark with a two-phase hybrid metaheuristic, run inside a daily loop:

1. **Phase I — Enhanced Dung Beetle Optimizer (EDBO)**: standard DBO (ball-rolling, brood, small, thief agents)
   plus horizontal and vertical crossover, on a repaired (always feasible) continuous encoding.
2. **Phase II — Simulated Annealing** with the composite neighbourhood of Ceschia & Schaerf
   (change room, swap rooms, shift admission, swap admissions).

Three variants are provided, as compared in Sect. 5.4 of the paper: `dbo` (standard DBO), `edbo` (DBO + crossover)
and `edbo_sa` (the proposed hybrid).

## Layout

```
dpbaor-edbo-sa/
├── src/dpbaor/
│   ├── config.py        validator weights, SearchParams (paper configuration), the 3 algorithm presets
│   ├── instance.py      XML parser with the semantics of the validator
│   ├── engine.py        numba kernels: incremental cost engine, repair, scoring init, SA kernel
│   ├── subproblem.py    daily sub-problem (frozen past + movable patients), encoding/decoding
│   ├── edbo.py          Phase I
│   ├── dynamic.py       daily loop (InsertPatients -> Solve -> UpdateSolution)
│   └── validation.py    XML export/import, Python port of the validator, hard-constraint checks, optional C++ validator
├── scripts/
│   ├── solve.py            one instance, one algorithm, one seed
│   ├── run_experiments.py  30 seeds x 3 algorithms, parallel, resumable (CSV)
│   └── analyze_results.py  descriptive statistics + paired Wilcoxon tests (Tables 12-13 of the paper)
├── tests/               unit/smoke tests + tests/data/toy_instance.xml
├── data/instances/      put the benchmark XML files here (see its README)
└── results/             outputs (git-ignored)
```

## Installation

Python ≥ 3.10 (the paper used 3.11).

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                                 # first run compiles the numba kernels (~1 min)
```

`numba` is required for realistic run times; without it the code still runs but about 100x slower.

## Configuration used in the paper

All defaults of `SearchParams` (`src/dpbaor/config.py`) are the paper's configuration, and `tests/test_config.py`
checks them.

| Block | Parameter | Value | Paper |
|-------|-----------|-------|-------|
| DBO | population `N` | 100 | Sect. 5.2.1 |
| DBO | iterations per daily solve `T_max` | 100 | Sect. 5.2 |
| DBO | agents ball-rolling / brood / small / thief | 25 / 25 / 25 / 25 | Table 9, test 1 (retained) |
| DBO | `k`, `b`, `S` | 0.2, 0.2, 0.1 | Table 4 |
| DBO | ball-rolling: dance (tan) probability | 0.1 (i.e. δ < 0.9 → rolling) | Algorithm 3 |
| EDBO | horizontal / vertical crossover rate | 0.8 / 0.8, independent test per beetle | Sect. 5.3 |
| SA | `T0`, `Tmin`, `α` | 154.88, 1.54, 0.999 | Table 6 |
| SA | iterations per temperature | 1086 (≈ 5·10⁶ iterations per daily solve) | Table 6 |
| SA | moves CR / SR / ShA / SwA | 0.49 / 0.35 / 0.01 / 0.15 | Table 6 |
| Cost | gender cost of D rooms | 50 × min(#male, #female) per room-day | Sect. 3.3 remark (validator) |

The objective weights (Table 2) are fixed in `config.VALIDATOR_WEIGHTS`. The cost of every plan is recomputed from the
exported solution XML by a Python port of the validator (`validation.validator_py`), as in the paper.

Any parameter can be changed from the command line, e.g. `--set N=60 --set roles=15,15,35,35 --set T_max=50`.

## Usage

```bash
# 1. smoke test on the toy instance (seconds)
python scripts/solve.py tests/data/toy_instance.xml --algo edbo_sa --seed 1 --set N=12 --set roles=3,3,3,3 \
       --set T_max=4 --set T0=30 --set Tmin=5 --set alpha=0.7 --set per_temp=50 --set sa_max_iters=2000

# 2. one benchmark run with the paper configuration
python scripts/solve.py data/instances/or_pas_dept2_long00.xml --algo edbo_sa --seed 1

# 3. statistical experiment: 30 seeds x 3 algorithms (resumable: rerun the same command after an interruption)
python scripts/run_experiments.py --instances data/instances/or_pas_dept2_long00.xml \
       --algos dbo edbo edbo_sa --seeds 1-30 --workers 4 --out results/runs.csv

# 4. tables
python scripts/analyze_results.py results/runs.csv --out results
```

As a library:

```python
from dpbaor import Instance, make_params, run_dynamic, evaluate_plan

inst = Instance("data/instances/or_pas_dept2_long00.xml")
plan, info = run_dynamic(inst, make_params("edbo_sa"), seed=1)
ev = evaluate_plan(inst, plan, "results/solutions", tag="edbo_sa-s1")
print(ev["py"]["total"], ev["py"]["violations"], ev["py"]["comps"])
```

## Validation

* The cost of the last daily solve (incremental engine) must equal the validator cost of the realised plan; `solve.py`
  prints a warning otherwise and the tests assert it.
* `ev["hard"]` lists the hard-constraint checks (room capacity, room suitability, stay continuity, admission window,
  already-present patients, OR specialism and total OR time); all counts must be 0.
* Optional: pass `--cpp-src or_pas_validator.cc` to `solve.py` to compile and run the original C++ validator
  (needs `g++` and `libxml++-2.6`). Its gender cost is the proportional one, so keep the default `gender_prop=True`.

## Reproducibility notes

* Seeds: run `s` of every algorithm uses the same seed `s`, so comparisons are paired. A daily solve `d` uses the seeds
  `s·100003 + d·1009` (EDBO) and `s·7919 + d` (SA).
* CPU time is the process time of the whole dynamic run (all daily solves), validation excluded.
* Cost values of the parameter-tuning runs (Sect. 5.2) and of the independent runs (Sect. 5.4) are not comparable
  with each other, as stated in the paper.

## Data and code availability

Benchmark instances, best-known solutions and validator: <http://bitbucket.org/satt/or-pas>.
Repository: `https://github.com/<username>/<repository>` (DOI: 10.5281/zenodo.XXXXXXX) — fill in before submission.

## License

Add the license of your choice (e.g. MIT) as `LICENSE` before publishing.
