"""The default configuration must be the one reported in the paper (Sect. 5.1-5.4, Tables 6-10)."""
import pytest

from dpbaor import ALGORITHMS, VALIDATOR_WEIGHTS, make_params, parse_overrides


def test_dbo_configuration_of_the_paper():
    p = make_params("edbo_sa")
    assert p.N == 100                         # population size (Table 7, test 3 / Table 9)
    assert p.T_max == 100                     # iterations per daily solve (Sect. 5.2)
    assert p.roles == (25, 25, 25, 25)        # ball-rolling / brood / small / thief (Table 9, test 1)
    assert sum(p.roles) == p.N


def test_sa_configuration_of_the_paper():
    p = make_params("edbo_sa")
    assert (p.T0, p.Tmin, p.alpha, p.per_temp) == (154.88, 1.54, 0.999, 1086)      # Table 6
    assert p.sa_moves == dict(CR=0.49, SR=0.35, ShA=0.01, SwA=0.15)                # Table 6
    assert abs(sum(p.sa_moves.values()) - 1.0) < 1e-12


def test_three_algorithms():
    assert set(ALGORITHMS) == {"dbo", "edbo", "edbo_sa"}
    dbo, edbo, hyb = make_params("dbo"), make_params("edbo"), make_params("edbo_sa")
    assert (dbo.cx_on, dbo.use_sa) == (False, False)      # standard DBO
    assert (edbo.cx_on, edbo.use_sa) == (True, False)     # crossover only
    assert (hyb.cx_on, hyb.use_sa) == (True, True)        # crossover + SA
    # the three variants share the same DBO configuration
    for p in (dbo, edbo, hyb):
        assert (p.N, p.T_max, p.roles) == (100, 100, (25, 25, 25, 25))


def test_validator_weights_table2():
    w = VALIDATOR_WEIGHTS
    assert (w["prop"], w["pref_cap"], w["partial"], w["gender_fixed"], w["gender_same"]) == (20, 10, 20, 50, 50)
    assert (w["transfer"], w["delay"], w["risk"], w["idle_or"], w["idle_room"], w["overtime"]) == (100, 5, 1, 10, 20, 3)


def test_overrides_are_typed():
    ov = parse_overrides(["N=60", "roles=15,15,35,35", "cx_on=false", "alpha=0.95", "sa_max_iters=1000"])
    assert ov == dict(N=60, roles=(15, 15, 35, 35), cx_on=False, alpha=0.95, sa_max_iters=1000)
    with pytest.raises(ValueError):
        parse_overrides(["not_a_parameter=1"])
