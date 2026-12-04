import sys
from pathlib import Path

import numpy as np
import pulp
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scmo.data import default_instance, random_instance, Instance  # noqa: E402
from scmo.evaluate import Solution, evaluate  # noqa: E402
from scmo.milp import SupplyChainMILP  # noqa: E402
from scmo.nsga2 import NSGA2, rank_and_crowding  # noqa: E402
from scmo.pareto import hypervolume, nondominated_mask, additive_epsilon  # noqa: E402
from scmo import scenarios  # noqa: E402


@pytest.fixture(scope="module")
def small():
    return random_instance(3, 3, 4, 10, seed=3)


def test_instance_roundtrip(tmp_path):
    inst = default_instance()
    inst.save(tmp_path / "i.json")
    inst2 = Instance.load(tmp_path / "i.json")
    assert inst2.summary() == inst.summary()
    assert np.allclose(inst2.lanes["sp"]["cost"], inst.lanes["sp"]["cost"])


def test_rail_rules():
    inst = default_instance()
    porto = inst.sup_names.index("Porto (PT)")
    assert not inst.lanes["sp"]["ok"][porto, :, 1].any()        # pas d'embranchement
    assert inst.lanes["sp"]["ok"][:, :, 0].all()                 # la route existe toujours


@pytest.mark.parametrize("obj", ["cost", "co2", "lead_time"])
def test_milp_matches_evaluator(small, obj):
    """Le MILP et l'évaluateur NumPy doivent donner exactement les mêmes valeurs."""
    m = SupplyChainMILP(small)
    sol, info = m.solve(weights={obj: 1.0})
    assert sol is not None
    r = evaluate(small, sol)
    assert r["violation"] == 0
    for k in ("cost", "co2", "lead_time"):
        assert r[k] == pytest.approx(pulp.value(m.obj[k]), rel=1e-6)


def test_milp_is_lower_bound_for_nsga2(small):
    m = SupplyChainMILP(small)
    sol, _ = m.solve(weights={"cost": 1.0})
    best = evaluate(small, sol)["cost"]
    ga = NSGA2(small, pop_size=40, generations=60, seed=0).run()
    assert ga["points"][:, 0].min() >= best - 1e-6


def test_carbon_tax_changes_cost(small):
    taxed = scenarios.carbon_tax(small, 100.0)
    sol, _ = SupplyChainMILP(small).solve()
    r0, r1 = evaluate(small, sol), evaluate(taxed, sol)
    assert r1["cost"] == pytest.approx(r0["cost"] + 100.0 * r0["co2"])


def test_genome_roundtrip(small):
    ga = NSGA2(small, pop_size=10, generations=1, seed=0)
    sol = ga._random_individual()
    sol2 = Solution.from_genome(sol.to_genome(), small)
    assert np.array_equal(sol.to_genome(), sol2.to_genome())


def test_repair_gives_feasible_solutions():
    inst = default_instance()
    ga = NSGA2(inst, seed=0)
    viol = [evaluate(inst, ga._random_individual())["violation"] for _ in range(50)]
    assert np.mean(np.array(viol) == 0) > 0.9


def test_pareto_tools():
    F = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]], float)
    assert nondominated_mask(F).tolist() == [True, True, True, False]
    assert hypervolume(np.array([[0, 0, 0]]), np.ones(3)) == pytest.approx(1.0)
    assert hypervolume(F[:3], np.array([2, 2, 2.0])) == pytest.approx(4.0)  # inclusion-exclusion : 3x2 - 3x1 + 1
    assert additive_epsilon(F[:3], F[:3]) == pytest.approx(0.0)
    rank, _ = rank_and_crowding(F, np.zeros(4))
    assert rank.tolist() == [0, 0, 0, 1]
