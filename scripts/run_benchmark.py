"""Compare le MILP (epsilon-contrainte) et le NSGA-II sur un scénario.

Exemple :  python scripts/run_benchmark.py --scenario base --grid 7
Résultats : results/<scenario>.json (utilisé par l'application Streamlit).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmo import scenarios  # noqa: E402
from scmo.evaluate import evaluate, OBJ_NAMES  # noqa: E402
from scmo.milp import SupplyChainMILP, epsilon_constraint  # noqa: E402
from scmo.nsga2 import NSGA2  # noqa: E402
from scmo.pareto import normalize, hypervolume, igd, additive_epsilon, knee_point  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="base", choices=list(scenarios.SCENARIOS))
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--pop", type=int, default=120)
    ap.add_argument("--gens", type=int, default=800)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    inst = scenarios.make(args.scenario)
    print(inst.summary(), "|", inst.name)

    t0 = time.perf_counter()
    model = SupplyChainMILP(inst)
    ex = epsilon_constraint(model, n_grid=args.grid)
    t_milp = time.perf_counter() - t0
    print(f"MILP epsilon-contrainte : {len(ex['points'])} points en {t_milp:.1f}s "
          f"({len(ex['solve_times'])} résolutions, {model.n_bin} binaires)")

    ga = NSGA2(inst, pop_size=args.pop, generations=args.gens, seed=args.seed).run()
    print(f"NSGA-II : {len(ga['points'])} points en {ga['time']:.1f}s")

    # indicateurs sur l'espace normalisé (idéal / nadir communs)
    allF = np.vstack([ex["points"], ga["points"]])
    ideal, nadir = allF.min(0), allF.max(0)
    Fe, Fg = normalize(ex["points"], ideal, nadir), normalize(ga["points"], ideal, nadir)
    ref = np.full(3, 1.1)
    metrics = dict(
        hv_milp=hypervolume(Fe, ref), hv_nsga2=hypervolume(Fg, ref),
        igd_nsga2_vs_milp=igd(Fg, Fe), eps_nsga2_vs_milp=additive_epsilon(Fg, Fe),
        time_milp=t_milp, time_nsga2=ga["time"], n_milp=len(Fe), n_nsga2=len(Fg),
        best_cost_gap_pct=100 * (ga["points"][:, 0].min() / ex["ideal"][0] - 1),
        best_co2_gap_pct=100 * (ga["points"][:, 1].min() / ex["ideal"][1] - 1),
        best_lt_gap_pct=100 * (ga["points"][:, 2].min() / ex["ideal"][2] - 1),
    )
    for k, v in metrics.items():
        print(f"  {k:22s} {v:10.4f}")

    knee = knee_point(normalize(ex["points"], ex["ideal"], ex["nadir"]))
    out = dict(
        scenario=args.scenario, label=scenarios.SCENARIOS[args.scenario][0], instance=inst.name,
        milp=dict(points=ex["points"].tolist(), genomes=[s.to_genome().tolist() for s in ex["solutions"]],
                  ideal=ex["ideal"].tolist(), nadir=ex["nadir"].tolist(), payoff=ex["payoff"].tolist(),
                  knee=int(knee)),
        nsga2=dict(points=ga["points"].tolist(), genomes=[s.to_genome().tolist() for s in ga["solutions"]],
                   history=[{k: float(v) for k, v in h.items()} for h in ga["history"]]),
        metrics=metrics, params=vars(args),
    )
    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / "results" / f"{args.scenario}.json"
    path.write_text(json.dumps(out))
    print("->", path)

    best = evaluate(inst, ex["solutions"][knee], details=True)
    print("Compromis (point de genou du front exact) :")
    print(f"  coût {best['cost']/1e6:.2f} M€ | CO2 {best['co2']/1e3:.2f} kt | délai {best['lead_time']:.2f} j")
    print(f"  usines {best['open_plants']} | entrepôts {best['open_dcs']} | fournisseurs {best['suppliers_used']}")
    print(f"  part rail {best['rail_share']:.0%} | part express {best['express_share']:.0%}")


if __name__ == "__main__":
    main()
