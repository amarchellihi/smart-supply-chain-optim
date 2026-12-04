"""Passage à l'échelle : MILP (coût seul, limite de temps) vs NSGA-II.

Exemple : python scripts/scaling.py --time-limit 120
Sortie   : results/scaling.csv
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scmo.data import random_instance  # noqa: E402
from scmo.evaluate import evaluate  # noqa: E402
from scmo.milp import SupplyChainMILP  # noqa: E402
from scmo.nsga2 import NSGA2  # noqa: E402

SIZES = {  # fournisseurs, usines, entrepôts, clients
    "S": (6, 6, 8, 30),
    "M": (8, 8, 15, 80),
    "L": (10, 10, 25, 200),
    "XL": (12, 12, 40, 400),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=120)
    ap.add_argument("--gens", type=int, default=300)
    ap.add_argument("--sizes", default="S,M,L,XL")
    args = ap.parse_args()
    rows = []
    for name in args.sizes.split(","):
        inst = random_instance(*SIZES[name], seed=42)
        t0 = time.perf_counter()
        model = SupplyChainMILP(inst)
        t_build = time.perf_counter() - t0
        sol, info = model.solve(weights={"cost": 1.0}, time_limit=args.time_limit)
        milp_cost = evaluate(inst, sol)["cost"] if sol is not None else np.nan
        bound = model.prob.solverModel.getInfo().mip_dual_bound if hasattr(model.prob, "solverModel") else np.nan
        ga = NSGA2(inst, pop_size=100, generations=args.gens, seed=0).run()
        ga_cost = ga["points"][:, 0].min()
        hit_limit = info["time"] >= 0.98 * args.time_limit
        gap = 100 * (milp_cost - bound) / milp_cost if np.isfinite(bound) else np.nan
        row = dict(taille=name, binaires=model.n_bin, clients=inst.K,
                   milp_temps_s=round(info["time"] + t_build, 1),
                   milp_statut="limite de temps" if hit_limit else "optimal",
                   ecart_borne_pct=round(gap, 2),
                   milp_cout_MEUR=round(milp_cost / 1e6, 4),
                   borne_inf_MEUR=round(bound / 1e6, 4) if np.isfinite(bound) else np.nan,
                   nsga2_temps_s=round(ga["time"], 1), nsga2_cout_MEUR=round(ga_cost / 1e6, 4),
                   ecart_nsga2_vs_milp_pct=round(100 * (ga_cost / milp_cost - 1), 2),
                   points_pareto_nsga2=len(ga["points"]))
        print(row, flush=True)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "scaling.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
