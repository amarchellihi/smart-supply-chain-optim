"""Figures statiques pour le README (results/*.png)."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scmo import scenarios  # noqa: E402
from scmo.evaluate import Solution, evaluate  # noqa: E402
from scmo.pareto import normalize  # noqa: E402

R = ROOT / "results"
base = json.loads((R / "base.json").read_text())
E, G = np.array(base["milp"]["points"]), np.array(base["nsga2"]["points"])

# 1) front de Pareto (projection coût / CO2, couleur = délai)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
vmin, vmax = min(E[:, 2].min(), G[:, 2].min()), max(E[:, 2].max(), G[:, 2].max())
for ax, (j, lab) in zip(axes, [(1, "Émissions (kt CO2e/an)"), (2, "Délai moyen (jours)")]):
    div = 1e3 if j == 1 else 1
    sc = ax.scatter(G[:, 0] / 1e6, G[:, j] / div, c=G[:, 2] if j == 1 else G[:, 1] / 1e3, s=12,
                    alpha=0.5, cmap="viridis", label="NSGA-II (400 pts)")
    ax.scatter(E[:, 0] / 1e6, E[:, j] / div, facecolors="none", edgecolors="red", s=60, lw=1.5,
               label=f"MILP exact ({len(E)} pts)")
    ax.set_xlabel("Coût total (M€/an)"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("délai (j)" if j == 1 else "CO2 (kt)")
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("Front de Pareto coût / CO2 / délai — scénario de référence")
fig.tight_layout(); fig.savefig(R / "pareto_front.png", dpi=130); plt.close(fig)

# 2) carte du compromis (point de genou)
inst = scenarios.make("base")
sol = Solution.from_genome(base["milp"]["genomes"][base["milp"]["knee"]], inst)
r = evaluate(inst, sol, details=True)
fig, ax = plt.subplots(figsize=(9, 5.6))
col = {0: "#d62728", 1: "#2ca02c"}; colm = {0: "#888", 1: "#ff7f0e"}
for k in range(inst.K):
    a, b = inst.dc_xy[sol.cust_dc[k]], inst.cust_xy[k]
    ax.plot([a[1], b[1]], [a[0], b[0]], color=colm[sol.cust_mode[k]], lw=0.8 + inst.demand[k] / 1500)
for w in sol.open_dcs():
    a, b = inst.plant_xy[sol.dc_plant[w]], inst.dc_xy[w]
    ax.plot([a[1], b[1]], [a[0], b[0]], color=col[sol.dc_mode[w]], lw=1 + r["dc_load"][w] / 4000)
for p in sol.open_plants():
    a, b = inst.sup_xy[sol.plant_sup[p]], inst.plant_xy[p]
    ax.plot([a[1], b[1]], [a[0], b[0]], color=col[sol.plant_mode[p]], lw=1 + r["plant_load"][p] / 4000, ls="--")
ax.scatter(inst.cust_xy[:, 1], inst.cust_xy[:, 0], s=inst.demand / 40, c="#333", zorder=3, label="clients")
ow, op = sol.open_dcs(), sol.open_plants()
ax.scatter(inst.dc_xy[:, 1], inst.dc_xy[:, 0], marker="^", s=70, facecolors="none", edgecolors="#17becf", zorder=4)
ax.scatter(inst.dc_xy[ow, 1], inst.dc_xy[ow, 0], marker="^", s=110, c="#17becf", edgecolors="k", zorder=5, label="entrepôts ouverts")
ax.scatter(inst.plant_xy[:, 1], inst.plant_xy[:, 0], marker="s", s=70, facecolors="none", edgecolors="#1f77b4", zorder=4)
ax.scatter(inst.plant_xy[op, 1], inst.plant_xy[op, 0], marker="s", s=120, c="#1f77b4", edgecolors="k", zorder=5, label="usines ouvertes")
us = np.unique(sol.plant_sup[op])
ax.scatter(inst.sup_xy[:, 1], inst.sup_xy[:, 0], marker="D", s=50, facecolors="none", edgecolors="#9467bd", zorder=4)
ax.scatter(inst.sup_xy[us, 1], inst.sup_xy[us, 0], marker="D", s=90, c="#9467bd", edgecolors="k", zorder=5, label="fournisseurs utilisés")
for i in list(op):
    ax.annotate(inst.plant_names[i], inst.plant_xy[i, ::-1], xytext=(5, 5), textcoords="offset points", fontsize=8)
for i in list(us):
    ax.annotate(inst.sup_names[i], inst.sup_xy[i, ::-1], xytext=(5, -10), textcoords="offset points", fontsize=8)
ax.plot([], [], color="#d62728", label="route"); ax.plot([], [], color="#2ca02c", label="rail")
ax.plot([], [], color="#ff7f0e", label="express"); ax.plot([], [], color="#888", label="livraison standard")
ax.set_aspect(1 / np.cos(np.radians(46))); ax.grid(alpha=0.2)
ax.set_xlim(-10, 18.5); ax.set_ylim(40.5, 52.2); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
ax.set_title(f"Compromis : {r['cost']/1e6:.1f} M€ | {r['co2']/1e3:.1f} kt CO2e | {r['lead_time']:.1f} j")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(R / "network_knee.png", dpi=130); plt.close(fig)

# 3) convergence NSGA-II
h = base["nsga2"]["history"]
g = [x["gen"] for x in h]; c = [x["best_cost"] / 1e6 for x in h]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(g, c, label="NSGA-II : meilleur coût de l'archive")
ax.axhline(base["milp"]["ideal"][0] / 1e6, ls="--", c="r", label="optimum MILP")
ax.set_xlabel("génération"); ax.set_ylabel("M€/an"); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(R / "convergence.png", dpi=130); plt.close(fig)

# 4) tableau des scénarios (solution la plus proche de l'idéal, poids égaux)
rows = []
for key, (lab, _) in scenarios.SCENARIOS.items():
    p = R / f"{key}.json"
    if not p.exists():
        continue
    rr = json.loads(p.read_text())
    i2 = scenarios.make(key)
    s2 = Solution.from_genome(rr["milp"]["genomes"][rr["milp"]["knee"]], i2)
    e = evaluate(i2, s2, details=True)
    m = rr["metrics"]
    rows.append(f"| {lab} | {e['cost']/1e6:.1f} | {e['co2']/1e3:.1f} | {e['lead_time']:.1f} | "
                f"{', '.join(e['open_plants'])} | {', '.join(e['open_dcs'])} | {', '.join(e['suppliers_used'])} | "
                f"{m['best_cost_gap_pct']:.1f} / {m['best_co2_gap_pct']:.1f} / {m['best_lt_gap_pct']:.1f} | "
                f"{m['hv_milp']:.3f} / {m['hv_nsga2']:.3f} |")
(R / "scenarios_table.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
