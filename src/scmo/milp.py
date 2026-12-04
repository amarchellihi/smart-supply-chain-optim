"""Modèle MILP (PuLP + HiGHS) et méthode epsilon-contrainte.

Variables binaires (single sourcing) :
    y[p]        usine p ouverte              v[w]        entrepôt w ouvert
    a[s,p,m]    p achète chez s via le mode m
    b[p,w,m]    w est alimenté par p via m
    c[w,k,m]    k est livré par w via m
Variables continues :
    f[s,p,m]    t/an de s vers p             g[p,w,m]    t/an de p vers w

Comme chaque client a un seul chemin, la somme "flux x délai" sur tous les
arcs vaut exactement la somme "demande x délai porte-à-porte" des clients :
le délai moyen pondéré reste donc linéaire.
"""

from __future__ import annotations

import time

import numpy as np
import pulp

from .data import Instance
from .evaluate import Solution, evaluate, OBJ_NAMES


class SupplyChainMILP:
    def __init__(self, inst: Instance):
        self.inst = inst
        self._build()

    # ------------------------------------------------------------------
    def _build(self):
        I = self.inst
        L = I.lanes
        S, P, W, K = range(I.S), range(I.P), range(I.W), range(I.K)
        M = range(2)
        D = I.demand
        prob = pulp.LpProblem("smart_supply_chain", pulp.LpMinimize)
        B, C = pulp.LpBinary, pulp.LpContinuous

        y = {p: pulp.LpVariable(f"y_{p}", cat=B) for p in P}
        v = {w: pulp.LpVariable(f"v_{w}", cat=B) for w in W}
        a = {(s, p, m): pulp.LpVariable(f"a_{s}_{p}_{m}", cat=B)
             for s in S for p in P for m in M if L["sp"]["ok"][s, p, m]}
        b = {(p, w, m): pulp.LpVariable(f"b_{p}_{w}_{m}", cat=B)
             for p in P for w in W for m in M if L["pw"]["ok"][p, w, m]}
        c = {(w, k, m): pulp.LpVariable(f"c_{w}_{k}_{m}", cat=B)
             for w in W for k in K for m in M}
        f = {key: pulp.LpVariable(f"f_{'_'.join(map(str, key))}", lowBound=0, cat=C) for key in a}
        g = {key: pulp.LpVariable(f"g_{'_'.join(map(str, key))}", lowBound=0, cat=C) for key in b}

        lsum = pulp.lpSum
        # chaque client est servi une fois
        for k in K:
            prob += lsum(c[w, k, m] for w in W for m in M) == 1, f"serve_{k}"
            for w in W:
                prob += lsum(c[w, k, m] for m in M) <= v[w], f"open_dc_{w}_{k}"
        # entrepôts : un seul fournisseur-usine, conservation, capacité
        for w in W:
            prob += lsum(b[p, w2, m] for (p, w2, m) in b if w2 == w) == v[w], f"src_dc_{w}"
            inflow = lsum(g[p, w2, m] for (p, w2, m) in g if w2 == w)
            outflow = lsum(D[k] * c[w, k, m] for k in K for m in M)
            prob += inflow == outflow, f"flow_dc_{w}"
            prob += outflow <= I.dc_cap[w] * v[w], f"cap_dc_{w}"
            # un entrepôt ouvert sert au moins un client (pas de site ouvert "pour rien")
            prob += v[w] <= lsum(c[w, k, m] for k in K for m in M), f"used_dc_{w}"
        for (p, w, m), var in g.items():
            prob += var <= min(I.dc_cap[w], I.plant_cap[p]) * b[p, w, m], f"link_g_{p}_{w}_{m}"
            prob += b[p, w, m] <= y[p], f"open_pl_{p}_{w}_{m}"
        # usines
        for p in P:
            prob += lsum(a[s, p2, m] for (s, p2, m) in a if p2 == p) == y[p], f"src_pl_{p}"
            inflow = lsum(f[s, p2, m] for (s, p2, m) in f if p2 == p)
            outflow = lsum(g[p2, w, m] for (p2, w, m) in g if p2 == p)
            prob += inflow == outflow, f"flow_pl_{p}"
            prob += outflow <= I.plant_cap[p] * y[p], f"cap_pl_{p}"
            prob += y[p] <= lsum(b[p2, w, m] for (p2, w, m) in b if p2 == p), f"used_pl_{p}"
        for (s, p, m), var in f.items():
            prob += var <= min(I.plant_cap[p], I.sup_cap[s]) * a[s, p, m], f"link_f_{s}_{p}_{m}"
        # fournisseurs
        for s in S:
            prob += lsum(f[s2, p, m] for (s2, p, m) in f if s2 == s) <= I.sup_cap[s], f"cap_sup_{s}"
        # coupe valide : capacité ouverte >= demande totale (aide le solveur)
        prob += lsum(I.dc_cap[w] * v[w] for w in W) >= D.sum(), "cut_dc"
        prob += lsum(I.plant_cap[p] * y[p] for p in P) >= D.sum(), "cut_pl"

        # ---- les trois objectifs (expressions linéaires) ----
        cost = (lsum(I.plant_fixed[p] * y[p] for p in P)
                + lsum(I.dc_fixed[w] * v[w] for w in W)
                + lsum((I.sup_price[s] + L["sp"]["cost"][s, p, m]) * f[s, p, m] for (s, p, m) in f)
                + lsum((I.plant_cost[p] + L["pw"]["cost"][p, w, m]) * g[p, w, m] for (p, w, m) in g)
                + lsum(D[k] * (I.dc_handling[w] + L["wk"]["cost"][w, k, m]) * c[w, k, m] for (w, k, m) in c))
        co2 = (lsum((I.sup_co2[s] + L["sp"]["co2"][s, p, m]) * f[s, p, m] for (s, p, m) in f)
               + lsum((I.plant_co2[p] + L["pw"]["co2"][p, w, m]) * g[p, w, m] for (p, w, m) in g)
               + lsum(D[k] * L["wk"]["co2"][w, k, m] * c[w, k, m] for (w, k, m) in c)
               + lsum(I.dc_co2_fixed[w] * v[w] for w in W)) / 1000.0
        lead = (lsum(L["sp"]["days"][s, p, m] * f[s, p, m] for (s, p, m) in f)
                + lsum((I.plant_days[p] + L["pw"]["days"][p, w, m]) * g[p, w, m] for (p, w, m) in g)
                + lsum(D[k] * L["wk"]["days"][w, k, m] * c[w, k, m] for (w, k, m) in c)) / D.sum()
        cost = cost + I.carbon_price * co2

        self.prob, self.vars = prob, dict(y=y, v=v, a=a, b=b, c=c, f=f, g=g)
        self.obj = dict(cost=cost, co2=co2, lead_time=lead)
        self.n_bin = len(y) + len(v) + len(a) + len(b) + len(c)

    # ------------------------------------------------------------------
    def solve(self, weights=None, bounds=None, scale=None, time_limit=60, msg=False):
        """Minimise sum_i w_i * f_i / scale_i sous les contraintes f_j <= bounds_j.

        Retourne (Solution | None, infos). Les bornes sont temporaires.
        """
        weights = weights or {"cost": 1.0}
        scale = scale or {k: 1.0 for k in OBJ_NAMES}
        bounds = bounds or {}
        prob = self.prob
        prob.setObjective(pulp.lpSum(wt / scale[k] * self.obj[k] for k, wt in weights.items() if wt))
        added = []
        for k, ub in bounds.items():
            name = f"eps_{k}"
            prob += self.obj[k] <= ub, name
            added.append(name)
        solver = pulp.HiGHS(msg=msg, timeLimit=time_limit)
        t0 = time.perf_counter()
        status = prob.solve(solver)
        elapsed = time.perf_counter() - t0
        for name in added:
            del prob.constraints[name]
        info = dict(status=pulp.LpStatus[status], time=elapsed)
        if pulp.LpStatus[status] != "Optimal" and prob.sol_status not in (1, 2):
            return None, info
        try:
            sol = self.extract()
        except ValueError:
            return None, info
        info["mip_gap"] = _gap(prob)
        return sol, info

    def extract(self) -> Solution:
        I, V = self.inst, self.vars
        on = lambda var: var.value() is not None and var.value() > 0.5
        cust_dc = np.full(I.K, -1); cust_mode = np.zeros(I.K, int)
        for (w, k, m), var in V["c"].items():
            if on(var):
                cust_dc[k], cust_mode[k] = w, m
        if (cust_dc < 0).any():
            raise ValueError("solution incomplète")
        dc_plant = np.zeros(I.W, int); dc_mode = np.zeros(I.W, int)
        for (p, w, m), var in V["b"].items():
            if on(var):
                dc_plant[w], dc_mode[w] = p, m
        plant_sup = np.zeros(I.P, int); plant_mode = np.zeros(I.P, int)
        for (s, p, m), var in V["a"].items():
            if on(var):
                plant_sup[p], plant_mode[p] = s, m
        return Solution(cust_dc, cust_mode, dc_plant, dc_mode, plant_sup, plant_mode)


def _gap(prob):
    try:
        return float(prob.solverModel.getInfo().mip_gap)  # disponible selon la version
    except Exception:
        return None


# ----------------------------------------------------------------------
def payoff_table(model: SupplyChainMILP, time_limit=60):
    """Optimise chaque objectif seul (avec un petit poids sur les autres pour
    éviter les solutions faiblement dominées). Donne l'idéal et un nadir estimé."""
    rows = {}
    rough = {"cost": 1e7, "co2": 1e4, "lead_time": 1.0}
    for k in OBJ_NAMES:
        w = {j: (1.0 if j == k else 1e-4) for j in OBJ_NAMES}
        sol, _ = model.solve(weights=w, scale=rough, time_limit=time_limit)
        r = evaluate(model.inst, sol)
        rows[k] = np.array([r[j] for j in OBJ_NAMES])
    tab = np.vstack([rows[k] for k in OBJ_NAMES])
    return tab, tab.min(axis=0), tab.max(axis=0)


def epsilon_constraint(model: SupplyChainMILP, n_grid=7, time_limit=60, verbose=False):
    """Front de Pareto exact (approché par une grille) : on minimise le coût
    sous des bornes sur le CO2 et le délai (méthode epsilon-contrainte augmentée)."""
    inst = model.inst
    tab, ideal, nadir = payoff_table(model, time_limit)
    rng_ = np.maximum(nadir - ideal, 1e-9)
    scale = dict(zip(OBJ_NAMES, rng_))
    w = {"cost": 1.0, "co2": 1e-3, "lead_time": 1e-3}  # augmentation
    pts, sols, times = [], [], []
    eps_co2 = np.linspace(ideal[1], nadir[1], n_grid)
    eps_lt = np.linspace(ideal[2], nadir[2], n_grid)
    for e1 in eps_co2:
        for e2 in eps_lt:
            sol, info = model.solve(weights=w, scale=scale, time_limit=time_limit,
                                    bounds={"co2": e1 + 1e-6, "lead_time": e2 + 1e-6})
            times.append(info["time"])
            if sol is None:
                continue
            r = evaluate(inst, sol)
            pts.append([r["cost"], r["co2"], r["lead_time"]])
            sols.append(sol)
            if verbose:
                print(f"  eps co2<={e1:8.1f} lt<={e2:5.2f} -> {r['cost']/1e6:7.3f} M€ "
                      f"{r['co2']:8.1f} t {r['lead_time']:5.2f} j ({info['time']:.2f}s)")
    for row in tab:
        pts.append(list(row))
    sols += [None] * len(tab)
    from .pareto import nondominated_mask
    pts = np.array(pts)
    mask = nondominated_mask(pts)
    # on garde les solutions (dédupliquées) non dominées
    keep, seen = [], set()
    for i in np.flatnonzero(mask):
        key = tuple(np.round(pts[i], 6))
        if key not in seen and sols[i] is not None:
            seen.add(key); keep.append(i)
    return dict(points=pts[keep], solutions=[sols[i] for i in keep], ideal=ideal,
                nadir=nadir, payoff=tab, solve_times=np.array(times))


def best_compromise(model: SupplyChainMILP, priorities: dict, ideal, nadir, time_limit=60):
    """Solution d'aide à la décision : somme pondérée des objectifs normalisés
    (0 = meilleur possible, 1 = pire du tableau de gains)."""
    scale = dict(zip(OBJ_NAMES, np.maximum(np.asarray(nadir) - np.asarray(ideal), 1e-9)))
    return model.solve(weights=priorities, scale=scale, time_limit=time_limit)
