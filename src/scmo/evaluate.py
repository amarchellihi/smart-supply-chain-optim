"""Évaluation d'une solution : coût, CO2, délai et violation des capacités.

Une solution est un arbre d'approvisionnement ("single sourcing") :
    - chaque client est livré par UN entrepôt, avec UN mode (standard/express)
    - chaque entrepôt ouvert est réapprovisionné par UNE usine, avec UN mode
    - chaque usine ouverte achète chez UN fournisseur, avec UN mode
Un entrepôt est ouvert s'il sert au moins un client ; une usine est ouverte
si elle alimente au moins un entrepôt ouvert.

Cette fonction est la référence commune : le MILP et le NSGA-II sont
évalués avec elle (un test vérifie que les deux calculs donnent la même chose).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Instance

OBJ_NAMES = ("cost", "co2", "lead_time")
OBJ_LABELS = {"cost": "Coût total (M€/an)", "co2": "Émissions (kt CO2e/an)",
              "lead_time": "Délai moyen (jours)"}


@dataclass
class Solution:
    cust_dc: np.ndarray     # (K,) entrepôt de chaque client
    cust_mode: np.ndarray   # (K,) 0 = standard, 1 = express
    dc_plant: np.ndarray    # (W,) usine de chaque entrepôt
    dc_mode: np.ndarray     # (W,) 0 = route, 1 = rail
    plant_sup: np.ndarray   # (P,) fournisseur de chaque usine
    plant_mode: np.ndarray  # (P,) 0 = route, 1 = rail

    def open_dcs(self):
        return np.unique(self.cust_dc)

    def open_plants(self):
        return np.unique(self.dc_plant[self.open_dcs()])

    def to_genome(self):
        return np.concatenate([self.cust_dc, self.cust_mode, self.dc_plant,
                               self.dc_mode, self.plant_sup, self.plant_mode]).astype(int)

    @classmethod
    def from_genome(cls, g, inst: Instance):
        K, W, P = inst.K, inst.W, inst.P
        cuts = np.cumsum([K, K, W, W, P])
        parts = np.split(np.asarray(g, int), cuts)
        return cls(*parts)


def evaluate(inst: Instance, sol: Solution, details: bool = False) -> dict:
    """Retourne cost (€/an), co2 (t/an), lead_time (jours) et violation (t hors capacité)."""
    L = inst.lanes
    D = inst.demand
    k = np.arange(inst.K)
    w_open = sol.open_dcs()

    # flux
    dc_load = np.bincount(sol.cust_dc, weights=D, minlength=inst.W)
    p_of_w = sol.dc_plant[w_open]
    m_of_w = sol.dc_mode[w_open]
    plant_load = np.bincount(p_of_w, weights=dc_load[w_open], minlength=inst.P)
    p_open = np.flatnonzero(plant_load > 0) if len(w_open) else np.array([], int)
    # une usine qui ne reçoit que des entrepôts à 0 t reste "ouverte" si elle est utilisée
    p_open = np.union1d(p_open, np.unique(p_of_w)).astype(int)
    s_of_p = sol.plant_sup[p_open]
    m_of_p = sol.plant_mode[p_open]
    sup_load = np.bincount(s_of_p, weights=plant_load[p_open], minlength=inst.S)

    # coûts
    fixed = inst.plant_fixed[p_open].sum() + inst.dc_fixed[w_open].sum()
    purchase = (inst.sup_price[s_of_p] * plant_load[p_open]).sum()
    production = (inst.plant_cost * plant_load).sum()
    handling = (inst.dc_handling * dc_load).sum()
    tr_sp = (L["sp"]["cost"][s_of_p, p_open, m_of_p] * plant_load[p_open]).sum()
    tr_pw = (L["pw"]["cost"][p_of_w, w_open, m_of_w] * dc_load[w_open]).sum()
    tr_wk = (L["wk"]["cost"][sol.cust_dc, k, sol.cust_mode] * D).sum()

    # CO2 (kg)
    co2_mat = (inst.sup_co2[s_of_p] * plant_load[p_open]).sum()
    co2_prod = (inst.plant_co2 * plant_load).sum()
    co2_dc = inst.dc_co2_fixed[w_open].sum()
    co2_tr = ((L["sp"]["co2"][s_of_p, p_open, m_of_p] * plant_load[p_open]).sum()
              + (L["pw"]["co2"][p_of_w, w_open, m_of_w] * dc_load[w_open]).sum()
              + (L["wk"]["co2"][sol.cust_dc, k, sol.cust_mode] * D).sum())
    co2_t = (co2_mat + co2_prod + co2_dc + co2_tr) / 1000.0

    # délai porte-à-porte de chaque client
    w, p = sol.cust_dc, sol.dc_plant[sol.cust_dc]
    s = sol.plant_sup[p]
    path_days = (L["sp"]["days"][s, p, sol.plant_mode[p]]
                 + inst.plant_days[p]
                 + L["pw"]["days"][p, w, sol.dc_mode[w]]
                 + L["wk"]["days"][w, k, sol.cust_mode])
    lead_time = float((D * path_days).sum() / D.sum())

    cost = fixed + purchase + production + handling + tr_sp + tr_pw + tr_wk
    cost += inst.carbon_price * co2_t

    # violations : capacités + modes rail non disponibles
    viol = (np.maximum(dc_load - inst.dc_cap, 0).sum()
            + np.maximum(plant_load - inst.plant_cap, 0).sum()
            + np.maximum(sup_load - inst.sup_cap, 0).sum())
    bad_rail = ((~L["pw"]["ok"][p_of_w, w_open, m_of_w]).sum()
                + (~L["sp"]["ok"][s_of_p, p_open, m_of_p]).sum())
    viol += 1000.0 * bad_rail

    out = dict(cost=float(cost), co2=float(co2_t), lead_time=lead_time, violation=float(viol))
    if details:
        out.update(
            fixed=fixed, purchase=purchase, production=production, handling=handling,
            transport=tr_sp + tr_pw + tr_wk, carbon_tax=inst.carbon_price * co2_t,
            co2_material=co2_mat / 1000, co2_production=co2_prod / 1000,
            co2_warehouses=co2_dc / 1000, co2_transport=co2_tr / 1000,
            open_plants=[inst.plant_names[i] for i in p_open],
            open_dcs=[inst.dc_names[i] for i in w_open],
            suppliers_used=sorted({inst.sup_names[i] for i in s_of_p}),
            rail_share=_rail_share(sol, inst, dc_load, plant_load, w_open, p_open),
            express_share=float((D * sol.cust_mode).sum() / D.sum()),
            dc_load=dc_load, plant_load=plant_load, sup_load=sup_load,
            path_days=path_days, max_lead_time=float(path_days.max()),
        )
    return out


def _rail_share(sol, inst, dc_load, plant_load, w_open, p_open):
    """Part des t.km longue distance faites en train."""
    tkm_rail = tkm_tot = 0.0
    for w in w_open:
        p = sol.dc_plant[w]
        t = dc_load[w] * inst.dist_pw[p, w]
        tkm_tot += t
        tkm_rail += t * sol.dc_mode[w]
    for p in p_open:
        s = sol.plant_sup[p]
        t = plant_load[p] * inst.dist_sp[s, p]
        tkm_tot += t
        tkm_rail += t * sol.plant_mode[p]
    return float(tkm_rail / tkm_tot) if tkm_tot else 0.0


def objectives(inst, sol):
    r = evaluate(inst, sol)
    return np.array([r["cost"], r["co2"], r["lead_time"]]), r["violation"]
