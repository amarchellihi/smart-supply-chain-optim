"""Données du problème : sites, capacités, modes de transport.

Le réseau a 4 niveaux :
    fournisseurs (S) -> usines (P) -> entrepôts / DC (W) -> clients (K)

Un seul produit (1 t de matière = 1 t de produit fini). Les usines et les
entrepôts sont des sites *candidats* : le modèle choisit lesquels ouvrir.

Modes de transport :
    - fournisseur -> usine et usine -> entrepôt : route (0) ou rail (1)
      (le rail n'existe que si les deux sites ont un embranchement ferré
      et si la distance est assez longue)
    - entrepôt -> client (dernier kilomètre) : standard (0) ou express (1)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Paramètres de transport (ordres de grandeur réalistes, base ADEME / marché)
# --------------------------------------------------------------------------
DETOUR = 1.25  # distance réelle ~ 1,25 x distance à vol d'oiseau
RAIL_MIN_KM = 150.0

# mode -> (coût €/t.km, coût fixe €/t, vitesse km/jour, délai fixe jours, kg CO2e/t.km)
LONG_HAUL = {
    0: dict(name="route", eur_tkm=0.090, eur_t=2.0, km_day=500.0, days=0.5, co2_tkm=0.090),
    1: dict(name="rail", eur_tkm=0.050, eur_t=7.0, km_day=250.0, days=1.5, co2_tkm=0.020),
}
LAST_MILE = {
    0: dict(name="standard", eur_tkm=0.130, eur_t=4.0, km_day=400.0, days=1.0, co2_tkm=0.120),
    1: dict(name="express", eur_tkm=0.240, eur_t=9.0, km_day=900.0, days=0.25, co2_tkm=0.170),
}


@dataclass
class Instance:
    """Une instance du problème (tout est en t/an, €/an, jours, kg CO2e)."""

    name: str
    # fournisseurs
    sup_names: list[str]
    sup_xy: np.ndarray        # (S,2) lat, lon
    sup_cap: np.ndarray       # t/an
    sup_price: np.ndarray     # €/t
    sup_co2: np.ndarray       # kg CO2e/t de matière (empreinte amont)
    sup_rail: np.ndarray      # bool
    # usines candidates
    plant_names: list[str]
    plant_xy: np.ndarray
    plant_cap: np.ndarray
    plant_fixed: np.ndarray   # €/an si ouverte
    plant_cost: np.ndarray    # €/t produite
    plant_co2: np.ndarray     # kg CO2e/t produite (énergie du site)
    plant_days: np.ndarray    # jours de production
    plant_rail: np.ndarray
    # entrepôts candidats
    dc_names: list[str]
    dc_xy: np.ndarray
    dc_cap: np.ndarray
    dc_fixed: np.ndarray      # €/an
    dc_handling: np.ndarray   # €/t manutentionnée
    dc_co2_fixed: np.ndarray  # kg CO2e/an (énergie du bâtiment)
    dc_rail: np.ndarray
    # clients
    cust_names: list[str]
    cust_xy: np.ndarray
    demand: np.ndarray        # t/an
    # scénario
    carbon_price: float = 0.0  # €/t CO2e ajouté au coût

    # matrices calculées (cost, days, co2) par arc et par mode
    lanes: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        for k, v in list(vars(self).items()):
            if isinstance(v, list) and k.endswith("_xy"):
                setattr(self, k, np.asarray(v, dtype=float))
        self.build_lanes()

    # -------- tailles --------
    @property
    def S(self): return len(self.sup_names)
    @property
    def P(self): return len(self.plant_names)
    @property
    def W(self): return len(self.dc_names)
    @property
    def K(self): return len(self.cust_names)

    # -------- matrices de transport --------
    def build_lanes(self):
        """Calcule coût (€/t), délai (jours) et CO2 (kg/t) pour chaque arc et mode."""
        self.dist_sp = road_km(self.sup_xy, self.plant_xy)
        self.dist_pw = road_km(self.plant_xy, self.dc_xy)
        self.dist_wk = road_km(self.dc_xy, self.cust_xy)

        def build(dist, modes, rail_a=None, rail_b=None):
            n_modes = len(modes)
            cost = np.zeros(dist.shape + (n_modes,))
            days = np.zeros_like(cost)
            co2 = np.zeros_like(cost)
            ok = np.ones_like(cost, dtype=bool)
            for m, p in modes.items():
                cost[..., m] = p["eur_t"] + p["eur_tkm"] * dist
                days[..., m] = p["days"] + dist / p["km_day"]
                co2[..., m] = p["co2_tkm"] * dist
            if rail_a is not None:
                ok[..., 1] = rail_a[:, None] & rail_b[None, :] & (dist >= RAIL_MIN_KM)
            return dict(cost=cost, days=days, co2=co2, ok=ok)

        self.lanes = {
            "sp": build(self.dist_sp, LONG_HAUL, self.sup_rail, self.plant_rail),
            "pw": build(self.dist_pw, LONG_HAUL, self.plant_rail, self.dc_rail),
            "wk": build(self.dist_wk, LAST_MILE),
        }
        return self

    # -------- (dé)sérialisation --------
    def to_dict(self):
        d = {}
        for k, v in vars(self).items():
            if k in ("lanes",) or k.startswith("dist_"):
                continue
            d[k] = v.tolist() if isinstance(v, np.ndarray) else v
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        for k, v in d.items():
            if isinstance(v, list) and k not in ("sup_names", "plant_names", "dc_names", "cust_names"):
                d[k] = np.asarray(v)
        for k in ("sup_rail", "plant_rail", "dc_rail"):
            d[k] = d[k].astype(bool)
        return cls(**d)

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def copy(self):
        return Instance.from_dict(self.to_dict())

    def summary(self):
        return (f"{self.name}: {self.S} fournisseurs, {self.P} usines candidates, "
                f"{self.W} entrepôts candidats, {self.K} clients, "
                f"demande totale {self.demand.sum():,.0f} t/an")


def haversine_km(a, b):
    """Distance à vol d'oiseau entre deux listes de points (lat, lon) -> matrice."""
    a = np.radians(np.asarray(a, float))
    b = np.radians(np.asarray(b, float))
    dlat = b[None, :, 0] - a[:, None, 0]
    dlon = b[None, :, 1] - a[:, None, 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def road_km(a, b):
    """Distance routière approchée (vol d'oiseau x détour), minimum 15 km."""
    return np.maximum(DETOUR * haversine_km(a, b), 15.0)


# --------------------------------------------------------------------------
# Instance "réaliste" : un industriel qui livre 30 villes françaises
# --------------------------------------------------------------------------
_SUPPLIERS = [
    # nom, lat, lon, capacité t/an, prix €/t, kg CO2e/t matière, rail
    ("Bilbao (ES)", 43.263, -2.935, 18000, 410, 820, True),
    ("Turin (IT)", 45.070, 7.687, 16000, 425, 760, True),
    ("Stuttgart (DE)", 48.776, 9.183, 20000, 440, 690, True),
    ("Wroclaw (PL)", 51.107, 17.039, 25000, 365, 1150, True),
    ("Lille (FR)", 50.629, 3.057, 12000, 470, 540, True),
    ("Porto (PT)", 41.158, -8.629, 15000, 380, 900, False),
]
_PLANTS = [
    # nom, lat, lon, capacité, coût fixe €/an, €/t, kg CO2e/t, jours, rail
    ("Lyon", 45.764, 4.835, 22000, 2_600_000, 160, 95, 2.0, True),
    ("Orléans", 47.902, 1.909, 20000, 2_300_000, 150, 90, 2.0, True),
    ("Metz", 49.119, 6.176, 24000, 2_100_000, 145, 110, 2.0, True),
    ("Toulouse", 43.605, 1.444, 18000, 2_400_000, 155, 85, 2.0, False),
    ("Le Havre", 49.494, 0.108, 20000, 2_200_000, 150, 100, 2.0, True),
    ("Saragosse (ES)", 41.649, -0.889, 26000, 1_700_000, 120, 210, 3.0, True),
]
_DCS = [
    # nom, lat, lon, capacité, coût fixe, €/t manutention, kg CO2e/an, rail
    ("Gennevilliers (Paris)", 48.930, 2.300, 22000, 650_000, 14, 180_000, True),
    ("Lyon Saint-Exupéry", 45.725, 5.081, 16000, 480_000, 12, 140_000, True),
    ("Marseille Fos", 43.437, 4.945, 14000, 450_000, 12, 130_000, True),
    ("Bordeaux", 44.837, -0.579, 12000, 400_000, 11, 110_000, False),
    ("Nantes", 47.218, -1.554, 12000, 380_000, 11, 110_000, False),
    ("Strasbourg", 48.573, 7.752, 12000, 420_000, 12, 120_000, True),
    ("Lille Dourges", 50.437, 2.983, 15000, 430_000, 12, 125_000, True),
    ("Toulouse", 43.604, 1.444, 12000, 390_000, 11, 110_000, False),
]
_CUSTOMERS = [
    ("Paris", 48.857, 2.352, 6200), ("Marseille", 43.296, 5.370, 2400),
    ("Lyon", 45.764, 4.835, 2600), ("Toulouse", 43.605, 1.444, 1900),
    ("Nice", 43.710, 7.262, 1300), ("Nantes", 47.218, -1.554, 1500),
    ("Montpellier", 43.611, 3.877, 1300), ("Strasbourg", 48.573, 7.752, 1400),
    ("Bordeaux", 44.837, -0.579, 1700), ("Lille", 50.629, 3.057, 1900),
    ("Rennes", 48.117, -1.678, 1100), ("Reims", 49.258, 4.032, 800),
    ("Saint-Étienne", 45.440, 4.387, 700), ("Le Havre", 49.494, 0.108, 700),
    ("Toulon", 43.124, 5.928, 800), ("Grenoble", 45.188, 5.725, 1000),
    ("Dijon", 47.322, 5.041, 700), ("Angers", 47.478, -0.563, 600),
    ("Nîmes", 43.837, 4.360, 600), ("Clermont-Ferrand", 45.778, 3.087, 700),
    ("Brest", 48.390, -4.486, 500), ("Tours", 47.394, 0.685, 600),
    ("Limoges", 45.834, 1.262, 500), ("Amiens", 49.894, 2.296, 500),
    ("Mulhouse", 47.750, 7.336, 600), ("Perpignan", 42.699, 2.895, 500),
    ("Metz", 49.119, 6.176, 600), ("Besançon", 47.238, 6.024, 500),
    ("Rouen", 49.443, 1.099, 800), ("Caen", 49.183, -0.371, 600),
]


def default_instance() -> Instance:
    """Instance de référence (données plausibles, pas des données réelles d'entreprise)."""
    S, P, W, K = _SUPPLIERS, _PLANTS, _DCS, _CUSTOMERS
    col = lambda rows, i: np.array([r[i] for r in rows])
    return Instance(
        name="France-30",
        sup_names=[r[0] for r in S], sup_xy=np.c_[col(S, 1), col(S, 2)],
        sup_cap=col(S, 3).astype(float), sup_price=col(S, 4).astype(float),
        sup_co2=col(S, 5).astype(float), sup_rail=col(S, 6).astype(bool),
        plant_names=[r[0] for r in P], plant_xy=np.c_[col(P, 1), col(P, 2)],
        plant_cap=col(P, 3).astype(float), plant_fixed=col(P, 4).astype(float),
        plant_cost=col(P, 5).astype(float), plant_co2=col(P, 6).astype(float),
        plant_days=col(P, 7).astype(float), plant_rail=col(P, 8).astype(bool),
        dc_names=[r[0] for r in W], dc_xy=np.c_[col(W, 1), col(W, 2)],
        dc_cap=col(W, 3).astype(float), dc_fixed=col(W, 4).astype(float),
        dc_handling=col(W, 5).astype(float), dc_co2_fixed=col(W, 6).astype(float),
        dc_rail=col(W, 7).astype(bool),
        cust_names=[r[0] for r in K], cust_xy=np.c_[col(K, 1), col(K, 2)],
        demand=col(K, 3).astype(float),
    )


def random_instance(n_sup=6, n_plants=6, n_dcs=8, n_cust=30, seed=0) -> Instance:
    """Instance synthétique (points tirés au hasard sur la France) pour tester le passage à l'échelle."""
    rng = np.random.default_rng(seed)

    def pts(n, lat=(43.0, 50.8), lon=(-1.5, 7.5)):
        return np.c_[rng.uniform(*lat, n), rng.uniform(*lon, n)]

    demand = rng.lognormal(mean=6.5, sigma=0.6, size=n_cust).round()
    tot = demand.sum()
    # capacités calibrées pour qu'il faille ouvrir plusieurs sites
    plant_cap = rng.uniform(0.25, 0.45, n_plants) * tot
    dc_cap = rng.uniform(0.15, 0.30, n_dcs) * tot
    sup_cap = rng.uniform(0.25, 0.50, n_sup) * tot
    # on s'assure que la capacité totale suffit largement
    for cap in (plant_cap, dc_cap, sup_cap):
        if cap.sum() < 1.6 * tot:
            cap *= 1.6 * tot / cap.sum()

    sup_xy = pts(n_sup, lat=(40.5, 52.5), lon=(-5.0, 15.0))
    return Instance(
        name=f"random-{n_sup}-{n_plants}-{n_dcs}-{n_cust}-s{seed}",
        sup_names=[f"F{i+1}" for i in range(n_sup)], sup_xy=sup_xy,
        sup_cap=sup_cap.round(), sup_price=rng.uniform(360, 480, n_sup).round(),
        sup_co2=rng.uniform(500, 1200, n_sup).round(), sup_rail=rng.random(n_sup) < 0.7,
        plant_names=[f"U{i+1}" for i in range(n_plants)], plant_xy=pts(n_plants),
        plant_cap=plant_cap.round(), plant_fixed=rng.uniform(1.5e6, 2.8e6, n_plants).round(-3),
        plant_cost=rng.uniform(120, 165, n_plants).round(), plant_co2=rng.uniform(80, 220, n_plants).round(),
        plant_days=rng.choice([2.0, 3.0], n_plants), plant_rail=rng.random(n_plants) < 0.7,
        dc_names=[f"E{i+1}" for i in range(n_dcs)], dc_xy=pts(n_dcs),
        dc_cap=dc_cap.round(), dc_fixed=rng.uniform(3.5e5, 6.5e5, n_dcs).round(-3),
        dc_handling=rng.uniform(10, 15, n_dcs).round(), dc_co2_fixed=rng.uniform(1e5, 1.8e5, n_dcs).round(-3),
        dc_rail=rng.random(n_dcs) < 0.6,
        cust_names=[f"C{i+1}" for i in range(n_cust)], cust_xy=pts(n_cust), demand=demand,
    )
