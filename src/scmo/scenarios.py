"""Scénarios "what-if" pour tester la robustesse du réseau."""

from __future__ import annotations

import numpy as np

from .data import Instance, default_instance


def base(inst: Instance) -> Instance:
    return inst.copy()


def carbon_tax(inst: Instance, price=150.0) -> Instance:
    """Prix du carbone (€/t CO2e) intégré au coût. Ordre de grandeur : EU ETS ~ 70-100 €/t."""
    new = inst.copy()
    new.carbon_price = float(price)
    new.name += f" | taxe carbone {price:.0f} €/t"
    return new


def supplier_disruption(inst: Instance, supplier="Wroclaw (PL)") -> Instance:
    """Un fournisseur ne peut plus livrer (capacité à 0)."""
    new = inst.copy()
    s = new.sup_names.index(supplier)
    new.sup_cap[s] = 0.0
    new.name += f" | rupture {supplier}"
    return new


def demand_shock(inst: Instance, factor=1.25) -> Instance:
    """Hausse globale de la demande (tension sur les capacités)."""
    new = inst.copy()
    new.demand = new.demand * factor
    new.name += f" | demande x{factor:g}"
    return new


SCENARIOS = {
    "base": ("Référence", lambda i: base(i)),
    "carbon": ("Taxe carbone 150 €/t", lambda i: carbon_tax(i, 150.0)),
    "disruption": ("Rupture fournisseur Wroclaw", lambda i: supplier_disruption(i, "Wroclaw (PL)")),
    "demand": ("Demande +25 %", lambda i: demand_shock(i, 1.25)),
}


def make(name: str, inst: Instance | None = None) -> Instance:
    inst = inst or default_instance()
    return SCENARIOS[name][1](inst)
