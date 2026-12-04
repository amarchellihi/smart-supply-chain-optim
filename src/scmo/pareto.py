"""Outils Pareto : dominance, hypervolume, point de genou."""

from __future__ import annotations

import numpy as np


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def nondominated_mask(F):
    F = np.asarray(F, float)
    n = len(F)
    mask = np.ones(n, bool)
    for i in range(n):
        if not mask[i]:
            continue
        dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if dom.any():
            mask[i] = False
    return mask


def normalize(F, ideal, nadir):
    return (np.asarray(F, float) - ideal) / np.maximum(np.asarray(nadir) - ideal, 1e-12)


def hv2d(P, ref):
    """Hypervolume 2D (minimisation)."""
    P = P[np.all(P < ref, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    hv, best_y = 0.0, ref[1]
    for x, y in P:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def hypervolume(F, ref):
    """Hypervolume exact en 3D par tranches sur le 3e objectif."""
    F = np.asarray(F, float)
    ref = np.asarray(ref, float)
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    F = F[np.argsort(F[:, 2])]
    zs = np.append(F[:, 2], ref[2])
    hv = 0.0
    for i in range(len(F)):
        depth = zs[i + 1] - zs[i]
        if depth > 0:
            hv += hv2d(F[: i + 1, :2], ref[:2]) * depth
    return hv


def igd(approx, reference):
    """Distance moyenne de chaque point du front de référence au point le plus proche de l'approximation."""
    A, R = np.asarray(approx), np.asarray(reference)
    d = np.linalg.norm(R[:, None, :] - A[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def knee_point(F_norm):
    """Point le plus proche de l'idéal (0,0,0) en normalisé : bon compromis par défaut."""
    return int(np.argmin(np.linalg.norm(np.asarray(F_norm), axis=1)))


def additive_epsilon(approx, reference):
    """Plus petit eps tel que chaque point de `reference` est dominé par un
    point de `approx` décalé de eps (sur données normalisées). 0 = aussi bon."""
    A, R = np.asarray(approx), np.asarray(reference)
    diff = A[None, :, :] - R[:, None, :]          # (nR, nA, m)
    return float(np.max(np.min(np.max(diff, axis=2), axis=1)))
