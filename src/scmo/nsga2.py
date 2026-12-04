"""NSGA-II écrit à la main, avec des opérateurs adaptés au problème.

Encodage (entiers) : [client->entrepôt, mode client, entrepôt->usine,
mode entrepôt, usine->fournisseur, mode usine]. L'ouverture des sites
n'est pas codée directement : elle découle des affectations.

Opérateurs de mutation "métier" (plus efficaces qu'une mutation aléatoire) :
    - fermer un entrepôt / une usine et réaffecter au plus proche
    - ouvrir un entrepôt et lui donner les clients pour lesquels il est plus proche
    - changer le fournisseur d'une usine, changer un mode de transport
Réparation : les clients d'un entrepôt saturé sont déplacés vers l'entrepôt
ouvert le plus proche qui a de la place (idem usines -> entrepôts).
Contraintes : règle de Deb (une solution faisable bat toujours une
infaisable ; entre infaisables, la moins en violation gagne).
"""

from __future__ import annotations

import time

import numpy as np

from .data import Instance
from .evaluate import Solution, evaluate
from .pareto import nondominated_mask


class NSGA2:
    def __init__(self, inst: Instance, pop_size=100, generations=250, p_cx=0.9, seed=0,
                 verbose=False):
        self.inst = inst
        self.N, self.G, self.p_cx = pop_size, generations, p_cx
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose
        I = inst
        self.K, self.W, self.P, self.S = I.K, I.W, I.P, I.S
        # proximité : on utilise le coût de transport standard (€/t) comme "distance"
        self.d_wk = I.lanes["wk"]["cost"][:, :, 0]          # (W,K)
        self.d_pw = I.lanes["pw"]["cost"][:, :, 0]          # (P,W)
        self.rail_pw = I.lanes["pw"]["ok"][:, :, 1]
        self.rail_sp = I.lanes["sp"]["ok"][:, :, 1]
        self.history = []

    # ------------------------------------------------------------------
    # initialisation
    def _random_individual(self):
        r, I = self.rng, self.inst
        n_w = r.integers(max(1, int(np.ceil(I.demand.sum() / I.dc_cap.max()))), self.W + 1)
        open_w = r.choice(self.W, n_w, replace=False)
        cust_dc = open_w[np.argmin(self.d_wk[open_w], axis=0)]
        n_p = r.integers(max(1, int(np.ceil(I.demand.sum() / I.plant_cap.max()))), self.P + 1)
        open_p = r.choice(self.P, n_p, replace=False)
        dc_plant = open_p[np.argmin(self.d_pw[open_p], axis=0)]
        sol = Solution(cust_dc=cust_dc,
                       cust_mode=(r.random(self.K) < r.random() * 0.6).astype(int),
                       dc_plant=dc_plant, dc_mode=r.integers(0, 2, self.W),
                       plant_sup=r.integers(0, self.S, self.P), plant_mode=r.integers(0, 2, self.P))
        return self._repair(sol)

    # ------------------------------------------------------------------
    # réparation
    def _repair(self, sol: Solution):
        I = self.inst
        D = I.demand
        # 1) capacité entrepôts
        load = np.bincount(sol.cust_dc, weights=D, minlength=self.W)
        for w in np.flatnonzero(load > I.dc_cap):
            ks = np.flatnonzero(sol.cust_dc == w)
            ks = ks[np.argsort(self.d_wk[w, ks] - self.d_wk[:, ks].min(axis=0))[::-1]]
            for k in ks:
                if load[w] <= I.dc_cap[w]:
                    break
                open_w = np.flatnonzero(load > 0)
                cand = [x for x in open_w[np.argsort(self.d_wk[open_w, k])]
                        if x != w and load[x] + D[k] <= I.dc_cap[x]]
                if not cand:   # ouvrir l'entrepôt fermé le plus proche
                    closed = np.flatnonzero(load == 0)
                    cand = list(closed[np.argsort(self.d_wk[closed, k])])
                if cand:
                    x = cand[0]
                    sol.cust_dc[k] = x
                    load[w] -= D[k]; load[x] += D[k]
        # 2) capacité usines
        w_open = np.flatnonzero(load > 0)
        pload = np.bincount(sol.dc_plant[w_open], weights=load[w_open], minlength=self.P)
        for p in np.flatnonzero(pload > I.plant_cap):
            ws = w_open[sol.dc_plant[w_open] == p]
            for w in ws[np.argsort(load[ws])]:
                if pload[p] <= I.plant_cap[p]:
                    break
                order = np.argsort(self.d_pw[:, w])
                opened = [x for x in order if pload[x] > 0 and x != p and pload[x] + load[w] <= I.plant_cap[x]]
                cand = opened or [x for x in order if pload[x] == 0 and load[w] <= I.plant_cap[x]]
                if cand:
                    x = cand[0]
                    sol.dc_plant[w] = x
                    pload[p] -= load[w]; pload[x] += load[w]
        # 3) capacité fournisseurs : on change le fournisseur des usines en trop
        p_open = np.flatnonzero(pload > 0)
        sload = np.bincount(sol.plant_sup[p_open], weights=pload[p_open], minlength=self.S)
        for s in np.flatnonzero(sload > I.sup_cap):
            for p in p_open[sol.plant_sup[p_open] == s]:
                if sload[s] <= I.sup_cap[s]:
                    break
                cand = np.flatnonzero(sload + pload[p] <= I.sup_cap)
                if len(cand):
                    x = self.rng.choice(cand)
                    sol.plant_sup[p] = x
                    sload[s] -= pload[p]; sload[x] += pload[p]
        # 4) rail seulement là où il existe
        w_idx = np.arange(self.W)
        sol.dc_mode[~self.rail_pw[sol.dc_plant, w_idx]] = 0
        p_idx = np.arange(self.P)
        sol.plant_mode[~self.rail_sp[sol.plant_sup, p_idx]] = 0
        return sol

    # ------------------------------------------------------------------
    # variation
    def _crossover(self, g1, g2):
        mask = self.rng.random(len(g1)) < 0.5
        child = np.where(mask, g1, g2)
        # croisement "par bloc" pour les clients : on garde la structure d'un parent
        if self.rng.random() < 0.5:
            K = self.K
            child[:K] = (g1 if self.rng.random() < 0.5 else g2)[:K]
        return child

    def _mutate(self, sol: Solution):
        r = self.rng
        n_ops = 1 + r.poisson(0.7)
        for _ in range(n_ops):
            op = r.integers(0, 9)
            open_w = sol.open_dcs()
            open_p = sol.open_plants()
            if op == 0:  # déplacer un client
                k = r.integers(self.K)
                sol.cust_dc[k] = r.choice(open_w) if r.random() < 0.8 else r.integers(self.W)
            elif op == 1 and len(open_w) > 1:  # fermer un entrepôt
                w = r.choice(open_w)
                others = open_w[open_w != w]
                ks = np.flatnonzero(sol.cust_dc == w)
                sol.cust_dc[ks] = others[np.argmin(self.d_wk[others][:, ks], axis=0)]
            elif op == 2 and len(open_w) < self.W:  # ouvrir un entrepôt
                w = r.choice(np.setdiff1d(np.arange(self.W), open_w))
                k = np.arange(self.K)
                closer = self.d_wk[w] < self.d_wk[sol.cust_dc, k]
                sol.cust_dc[closer] = w
                sol.dc_plant[w] = open_p[np.argmin(self.d_pw[open_p, w])]
            elif op == 3:  # changer l'usine d'un entrepôt
                w = r.choice(open_w)
                sol.dc_plant[w] = r.choice(open_p) if r.random() < 0.7 else r.integers(self.P)
            elif op == 4 and len(open_p) > 1:  # fermer une usine
                p = r.choice(open_p)
                others = open_p[open_p != p]
                for w in open_w[sol.dc_plant[open_w] == p]:
                    sol.dc_plant[w] = others[np.argmin(self.d_pw[others, w])]
            elif op == 5:  # ouvrir une usine
                closed = np.setdiff1d(np.arange(self.P), open_p)
                if len(closed):
                    p = r.choice(closed)
                    for w in open_w:
                        if self.d_pw[p, w] < self.d_pw[sol.dc_plant[w], w]:
                            sol.dc_plant[w] = p
            elif op == 6:  # changer de fournisseur
                sol.plant_sup[r.choice(open_p)] = r.integers(self.S)
            elif op == 7:  # mode du dernier km (un client ou un bloc entier)
                if r.random() < 0.7:
                    k = r.integers(self.K); sol.cust_mode[k] ^= 1
                else:
                    w = r.choice(open_w); ks = sol.cust_dc == w
                    sol.cust_mode[ks] = r.integers(0, 2)
            else:  # mode longue distance
                if r.random() < 0.5:
                    w = r.choice(open_w); sol.dc_mode[w] ^= 1
                else:
                    p = r.choice(open_p); sol.plant_mode[p] ^= 1
        return sol

    # ------------------------------------------------------------------
    def _evaluate(self, genomes):
        F = np.empty((len(genomes), 3)); V = np.empty(len(genomes))
        for i, g in enumerate(genomes):
            r = evaluate(self.inst, Solution.from_genome(g, self.inst))
            F[i] = r["cost"], r["co2"], r["lead_time"]
            V[i] = r["violation"]
        return F, V

    # ------------------------------------------------------------------
    def run(self, seeds=None):
        """Lance l'algorithme. `seeds` : solutions (ex. MILP) à injecter dans la population initiale."""
        t0 = time.perf_counter()
        pop = [self._random_individual().to_genome() for _ in range(self.N)]
        for i, s in enumerate(seeds or []):
            pop[i] = s.to_genome()
        pop = np.array(pop)
        F, V = self._evaluate(pop)
        arch_G, arch_F = self._update_archive(np.empty((0, pop.shape[1]), int), np.empty((0, 3)), pop, F, V)
        for gen in range(self.G):
            rank, crowd = rank_and_crowding(F, V)
            children = []
            while len(children) < self.N:
                i1 = self._tournament(rank, crowd)
                i2 = self._tournament(rank, crowd)
                g = self._crossover(pop[i1], pop[i2]) if self.rng.random() < self.p_cx else pop[i1].copy()
                sol = Solution.from_genome(g, self.inst)
                sol = self._repair(self._mutate(sol))
                children.append(sol.to_genome())
            children = np.array(children)
            Fc, Vc = self._evaluate(children)
            # sélection environnementale (mu + lambda)
            allG = np.vstack([pop, children]); allF = np.vstack([F, Fc]); allV = np.concatenate([V, Vc])
            allG, idx = np.unique(allG, axis=0, return_index=True)
            allF, allV = allF[idx], allV[idx]
            rank, crowd = rank_and_crowding(allF, allV)
            order = np.lexsort((-crowd, rank))[: self.N]
            pop, F, V = allG[order], allF[order], allV[order]
            arch_G, arch_F = self._update_archive(arch_G, arch_F, children, Fc, Vc)
            self.history.append(dict(gen=gen, time=time.perf_counter() - t0, archive=len(arch_F),
                                     best_cost=arch_F[:, 0].min() if len(arch_F) else np.nan,
                                     feasible=float((V == 0).mean())))
            if self.verbose and gen % 25 == 0:
                print(f"gen {gen:4d} | archive {len(arch_F):3d} | best coût "
                      f"{arch_F[:,0].min()/1e6:.3f} M€ | {time.perf_counter()-t0:.1f}s")
        self.elapsed = time.perf_counter() - t0
        sols = [Solution.from_genome(g, self.inst) for g in arch_G]
        return dict(points=arch_F, solutions=sols, time=self.elapsed, history=self.history)

    def _tournament(self, rank, crowd):
        i, j = self.rng.integers(0, len(rank), 2)
        if rank[i] != rank[j]:
            return i if rank[i] < rank[j] else j
        return i if crowd[i] >= crowd[j] else j

    @staticmethod
    def _update_archive(AG, AF, G, F, V, max_size=400):
        ok = V == 0
        AG = np.vstack([AG, G[ok]]); AF = np.vstack([AF, F[ok]])
        if len(AF) == 0:
            return AG, AF
        AF_r = np.round(AF, 6)
        _, idx = np.unique(AF_r, axis=0, return_index=True)
        AG, AF = AG[idx], AF[idx]
        m = nondominated_mask(AF)
        AG, AF = AG[m], AF[m]
        if len(AF) > max_size:  # on garde les plus "étalés"
            _, crowd = rank_and_crowding(AF, np.zeros(len(AF)))
            keep = np.argsort(-crowd)[:max_size]
            AG, AF = AG[keep], AF[keep]
        return AG, AF


# ----------------------------------------------------------------------
def rank_and_crowding(F, V):
    """Tri non dominé rapide (avec règle de Deb) + distance de crowding."""
    n = len(F)
    feas = V == 0
    # matrice de domination contrainte
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dom = le & lt & feas[:, None] & feas[None, :]
    dom |= feas[:, None] & ~feas[None, :]
    dom |= (~feas[:, None]) & (~feas[None, :]) & (V[:, None] < V[None, :])
    n_dom = dom.sum(axis=0)
    rank = np.full(n, -1)
    front = np.flatnonzero(n_dom == 0)
    r = 0
    while len(front):
        rank[front] = r
        n_dom = n_dom - dom[front].sum(axis=0)
        n_dom[rank >= 0] = -1
        front = np.flatnonzero(n_dom == 0)
        r += 1
    crowd = np.zeros(n)
    for r_ in np.unique(rank):
        idx = np.flatnonzero(rank == r_)
        if len(idx) <= 2:
            crowd[idx] = np.inf
            continue
        for m in range(F.shape[1]):
            o = idx[np.argsort(F[idx, m])]
            span = F[o[-1], m] - F[o[0], m]
            crowd[o[0]] = crowd[o[-1]] = np.inf
            if span > 0:
                crowd[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / span
    return rank, crowd
