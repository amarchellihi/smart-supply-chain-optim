# Smart Supply Chain — optimisation multicritère coût / CO2 / délai

Projet personnel de recherche opérationnelle : choisir **quels sites ouvrir, quels fournisseurs utiliser et quels modes de transport prendre** dans un réseau
fournisseurs → usines → entrepôts → clients, en tenant compte de **trois objectifs qui se contredisent** :

- le **coût** total annuel (achats, production, sites, manutention, transport, taxe carbone éventuelle) ;
- les **émissions de CO2** (matière, énergie des usines et entrepôts, transport) ;
- le **délai** moyen de livraison porte-à-porte, pondéré par les volumes.

Deux méthodes sont développées et comparées :

1. un **MILP exact** (PuLP + HiGHS) résolu par **epsilon-contrainte augmentée** pour obtenir des points du front de Pareto prouvés optimaux ;
2. un **NSGA-II écrit à la main**, avec un encodage par affectation, des mutations « métier » (fermer/ouvrir un site, changer de fournisseur ou de mode) et une heuristique de réparation des capacités.

Un **démonstrateur Streamlit** permet de régler les priorités du décideur, de tester des scénarios (taxe carbone, rupture fournisseur, hausse de la demande) et de voir le réseau sur une carte.

![Front de Pareto](results/pareto_front.png)

## Résultats principaux (instance France-30)

Instance : 6 fournisseurs européens, 6 usines candidates, 8 entrepôts candidats, 30 villes clientes en France (35 600 t/an). Les données sont **plausibles mais inventées** (ordres de grandeur ADEME / marché du transport), pas des données d'entreprise.

| | Coût (M€/an) | CO2 (kt/an) | Délai moyen (j) | Réseau |
|---|---|---|---|---|
| Minimum de coût | 27,7 | 43,9 | 11,8 | Metz + Saragosse, 2 entrepôts, Wroclaw + Bilbao, 100 % rail |
| Compromis (point le plus proche de l'idéal) | 30,2 | 32,4 | 5,6 | Lyon + Metz, Paris + Lyon, Stuttgart + Turin, route |

- **+9 % de coût permet de baisser le CO2 de 26 % et de diviser le délai par 2.** C'est ce genre d'arbitrage que le front de Pareto rend visible.
- **Taxe carbone à 150 €/t** : dans la solution la moins chère, le fournisseur polonais (matière la moins chère mais la plus carbonée) est remplacé par Stuttgart ; les émissions baissent de 22 %.
- **Rupture du fournisseur Wroclaw** : le coût minimal augmente de 3,2 %. C'est le « prix » de la dépendance à ce fournisseur.
- **Demande +25 %** : il faut un troisième entrepôt, le coût minimal passe à 35,6 M€.

![Réseau du compromis](results/network_knee.png)

### MILP vs NSGA-II

| Scénario | Écart NSGA-II au meilleur coût / CO2 / délai (%) | Hypervolume MILP / NSGA-II |
|---|---|---|
| Référence | 0,0 / 1,1 / 2,8 | 0,981 / 1,060 |
| Taxe carbone 150 €/t | 1,2 / 0,9 / 1,8 | 0,940 / 0,948 |
| Rupture Wroclaw | 0,0 / 0,9 / 1,8 | 0,954 / 0,990 |
| Demande +25 % | 0,2 / 1,3 / 3,8 | 0,888 / 0,964 |

Sur le scénario de référence, le MILP donne 21 points optimaux en 132 s (49 résolutions), le NSGA-II donne 400 points en 28 s.
Lecture : **le MILP est imbattable sur la qualité de chaque point**, le **NSGA-II couvre mieux le front** (hypervolume plus grand grâce à la densité) pour beaucoup moins de temps, avec des points à 1–4 % de l'optimum sur chaque objectif.

Passage à l'échelle (minimisation du coût seul, limite 120 s pour HiGHS, instances aléatoires) :

| Taille | Binaires | Clients | MILP | Écart à la borne | NSGA-II (300 gén.) | Écart NSGA-II vs MILP |
|---|---|---|---|---|---|---|
| S | 605 | 30 | 4 s, optimal | 0,01 % | 8 s | +0,4 % |
| M | 2 686 | 80 | 61 s, optimal | 0,01 % | 9 s | +1,4 % |
| L | 10 499 | 200 | 120 s (limite) | 0,38 % | 11 s | +2,8 % |
| XL | 32 859 | 400 | 120 s (limite) | 1,37 % | 9 s | +2,3 % |

Pour un seul objectif, le MILP reste meilleur même sur la grande instance. L'intérêt du NSGA-II est ailleurs : un front complet à 49 points en XL demanderait environ 49 × 120 s ≈ 1 h 40 avec le MILP, contre ~10 s pour le NSGA-II. En pratique, les deux se combinent bien : les solutions MILP peuvent être injectées dans la population initiale du NSGA-II (`NSGA2.run(seeds=...)`).

## Modèle mathématique

Ensembles : fournisseurs $S$, usines candidates $P$, entrepôts candidats $W$, clients $K$, modes $M=\{0,1\}$ (route/rail en longue distance, standard/express au dernier kilomètre).

Variables :
- $y_p, v_w \in \{0,1\}$ : ouverture de l'usine $p$ / de l'entrepôt $w$ ;
- $a_{spm}, b_{pwm}, c_{wkm} \in \{0,1\}$ : affectation unique (*single sourcing*) d'une usine à un fournisseur, d'un entrepôt à une usine, d'un client à un entrepôt, avec le mode $m$ ;
- $f_{spm}, g_{pwm} \ge 0$ : flux (t/an).

Contraintes principales :

$$\sum_{w,m} c_{wkm} = 1 \quad \forall k \qquad\qquad \sum_{p,m} b_{pwm} = v_w \quad \forall w \qquad\qquad \sum_{s,m} a_{spm} = y_p \quad \forall p$$

$$\sum_{p,m} g_{pwm} = \sum_{k,m} D_k\, c_{wkm} \le Q_w\, v_w \qquad \sum_{s,m} f_{spm} = \sum_{w,m} g_{pwm} \le Q_p\, y_p \qquad \sum_{p,m} f_{spm} \le Q_s$$

$$g_{pwm} \le \min(Q_p, Q_w)\, b_{pwm} \qquad f_{spm} \le \min(Q_s, Q_p)\, a_{spm} \qquad b_{pwm} \le y_p, \;\; c_{wkm} \le v_w$$

Le rail n'est autorisé que si les deux sites ont un embranchement ferré et que la distance dépasse 150 km.

Objectifs (tous linéaires) :

$$\text{Coût} = \sum_p F_p y_p + \sum_w F_w v_w + \sum (\pi_s + c^{tr}_{spm}) f_{spm} + \sum (c^{prod}_p + c^{tr}_{pwm}) g_{pwm} + \sum D_k (h_w + c^{tr}_{wkm}) c_{wkm} + \tau \cdot \text{CO2}$$

$$\text{CO2} = \sum (e^{mat}_s + e_{spm}) f_{spm} + \sum (e^{prod}_p + e_{pwm}) g_{pwm} + \sum D_k e_{wkm} c_{wkm} + \sum_w E_w v_w$$

$$\text{Délai} = \frac{1}{\sum_k D_k}\Big(\sum t_{spm} f_{spm} + \sum (t^{prod}_p + t_{pwm}) g_{pwm} + \sum D_k\, t_{wkm}\, c_{wkm}\Big)$$

Comme chaque client n'a qu'un seul chemin, la somme « flux × délai » sur les arcs est exactement la somme « demande × délai porte-à-porte » des clients : le délai moyen reste linéaire.

**Epsilon-contrainte augmentée** : on calcule d'abord le tableau des gains (chaque objectif optimisé seul), puis on minimise $\text{Coût} + \delta\,(\widetilde{\text{CO2}} + \widetilde{\text{Délai}})$ sous $\text{CO2} \le \varepsilon_1$, $\text{Délai} \le \varepsilon_2$ sur une grille $7 \times 7$. Le petit terme $\delta$ évite les solutions faiblement dominées.

## NSGA-II

- **Encodage** : `[client→entrepôt | mode client | entrepôt→usine | mode entrepôt | usine→fournisseur | mode usine]`. L'ouverture des sites découle des affectations, donc pas de variables incohérentes.
- **Initialisation** : sous-ensembles aléatoires de sites ouverts, puis affectation au site le plus proche.
- **Croisement** : uniforme, avec 50 % de chances de garder le bloc « clients » d'un seul parent (préserve la structure).
- **Mutations métier** : déplacer un client, fermer/ouvrir un entrepôt ou une usine (réaffectation au plus proche), changer de fournisseur, changer un mode (un client ou tout un entrepôt).
- **Réparation** : les clients d'un entrepôt saturé partent vers l'entrepôt ouvert le plus proche qui a de la place ; idem pour les usines et les fournisseurs ; le rail est remis en route s'il n'existe pas sur l'arc.
- **Contraintes** : règle de Deb dans le tri non dominé. **Archive externe** des solutions faisables non dominées.
- **Évaluation** : la même fonction NumPy (`evaluate.py`) sert pour les deux méthodes ; un test vérifie que MILP et évaluateur donnent exactement les mêmes valeurs.

## Structure

```
src/scmo/
  data.py        instance, sites, modes de transport, générateur aléatoire
  evaluate.py    évaluation d'une solution (référence commune)
  milp.py        modèle PuLP/HiGHS, tableau des gains, epsilon-contrainte
  nsga2.py       NSGA-II + opérateurs + réparation
  pareto.py      dominance, hypervolume 3D exact, IGD, epsilon additif
  scenarios.py   taxe carbone, rupture fournisseur, hausse de demande
scripts/
  run_benchmark.py   MILP vs NSGA-II sur un scénario -> results/<scenario>.json
  scaling.py         passage à l'échelle -> results/scaling.csv
  make_figures.py    figures du README
app.py           démonstrateur Streamlit
tests/           pytest (cohérence MILP/évaluateur, borne, outils Pareto…)
data/france30.json   instance de référence
```

## Utilisation

```bash
pip install -r requirements.txt
pytest -q                                            # 10 tests
python scripts/run_benchmark.py --scenario base     # ~2-3 min
python scripts/scaling.py                           # ~8 min
python scripts/make_figures.py
streamlit run app.py
```

Les résultats des 4 scénarios sont déjà dans `results/`, l'application fonctionne sans relancer les calculs. Le bouton « Optimisation MILP avec ces priorités » relance un MILP en direct (somme pondérée des objectifs normalisés).

## Limites et pistes

- Données inventées, un seul produit, une seule période, pas de stocks.
- Le délai est une moyenne pondérée : une contrainte de délai maximal par client (niveau de service) serait facile à ajouter.
- La grille epsilon ne donne qu'une partie du front ; une méthode adaptative (AUGMECON2) éviterait des résolutions inutiles.
- Pistes : demande incertaine (optimisation robuste ou stochastique à deux étapes), modèle multi-période avec stocks, validation des plans par simulation de flux (SimPy), prévision de la demande par apprentissage (PyTorch) branchée en entrée du modèle, recherche locale dans le NSGA-II (algorithme mémétique).
