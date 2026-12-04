"""Démonstrateur Smart Supply Chain — streamlit run app.py"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from scmo import scenarios  # noqa: E402
from scmo.evaluate import Solution, evaluate, OBJ_NAMES  # noqa: E402
from scmo.milp import SupplyChainMILP, payoff_table, best_compromise  # noqa: E402
from scmo.pareto import normalize  # noqa: E402

st.set_page_config(page_title="Smart Supply Chain — optimisation multicritère", layout="wide")

MODE_LH = {0: "route", 1: "rail"}
MODE_LM = {0: "standard", 1: "express"}
COLORS = {"route": "#d62728", "rail": "#2ca02c", "standard": "#7f7f7f", "express": "#ff7f0e"}


@st.cache_data
def load_results(name):
    p = ROOT / "results" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_resource
def get_model(name):
    inst = scenarios.make(name)
    return inst, SupplyChainMILP(inst)


@st.cache_data
def live_payoff(name):
    _, m = get_model(name)
    tab, ideal, nadir = payoff_table(m)
    return tab.tolist(), ideal.tolist(), nadir.tolist()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Paramètres")
labels = {k: v[0] for k, v in scenarios.SCENARIOS.items()}
scen = st.sidebar.selectbox("Scénario", list(labels), format_func=labels.get)
inst, model = get_model(scen)
res = load_results(scen)

st.sidebar.markdown("**Priorités du décideur**")
w_cost = st.sidebar.slider("Coût", 0.0, 1.0, 0.5, 0.05)
w_co2 = st.sidebar.slider("CO2", 0.0, 1.0, 0.3, 0.05)
w_lt = st.sidebar.slider("Délai", 0.0, 1.0, 0.2, 0.05)
weights = np.array([w_cost, w_co2, w_lt])
if weights.sum() == 0:
    weights = np.ones(3)
weights = weights / weights.sum()
source = st.sidebar.radio("Solution affichée",
                          ["Meilleure sur le front exact (instantané)",
                           "Optimisation MILP avec ces priorités (quelques secondes)"])

# ---------------------------------------------------------------- choix de la solution
if res:
    ideal, nadir = np.array(res["milp"]["ideal"]), np.array(res["milp"]["nadir"])
    front = np.array(res["milp"]["points"])
else:
    _, ideal, nadir = map(np.array, live_payoff(scen))
    front = None

if source.startswith("Meilleure") and front is not None:
    score = normalize(front, ideal, nadir) @ weights
    idx = int(np.argmin(score))
    sol = Solution.from_genome(res["milp"]["genomes"][idx], inst)
else:
    with st.spinner("Résolution du MILP…"):
        sol, info = best_compromise(model, dict(zip(OBJ_NAMES, weights)), ideal, nadir)
    if sol is None:
        st.error(f"Pas de solution ({info['status']})")
        st.stop()
r = evaluate(inst, sol, details=True)

# ---------------------------------------------------------------- en-tête
st.title("Smart Supply Chain — optimisation coût / CO2 / délai")
st.caption(f"{inst.summary()} — scénario : **{labels[scen]}**")
c1, c2, c3, c4, c5 = st.columns(5)
base_r = None
c1.metric("Coût total", f"{r['cost']/1e6:.2f} M€/an")
c2.metric("Émissions", f"{r['co2']/1e3:.1f} kt CO2e/an")
c3.metric("Délai moyen", f"{r['lead_time']:.1f} jours", f"max {r['max_lead_time']:.1f} j", delta_color="off")
c4.metric("Part rail (t.km)", f"{r['rail_share']:.0%}")
c5.metric("Clients en express", f"{r['express_share']:.0%}")

tab_net, tab_front, tab_cmp, tab_scen, tab_data = st.tabs(
    ["Réseau", "Front de Pareto", "MILP vs NSGA-II", "Scénarios", "Données"])

# ---------------------------------------------------------------- réseau
with tab_net:
    fig = go.Figure()
    D = inst.demand

    def add_line(a, b, mode_name, t, group):
        fig.add_trace(go.Scattergeo(lat=[a[0], b[0]], lon=[a[1], b[1]], mode="lines",
                                    line=dict(width=1 + 6 * t / D.sum() ** 0.5 / 30, color=COLORS[mode_name]),
                                    opacity=0.75, hoverinfo="text", text=f"{group} — {mode_name} — {t:,.0f} t/an",
                                    showlegend=False, legendgroup=mode_name))

    w_open = sol.open_dcs()
    for k in range(inst.K):
        w = sol.cust_dc[k]
        add_line(inst.dc_xy[w], inst.cust_xy[k], MODE_LM[sol.cust_mode[k]], D[k], "entrepôt → client")
    for w in w_open:
        p = sol.dc_plant[w]
        add_line(inst.plant_xy[p], inst.dc_xy[w], MODE_LH[sol.dc_mode[w]], r["dc_load"][w], "usine → entrepôt")
    p_open = sol.open_plants()
    for p in p_open:
        s = sol.plant_sup[p]
        add_line(inst.sup_xy[s], inst.plant_xy[p], MODE_LH[sol.plant_mode[p]], r["plant_load"][p], "fournisseur → usine")

    def add_sites(xy, names, mask, symbol, color, label, size):
        fig.add_trace(go.Scattergeo(lat=xy[mask, 0], lon=xy[mask, 1], mode="markers",
                                    marker=dict(symbol=symbol, size=size, color=color, line=dict(width=1, color="black")),
                                    text=[n for n, m in zip(names, mask) if m], name=label))

    used_s = np.zeros(inst.S, bool); used_s[sol.plant_sup[p_open]] = True
    op = np.zeros(inst.P, bool); op[p_open] = True
    ow = np.zeros(inst.W, bool); ow[w_open] = True
    add_sites(inst.sup_xy, inst.sup_names, used_s, "diamond", "#9467bd", "Fournisseur utilisé", 13)
    add_sites(inst.sup_xy, inst.sup_names, ~used_s, "diamond-open", "#9467bd", "Fournisseur non utilisé", 10)
    add_sites(inst.plant_xy, inst.plant_names, op, "square", "#1f77b4", "Usine ouverte", 14)
    add_sites(inst.plant_xy, inst.plant_names, ~op, "square-open", "#1f77b4", "Usine fermée", 10)
    add_sites(inst.dc_xy, inst.dc_names, ow, "triangle-up", "#17becf", "Entrepôt ouvert", 13)
    add_sites(inst.dc_xy, inst.dc_names, ~ow, "triangle-up-open", "#17becf", "Entrepôt fermé", 9)
    fig.add_trace(go.Scattergeo(lat=inst.cust_xy[:, 0], lon=inst.cust_xy[:, 1], mode="markers",
                                marker=dict(size=4 + 14 * D / D.max(), color="#333"),
                                text=[f"{n} — {d:,.0f} t/an" for n, d in zip(inst.cust_names, D)], name="Client"))
    for name, col in COLORS.items():
        fig.add_trace(go.Scattergeo(lat=[None], lon=[None], mode="lines", line=dict(color=col, width=4), name=f"flux {name}"))
    fig.update_geos(scope="europe", projection_type="mercator", lataxis_range=[40, 53.5],
                    lonaxis_range=[-10, 18], showcountries=True, countrycolor="#bbb", landcolor="#f7f7f2")
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), legend=dict(x=0.01, y=0.99))
    left, right = st.columns([3, 2])
    left.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Décisions")
        st.write("**Usines ouvertes :**", ", ".join(r["open_plants"]))
        st.write("**Entrepôts ouverts :**", ", ".join(r["open_dcs"]))
        st.write("**Fournisseurs :**", ", ".join(r["suppliers_used"]))
        st.subheader("Répartition du coût (M€/an)")
        parts = {k: r[k] / 1e6 for k in ("purchase", "production", "transport", "fixed", "handling", "carbon_tax")}
        names_fr = {"purchase": "Achats", "production": "Production", "transport": "Transport",
                    "fixed": "Sites (fixe)", "handling": "Manutention", "carbon_tax": "Taxe carbone"}
        st.bar_chart(pd.Series({names_fr[k]: v for k, v in parts.items() if v > 0}))
        st.subheader("Répartition du CO2 (kt/an)")
        co2p = {"Matière": r["co2_material"], "Production": r["co2_production"],
                "Transport": r["co2_transport"], "Entrepôts": r["co2_warehouses"]}
        st.bar_chart(pd.Series({k: v / 1e3 for k, v in co2p.items()}))

    st.subheader("Délai porte-à-porte par client")
    df_c = pd.DataFrame({"client": inst.cust_names, "demande (t/an)": D,
                         "entrepôt": [inst.dc_names[w] for w in sol.cust_dc],
                         "livraison": [MODE_LM[m] for m in sol.cust_mode],
                         "délai (j)": r["path_days"].round(1)}).sort_values("délai (j)", ascending=False)
    st.dataframe(df_c, width="stretch", hide_index=True)

# ---------------------------------------------------------------- front de Pareto
with tab_front:
    if res is None:
        st.info("Lance `python scripts/run_benchmark.py --scenario " + scen + "` pour calculer le front.")
    else:
        E = np.array(res["milp"]["points"]); G = np.array(res["nsga2"]["points"])
        dfp = pd.concat([
            pd.DataFrame(E, columns=["coût", "CO2", "délai"]).assign(méthode="MILP (exact)"),
            pd.DataFrame(G, columns=["coût", "CO2", "délai"]).assign(méthode="NSGA-II"),
        ])
        dfp["coût"] /= 1e6; dfp["CO2"] /= 1e3
        cur = pd.DataFrame([[r["cost"] / 1e6, r["co2"] / 1e3, r["lead_time"], "Solution affichée"]],
                           columns=["coût", "CO2", "délai", "méthode"])
        dfp = pd.concat([dfp, cur])
        f3 = px.scatter_3d(dfp, x="coût", y="CO2", z="délai", color="méthode", opacity=0.8,
                           color_discrete_map={"MILP (exact)": "#1f77b4", "NSGA-II": "#ff7f0e",
                                               "Solution affichée": "#d62728"},
                           labels={"coût": "Coût (M€)", "CO2": "CO2 (kt)", "délai": "Délai (j)"})
        f3.update_traces(marker=dict(size=4))
        f3.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(f3, width="stretch")
        c_a, c_b = st.columns(2)
        f2 = px.scatter(dfp, x="coût", y="CO2", color="délai", symbol="méthode",
                        labels={"coût": "Coût (M€/an)", "CO2": "CO2 (kt/an)", "délai": "Délai (j)"},
                        title="Coût vs CO2 (couleur = délai)")
        c_a.plotly_chart(f2, width="stretch")
        f2b = px.scatter(dfp, x="coût", y="délai", color="CO2", symbol="méthode",
                         labels={"coût": "Coût (M€/an)", "délai": "Délai (j)", "CO2": "CO2 (kt)"},
                         title="Coût vs délai (couleur = CO2)")
        c_b.plotly_chart(f2b, width="stretch")
        st.caption("Tableau des gains (chaque ligne = un objectif optimisé seul) :")
        pay = pd.DataFrame(res["milp"]["payoff"], columns=["coût (€)", "CO2 (t)", "délai (j)"],
                           index=["min coût", "min CO2", "min délai"])
        st.dataframe(pay.style.format("{:,.2f}"), width="stretch")

# ---------------------------------------------------------------- comparaison
with tab_cmp:
    if res:
        m = res["metrics"]
        st.markdown(f"""
| Indicateur | MILP epsilon-contrainte | NSGA-II |
|---|---|---|
| Temps de calcul | {m['time_milp']:.0f} s | {m['time_nsga2']:.0f} s |
| Points non dominés | {m['n_milp']} | {m['n_nsga2']} |
| Hypervolume (normalisé, réf. 1,1) | {m['hv_milp']:.3f} | {m['hv_nsga2']:.3f} |
| Écart au meilleur coût / CO2 / délai | 0 (optimal) | {m['best_cost_gap_pct']:.1f} % / {m['best_co2_gap_pct']:.1f} % / {m['best_lt_gap_pct']:.1f} % |
| Epsilon additif vs front exact | — | {m['eps_nsga2_vs_milp']:.3f} |
""")
        st.caption("Le MILP donne des points prouvés optimaux mais peu nombreux (une grille). "
                   "Le NSGA-II donne un front plus dense en moins de temps, avec des points un peu moins bons.")
        h = pd.DataFrame(res["nsga2"]["history"])
        if len(h):
            h["best_cost"] /= 1e6
            ca, cb = st.columns(2)
            ca.plotly_chart(px.line(h, x="gen", y="best_cost", title="NSGA-II : meilleur coût trouvé (M€)")
                            .add_hline(y=res["milp"]["ideal"][0] / 1e6, line_dash="dash",
                                       annotation_text="optimum MILP"), width="stretch")
            cb.plotly_chart(px.line(h, x="gen", y="archive", title="NSGA-II : taille de l'archive Pareto"),
                            width="stretch")
    sc = ROOT / "results" / "scaling.csv"
    if sc.exists():
        st.subheader("Passage à l'échelle (minimisation du coût seul)")
        st.dataframe(pd.read_csv(sc), width="stretch", hide_index=True)

# ---------------------------------------------------------------- scénarios
with tab_scen:
    rows = []
    for key, (lab, _) in scenarios.SCENARIOS.items():
        rr = load_results(key)
        if rr is None:
            continue
        i2, _ = get_model(key)
        E = np.array(rr["milp"]["points"])
        idx = int(np.argmin(normalize(E, np.array(rr["milp"]["ideal"]), np.array(rr["milp"]["nadir"])) @ weights))
        s2 = Solution.from_genome(rr["milp"]["genomes"][idx], i2)
        e = evaluate(i2, s2, details=True)
        rows.append({"scénario": lab, "coût (M€)": round(e["cost"] / 1e6, 2), "CO2 (kt)": round(e["co2"] / 1e3, 1),
                     "délai (j)": round(e["lead_time"], 1), "usines": ", ".join(e["open_plants"]),
                     "entrepôts": ", ".join(e["open_dcs"]), "fournisseurs": ", ".join(e["suppliers_used"]),
                     "rail": f"{e['rail_share']:.0%}"})
    if rows:
        st.write("Meilleure solution du front exact pour **les priorités choisies**, dans chaque scénario :")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# ---------------------------------------------------------------- données
with tab_data:
    st.write("Fournisseurs")
    st.dataframe(pd.DataFrame({"nom": inst.sup_names, "capacité (t)": inst.sup_cap, "prix (€/t)": inst.sup_price,
                               "kg CO2e/t": inst.sup_co2, "rail": inst.sup_rail}), hide_index=True)
    st.write("Usines candidates")
    st.dataframe(pd.DataFrame({"nom": inst.plant_names, "capacité (t)": inst.plant_cap,
                               "coût fixe (€/an)": inst.plant_fixed, "€/t": inst.plant_cost,
                               "kg CO2e/t": inst.plant_co2, "jours": inst.plant_days, "rail": inst.plant_rail}),
                 hide_index=True)
    st.write("Entrepôts candidats")
    st.dataframe(pd.DataFrame({"nom": inst.dc_names, "capacité (t)": inst.dc_cap, "coût fixe (€/an)": inst.dc_fixed,
                               "manutention (€/t)": inst.dc_handling, "rail": inst.dc_rail}), hide_index=True)
