"""
🧪 LE LABORATOIRE DE L'IA — 76 ans d'évolution de l'intelligence artificielle
Données : Epoch AI, « Data on AI Models » (CC BY 4.0) — https://epoch.ai/data/ai-models
Lancer :  streamlit run app.py
"""
import random

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ia_data as D

st.set_page_config(page_title="Le Labo de l'IA", page_icon="🧪", layout="wide")

NEON = ["#39FF14", "#00E5FF", "#FF00E5", "#FFD300", "#FF6B00", "#9D4EDD",
        "#00FFA3", "#FF3366", "#4D9FFF", "#C6FF00", "#FF9EF5", "#7CFFCB"]
COMPUTE = "Training compute (FLOP)"

st.markdown("""
<style>
h1, h2, h3 { font-family: 'Courier New', monospace; letter-spacing: .5px; }
.big-title { font-size: 2.6rem; font-weight: 800; font-family: 'Courier New', monospace;
  background: linear-gradient(90deg,#39FF14,#00E5FF,#FF00E5); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent; margin-bottom: 0; }
.subtitle { color: #9aa4b2; font-style: italic; margin-top: 0; }
div[data-testid="stMetric"] { background: rgba(57,255,20,.06); border: 1px solid rgba(57,255,20,.35);
  border-radius: 12px; padding: 12px 16px; box-shadow: 0 0 12px rgba(57,255,20,.12); }
.card { border: 1px solid rgba(0,229,255,.4); border-radius: 12px; padding: 14px 18px;
  background: rgba(0,229,255,.05); margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)


# ---------- helpers ----------
def show(fig, **kw):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50, b=10))
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except TypeError:  # anciennes versions de Streamlit
        st.plotly_chart(fig, use_container_width=True, **kw)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def year_to_date(y):
    return pd.Timestamp("1970-01-01") + pd.to_timedelta((np.asarray(y) - 1970) * 365.25, unit="D")


@st.cache_data(show_spinner="⚗️ Distillation des données…")
def load(filename):
    return D.load(filename)


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("## 🧪 Panneau de contrôle")
    ds_name = st.selectbox("Jeu de données", list(D.DATASETS))
    full = load(D.DATASETS[ds_name])

    ymin, ymax = int(full["year"].min()), int(full["year"].max())
    st.markdown("### ⏳ Machine à remonter le temps")
    years = st.slider("Période", ymin, ymax, (ymin, ymax))

    domains = sorted(full["domain_main"].dropna().unique())
    dom_sel = st.multiselect("Domaines", domains, placeholder="Tous les domaines")

    orgs = full["org_main"].value_counts().index.tolist()
    org_sel = st.multiselect("Organisations", orgs, placeholder="Toutes les organisations")

    st.divider()
    st.caption("Données : [Epoch AI](https://epoch.ai/data/ai-models) — CC BY 4.0")

df = full[(full["year"] >= years[0]) & (full["year"] <= years[1])]
if dom_sel:
    df = df[df["domain_main"].isin(dom_sel)]
if org_sel:
    df = df[df["org_main"].isin(org_sel)]

st.markdown('<p class="big-title">🧪 LE LABORATOIRE DE L\'IA</p>', unsafe_allow_html=True)
st.markdown(f'<p class="subtitle">« Rien n\'est impossible, il suffit de plus de FLOP ! » — '
            f'{len(df):,} modèles disséqués entre {years[0]} et {years[1]}</p>'.replace(",", " "),
            unsafe_allow_html=True)

if df.empty:
    st.warning("💥 L'expérience a échoué : aucun modèle ne correspond à ces filtres.")
    st.stop()

tabs = st.tabs(["🧬 Le Labo", "📈 Explosion du compute", "🏁 Course des labos", "🌍 Géopolitique",
                "🔓 Ouvert vs fermé", "💸 Coût & matériel", "🔎 Explorateur", "🎮 Quiz"])

# ======================================================================
# 1. ACCUEIL
# ======================================================================
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Modèles", f"{len(df):,}".replace(",", " "))
    c[1].metric("Organisations", df["org_main"].nunique())
    c[2].metric("Pays", df["country_main"].nunique())
    rec = df.dropna(subset=[COMPUTE])
    if not rec.empty:
        top = rec.loc[rec[COMPUTE].idxmax()]
        c[3].metric("Record de compute", D.fmt_sci(top[COMPUTE]) + " FLOP", top["Model"], delta_color="off")
    first = df.iloc[0]
    c[4].metric("Doyen du dataset", str(first["year"]), first["Model"], delta_color="off")

    if not rec.empty and len(rec) > 1:
        old = rec.iloc[0]
        ratio = top[COMPUTE] / old[COMPUTE]
        st.info(f"🤯 Entre **{old['Model']}** ({old['year']}) et **{top['Model']}** ({top['year']}), "
                f"le compute d'entraînement a été multiplié par **10^{np.log10(ratio):.0f}**. "
                f"Mwahaha !")

    st.subheader("🗺️ Les jalons qui ont fait l'histoire")
    ms = full[full["Model"].isin(D.MILESTONES)].drop_duplicates("Model")
    ms = ms[(ms["year"] >= years[0]) & (ms["year"] <= years[1])]
    if not ms.empty:
        ms = ms.assign(level=[(i % 6) + 1 for i in range(len(ms))])
        fig = go.Figure()
        fig.add_hline(y=0, line_color="#39FF14", line_width=2)
        for _, r in ms.iterrows():
            fig.add_shape(type="line", x0=r["date"], x1=r["date"], y0=0, y1=r["level"],
                          line=dict(color="rgba(0,229,255,.4)", dash="dot"))
        fig.add_trace(go.Scatter(
            x=ms["date"], y=ms["level"], mode="markers+text", text=ms["Model"],
            textposition="top center", marker=dict(size=13, color=NEON[2], line=dict(color="white", width=1)),
            customdata=ms[["org_main", "domain_main", "year"]],
            hovertemplate="<b>%{text}</b><br>%{customdata[0]}<br>%{customdata[1]} · %{customdata[2]}<extra></extra>"))
        fig.update_yaxes(visible=False, range=[-0.5, 7.2])
        fig.update_layout(height=520, showlegend=False)
        show(fig)

    st.subheader("🆕 Tout chaud sorti du labo")
    last = df.sort_values("date", ascending=False).head(12)
    cols_l = st.columns(4)
    for i, (_, r) in enumerate(last.iterrows()):
        cols_l[i % 4].markdown(
            f'<div class="card"><b>{r["Model"]}</b><br>{r["org_main"]}<br>'
            f'<small>📅 {r["date"].date()} · {r["domain_main"]}</small></div>', unsafe_allow_html=True)

    st.subheader("🕰️ Les grandes ères")
    era_counts = df.groupby("era", sort=False).agg(modèles=("Model", "size"),
                                                    de=("year", "min"), à=("year", "max")).reset_index()
    e1, e2 = st.columns([2, 3])
    with e1:
        table(era_counts.rename(columns={"era": "Ère"}))
    with e2:
        per_year = df.groupby(["year", "domain_main"]).size().reset_index(name="n")
        fig = px.bar(per_year, x="year", y="n", color="domain_main", color_discrete_sequence=NEON,
                     labels={"year": "Année", "n": "Modèles publiés", "domain_main": "Domaine"},
                     title="Modèles publiés par an")
        show(fig)

# ======================================================================
# 2. COMPUTE
# ======================================================================
with tabs[1]:
    metrics = {"Compute d'entraînement (FLOP)": COMPUTE, "Paramètres": "Parameters",
               "Coût d'entraînement (USD 2023)": "Training compute cost (2023 USD)",
               "Puissance électrique (W)": "Training power draw (W)"}
    metrics = {k: v for k, v in metrics.items() if v in df}
    a, b, cc = st.columns(3)
    m_label = a.selectbox("Mesure", list(metrics))
    m = metrics[m_label]
    color_by = b.selectbox("Couleur par", ["Domaine", "Ère", "Secteur", "Pays", "Organisation", "Accès"])
    trends = cc.toggle("Afficher les lois de croissance", value=True)
    cmap = {"Domaine": "domain_main", "Ère": "era", "Secteur": "sector", "Pays": "country_fr",
            "Organisation": "org_main", "Accès": "access_group"}
    ccol = cmap[color_by]

    d = df.dropna(subset=[m]).query(f"`{m}` > 0").copy()
    if d.empty:
        st.warning("Pas de valeur pour cette mesure avec ces filtres.")
    else:
        top_cat = d[ccol].value_counts().index[:10]
        d["_color"] = d[ccol].where(d[ccol].isin(top_cat), "Autres")
        fig = px.scatter(d, x="date", y=m, color="_color", log_y=True, hover_name="Model",
                         hover_data={"org_main": True, "date": "|%Y-%m-%d", "_color": False},
                         color_discrete_sequence=NEON, opacity=.8, height=620,
                         labels={"date": "", m: m_label, "_color": color_by, "org_main": "Organisation"},
                         title=f"{m_label} des modèles d'IA au fil du temps (échelle log)")
        fig.update_traces(marker=dict(size=8, line=dict(width=.5, color="black")))
        notes = []
        if trends:
            for start, end, name, col in [(1950, 2010, "Avant le deep learning", "#FFD300"),
                                          (2010, 2100, "Ère du deep learning", "#FF00E5")]:
                t = D.compute_trend(d, max(start, years[0]), min(end, years[1] + 1), m)
                if t:
                    slope, inter, dbl, n = t
                    xs = np.array([max(start, d["decimal_year"].min()), min(end, d["decimal_year"].max())])
                    if xs[1] > xs[0]:
                        fig.add_trace(go.Scatter(x=year_to_date(xs), y=10 ** (slope * xs + inter), mode="lines",
                                                 line=dict(color=col, width=4, dash="dash"),
                                                 name=f"{name} : ×2 tous les {dbl:.1f} mois"))
                        notes.append((name, dbl, 10 ** slope, n))
        show(fig)
        known = df.groupby("year")[m].apply(lambda x: x.notna().mean() * 100)
        recent = known[known.index >= max(years[1] - 1, years[0])]
        if not recent.empty and recent.min() < 60:
            st.warning("🕵️ Secret industriel : " + " · ".join(
                f"en {y}, seuls {v:.0f} % des modèles ont une valeur connue" for y, v in recent.items())
                + ". Les grands labos ne publient presque plus ces chiffres, d'où un nuage plus clairsemé "
                  "sur les années récentes (les modèles sont bien là : voir l'onglet 🔎 Explorateur).")
        if notes:
            cols = st.columns(len(notes))
            for col, (name, dbl, per_year, n) in zip(cols, notes):
                col.metric(name, f"×2 tous les {dbl:.1f} mois", f"×{per_year:.1f} par an · {n} modèles",
                           delta_color="off")

        st.subheader("🏆 Le top 15 des monstres")
        top15 = d.nlargest(15, m)[["Model", "org_main", "date", m]].copy()
        top15[m] = top15[m].map(D.fmt_sci)
        top15["date"] = top15["date"].dt.date
        table(top15.rename(columns={"org_main": "Organisation", "Model": "Modèle", m: m_label}))

# ======================================================================
# 3. COURSE DES LABOS
# ======================================================================
with tabs[2]:
    st.markdown("Appuie sur ▶️ pour lancer la course : nombre **cumulé** de modèles par organisation.")
    topn = st.slider("Nombre de labos affichés", 5, 20, 12)
    race = D.race_frames(df, top=topn)
    if race.empty:
        st.warning("Pas assez de données.")
    else:
        fig = px.bar(race, x="cumul", y="org", color="org", orientation="h", animation_frame="year",
                     text="cumul", range_x=[0, race["cumul"].max() * 1.15], height=620,
                     color_discrete_sequence=NEON * 10,
                     labels={"cumul": "Modèles (cumul)", "org": "", "year": "Année"})
        fig.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
        fig.update_traces(textposition="outside")
        try:
            fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 350
            fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 250
        except (IndexError, KeyError, TypeError):
            pass
        show(fig)

    st.subheader("🏭 Industrie vs Académique")
    sec = df.groupby(["year", "sector"]).size().reset_index(name="n")
    sec["part"] = sec["n"] / sec.groupby("year")["n"].transform("sum") * 100
    fig = px.area(sec, x="year", y="part", color="sector", color_discrete_sequence=NEON,
                  labels={"year": "Année", "part": "% des modèles", "sector": "Secteur"},
                  title="Qui fabrique l'IA ? (part des modèles par an)")
    show(fig)

# ======================================================================
# 4. GÉOPOLITIQUE
# ======================================================================
with tabs[3]:
    geo = D.explode_col(df, "Country (of organization)", "country")
    counts = geo["country"].value_counts().rename_axis("country").reset_index(name="n")
    counts["iso"] = counts["country"].map(D.ISO3)
    counts["nom"] = counts["country"].map(lambda c: D.COUNTRY_FR.get(c, c))
    g1, g2 = st.columns([3, 2])
    with g1:
        fig = px.choropleth(counts.dropna(subset=["iso"]), locations="iso", color="n", hover_name="nom",
                            color_continuous_scale=["#0b132b", "#00E5FF", "#39FF14", "#FFD300"],
                            labels={"n": "Modèles"}, title="Où naissent les modèles d'IA ?", height=480)
        fig.update_geos(showframe=False, showcoastlines=False, bgcolor="rgba(0,0,0,0)",
                        projection_type="natural earth")
        show(fig)
    with g2:
        fig = px.bar(counts.head(15), x="n", y="nom", orientation="h", color="n",
                     color_continuous_scale=["#00E5FF", "#39FF14"], height=480,
                     labels={"n": "Modèles", "nom": ""}, title="Top 15 des pays")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        show(fig)

    top_c = counts["country"].head(6).tolist()
    geo["bloc"] = geo["country"].where(geo["country"].isin(top_c), "Reste du monde")
    geo["bloc"] = geo["bloc"].map(lambda c: D.COUNTRY_FR.get(c, c))
    gy = geo.groupby(["year", "bloc"]).size().reset_index(name="n")
    fig = px.line(gy, x="year", y="n", color="bloc", markers=True, color_discrete_sequence=NEON,
                  labels={"year": "Année", "n": "Modèles", "bloc": ""},
                  title="🇺🇸 vs 🇨🇳 vs le reste : la course aux modèles")
    show(fig)
    fr = geo[geo["country"] == "France"]
    if not fr.empty:
        with st.expander(f"🇫🇷 Cocorico : les {len(fr)} modèles avec une organisation française"):
            table(fr[["Model", "Organization", "year", "domain_main"]]
                  .rename(columns={"Model": "Modèle", "Organization": "Organisation(s)",
                                   "year": "Année", "domain_main": "Domaine"})
                  .sort_values("Année", ascending=False))

# ======================================================================
# 5. OUVERT VS FERMÉ
# ======================================================================
with tabs[4]:
    acc = df[df["access_group"] != "❓ Inconnu"]
    if acc.empty:
        st.warning("Aucune info d'accessibilité pour cette sélection (essaie une période plus récente).")
    else:
        o1, o2 = st.columns([3, 2])
        with o1:
            ay = acc[acc["year"] >= max(2012, years[0])].groupby(["year", "access_group"]).size().reset_index(name="n")
            ay["part"] = ay["n"] / ay.groupby("year")["n"].transform("sum") * 100
            fig = px.bar(ay, x="year", y="part", color="access_group",
                         color_discrete_map={"🔓 Ouvert": "#39FF14", "🔐 Fermé (API/hébergé)": "#FF00E5",
                                             "🙈 Non publié": "#555b6e"},
                         labels={"year": "Année", "part": "% des modèles", "access_group": ""},
                         title="Open source vs boîtes noires")
            show(fig)
        with o2:
            pie = acc["access_fr"].value_counts().reset_index()
            pie.columns = ["accès", "n"]
            fig = px.pie(pie, names="accès", values="n", hole=.55, color_discrete_sequence=NEON,
                         title="Détail des types d'accès")
            show(fig)
        st.subheader("Qui ouvre ses poids ?")
        oo = acc.groupby("org_main").agg(total=("Model", "size"),
                                         ouverts=("access_group", lambda s: (s == "🔓 Ouvert").sum()))
        oo = oo[oo["total"] >= 5].assign(taux=lambda x: x["ouverts"] / x["total"] * 100)
        oo = oo.sort_values("total", ascending=False).head(20).reset_index()
        fig = px.scatter(oo, x="total", y="taux", size="total", text="org_main", color="taux",
                         color_continuous_scale=["#FF00E5", "#FFD300", "#39FF14"], height=520,
                         labels={"total": "Modèles publiés", "taux": "% à poids ouverts", "org_main": ""})
        fig.update_traces(textposition="top center")
        show(fig)

# ======================================================================
# 6. COÛT & MATÉRIEL
# ======================================================================
with tabs[5]:
    cost_col = "Training compute cost (2023 USD)"
    if cost_col in df:
        cost = df.dropna(subset=[cost_col])
        if not cost.empty:
            k = st.columns(3)
            mx = cost.loc[cost[cost_col].idxmax()]
            k[0].metric("Entraînement le plus cher", D.fmt_big(mx[cost_col], " $"), mx["Model"], delta_color="off")
            k[1].metric("Coût médian (modèles renseignés)", D.fmt_big(cost[cost_col].median(), " $"))
            k[2].metric("Modèles avec un coût connu", len(cost))
            fig = px.scatter(cost, x="date", y=cost_col, log_y=True, color="org_main", hover_name="Model",
                             color_discrete_sequence=NEON * 5, height=520,
                             labels={"date": "", cost_col: "Coût (USD 2023)", "org_main": "Organisation"},
                             title="💸 Combien coûte l'entraînement d'une IA ?")
            fig.update_traces(marker=dict(size=10))
            show(fig)
    if "Training hardware" in df:
        hw = D.explode_col(df, "Training hardware", "hw")
        hwc = hw["hw"].value_counts().head(15).rename_axis("hw").reset_index(name="n")
        h1, h2 = st.columns(2)
        with h1:
            fig = px.bar(hwc, x="n", y="hw", orientation="h", color="n", height=500,
                         color_continuous_scale=["#00E5FF", "#FF00E5"],
                         labels={"n": "Modèles entraînés", "hw": ""}, title="🔩 Les puces préférées des labos")
            fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
            show(fig)
        with h2:
            hq = df.dropna(subset=["Hardware quantity"])
            if not hq.empty:
                fig = px.scatter(hq, x="date", y="Hardware quantity", log_y=True, hover_name="Model",
                                 color="domain_main", color_discrete_sequence=NEON, height=500,
                                 labels={"date": "", "Hardware quantity": "Nombre de puces", "domain_main": "Domaine"},
                                 title="🖥️ Taille des clusters d'entraînement")
                show(fig)

# ======================================================================
# 7. EXPLORATEUR
# ======================================================================
with tabs[6]:
    q = st.text_input("🔎 Cherche un modèle, une organisation…", placeholder="ex : Llama, Mistral, AlphaFold")
    ex = df
    if q:
        mask = df["Model"].str.contains(q, case=False, na=False) | \
               df["Organization"].fillna("").str.contains(q, case=False)
        ex = df[mask]
    cols = [c for c in ["Model", "Organization", "date", "Domain", "Country (of organization)", "Parameters",
                        COMPUTE, "access_fr", "Link"] if c in ex]
    view = ex[cols].sort_values("date", ascending=False).copy()
    view["date"] = view["date"].dt.date
    st.caption(f"{len(view)} résultats")
    table(view.rename(columns={"access_fr": "Accès"}), height=420,
          column_config={"Link": st.column_config.LinkColumn("Lien", display_text="📄"),
                         "Parameters": st.column_config.NumberColumn("Paramètres", format="%.2e"),
                         COMPUTE: st.column_config.NumberColumn("Compute (FLOP)", format="%.2e")})

    if not ex.empty:
        pick = st.selectbox("🔬 Fiche détaillée", ex["Model"].unique())
        r = ex[ex["Model"] == pick].iloc[0]
        f1, f2 = st.columns([2, 3])
        with f1:
            st.markdown(f"""<div class="card"><h3>{r['Model']}</h3>
            🏢 <b>{r.get('Organization', '—')}</b><br>
            📅 {r['date'].date()} · {r['era']}<br>
            🧠 {r.get('Domain', '—')} — {r.get('Task', '—')}<br>
            🌍 {r.get('Country (of organization)', '—')}<br>
            🔢 Paramètres : <b>{D.fmt_big(r.get('Parameters'))}</b><br>
            ⚡ Compute : <b>{D.fmt_sci(r.get(COMPUTE))} FLOP</b><br>
            🔓 Accès : {r['access_fr']}</div>""", unsafe_allow_html=True)
            if isinstance(r.get("Link"), str):
                st.link_button("📄 Lire la publication", r["Link"].split(",")[0].strip())
        with f2:
            if isinstance(r.get("Abstract"), str):
                with st.expander("Résumé (abstract)", expanded=True):
                    st.write(r["Abstract"])
            # position du modèle dans l'histoire du compute
            if pd.notna(r.get(COMPUTE)):
                allc = full.dropna(subset=[COMPUTE])
                fig = px.scatter(allc, x="date", y=COMPUTE, log_y=True, opacity=.25, height=300,
                                 labels={"date": "", COMPUTE: "FLOP"})
                fig.update_traces(marker=dict(color="#555b6e"))
                fig.add_trace(go.Scatter(x=[r["date"]], y=[r[COMPUTE]], mode="markers+text", text=[r["Model"]],
                                         textposition="top center",
                                         marker=dict(size=18, color="#39FF14", symbol="star")))
                fig.update_layout(showlegend=False, title="Où se situe ce modèle ?")
                show(fig)

# ======================================================================
# 8. QUIZ
# ======================================================================
with tabs[7]:
    st.subheader("🎮 Lequel a englouti le plus de FLOP ?")
    pool = D.quiz_pool(df)
    ss = st.session_state
    ss.setdefault("score", 0)
    ss.setdefault("played", 0)
    ss.setdefault("answer", None)

    def new_question():
        a_, b_ = pool.sample(2, random_state=random.randint(0, 10**6)).to_dict("records")
        while a_[COMPUTE] == b_[COMPUTE]:
            a_, b_ = pool.sample(2).to_dict("records")
        ss.pair, ss.answer = (a_, b_), None

    if len(pool) < 2:
        st.warning("Pas assez de modèles avec un compute connu pour jouer.")
    else:
        if "pair" not in ss or ss.pair[0]["Model"] not in set(pool["Model"]):
            new_question()
        a_, b_ = ss.pair
        st.metric("Score", f"{ss.score} / {ss.played}")
        q1, q2 = st.columns(2)
        for col, mdl, idx in [(q1, a_, 0), (q2, b_, 1)]:
            with col:
                st.markdown(f'<div class="card"><h3>{mdl["Model"]}</h3>{mdl["org_main"]} · {mdl["year"]}</div>',
                            unsafe_allow_html=True)
                if st.button(f"C'est lui ! 👆", key=f"q{idx}", disabled=ss.answer is not None):
                    win = idx == (0 if a_[COMPUTE] > b_[COMPUTE] else 1)
                    ss.answer = win
                    ss.played += 1
                    ss.score += int(win)
                    st.rerun()
        if ss.answer is not None:
            big, small = (a_, b_) if a_[COMPUTE] > b_[COMPUTE] else (b_, a_)
            ratio = big[COMPUTE] / small[COMPUTE]
            (st.success if ss.answer else st.error)(
                f"{'🎉 EURÊKA !' if ss.answer else '💥 BOUM, raté !'} **{big['Model']}** : "
                f"{D.fmt_sci(big[COMPUTE])} FLOP, soit **×{ratio:,.0f}** par rapport à {small['Model']} "
                f"({D.fmt_sci(small[COMPUTE])} FLOP).".replace(",", " "))
            if ss.answer and ratio > 1000:
                st.balloons()
            if st.button("🔄 Question suivante"):
                new_question()
                st.rerun()

st.divider()
st.caption("🧪 Fabriqué dans un laboratoire secret de Mathis · Données : Epoch AI, « Data on AI Models », "
           "CC BY 4.0 · https://epoch.ai/data/ai-models")
