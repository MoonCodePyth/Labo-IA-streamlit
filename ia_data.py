"""Chargement et préparation des données Epoch AI (pandas pur, testable sans Streamlit)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

DATASETS = {
    "⭐ Modèles notables (recommandé)": "notable_ai_models.csv",
    "🏔️ Modèles frontière": "frontier_ai_models.csv",
    "🐘 Modèles à grande échelle (>1e23 FLOP)": "large_scale_ai_models.csv",
    "🌌 Tous les modèles": "all_ai_models.csv",
}

ISO3 = {
    "United States of America": "USA", "China": "CHN", "United Kingdom": "GBR",
    "Canada": "CAN", "France": "FRA", "Germany": "DEU", "South Korea": "KOR",
    "Hong Kong": "HKG", "Switzerland": "CHE", "Japan": "JPN", "Singapore": "SGP",
    "Israel": "ISR", "Russia": "RUS", "Netherlands": "NLD", "Australia": "AUS",
    "India": "IND", "United Arab Emirates": "ARE", "Sweden": "SWE", "Taiwan": "TWN",
    "Spain": "ESP", "Thailand": "THA", "Saudi Arabia": "SAU", "Italy": "ITA",
    "Austria": "AUT", "Poland": "POL", "Denmark": "DNK", "Finland": "FIN",
    "Czechia": "CZE", "Belgium": "BEL", "Vietnam": "VNM", "Lebanon": "LBN",
    "Ukraine": "UKR", "Iran (Islamic Republic of)": "IRN", "Greece": "GRC",
    "Iceland": "ISL", "Indonesia": "IDN", "Croatia": "HRV", "New Zealand": "NZL",
    "Argentina": "ARG", "Ireland": "IRL", "Bulgaria": "BGR", "Luxembourg": "LUX",
    "Macao": "MAC", "Hungary": "HUN", "Portugal": "PRT", "Lithuania": "LTU",
    "Norway": "NOR", "Malaysia": "MYS", "Mexico": "MEX", "Brazil": "BRA",
}

COUNTRY_FR = {
    "United States of America": "États-Unis", "China": "Chine", "United Kingdom": "Royaume-Uni",
    "Canada": "Canada", "France": "France", "Germany": "Allemagne", "South Korea": "Corée du Sud",
    "Hong Kong": "Hong Kong", "Switzerland": "Suisse", "Japan": "Japon", "Singapore": "Singapour",
    "Israel": "Israël", "Russia": "Russie", "Netherlands": "Pays-Bas", "Multinational": "Multinational",
}

ACCESS_FR = {
    "Open weights (unrestricted)": "Poids ouverts (libres)",
    "Open weights (non-commercial)": "Poids ouverts (non commercial)",
    "Open weights (restricted use)": "Poids ouverts (usage restreint)",
    "API access": "Accès API",
    "Hosted access (no API)": "Accès hébergé (sans API)",
    "Limited access": "Accès limité",
    "Unreleased": "Non publié",
}

# Les jalons qui ont fait l'histoire (affichés s'ils existent dans le dataset)
MILESTONES = [
    "Theseus", "Perceptron Mark I", "Samuel Neural Checkers", "Neocognitron",
    "NetTalk (transcription)", "LeNet-5", "LSTM", "Deep Blue", "AlexNet", "Word2Vec (large)",
    "AlphaGo Lee", "Transformer", "BERT-Large", "GPT-2 (1.5B)", "GPT-3 175B (davinci)",
    "AlphaFold 2", "DALL-E", "GPT-4 (Mar 2023)", "GPT-4o", "Llama 2-70B", "Gemini 1.0 Ultra",
    "DeepSeek-R1", "GPT-5", "Grok 4",
    "Claude Mythos Preview", "DeepSeek-V4-Pro", "Claude Mythos 5", "Kimi K3",
    "GPT-6 Astra", "Mistral Large 4", "Claude Fable 5.2", "Gemini 4 Carbon",
]

ERAS = [
    (1950, 1974, "🌱 Les pionniers"),
    (1974, 1980, "❄️ Premier hiver de l'IA"),
    (1980, 1987, "🧠 Systèmes experts"),
    (1987, 1993, "❄️ Second hiver"),
    (1993, 2012, "📊 Le machine learning statistique"),
    (2012, 2017, "🔥 La révolution deep learning"),
    (2017, 2022, "⚡ L'ère des Transformers"),
    (2022, 2100, "🚀 L'ère des LLM et de l'IA générative"),
]


def _first(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.split(",").str[0].str.strip().replace("", np.nan)


def load(filename: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / filename, low_memory=False)
    df["date"] = pd.to_datetime(df["Publication date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["year"] = df["date"].dt.year.astype(int)
    df["decimal_year"] = df["year"] + (df["date"].dt.dayofyear - 1) / 365.25

    df["org_main"] = _first(df.get("Organization", pd.Series(index=df.index, dtype=str)))
    df["domain_main"] = _first(df.get("Domain", pd.Series(index=df.index, dtype=str)))
    df["country_main"] = _first(df.get("Country (of organization)", pd.Series(index=df.index, dtype=str)))
    df["country_fr"] = df["country_main"].map(lambda c: COUNTRY_FR.get(c, c) if isinstance(c, str) else c)

    sector = df.get("Organization categorization", pd.Series(index=df.index, dtype=str)).fillna("")
    df["sector"] = np.select(
        [sector.str.contains("Industry") & sector.str.contains("Academia"),
         sector.str.contains("Industry"), sector.str.contains("Academia")],
        ["Industrie + Académique", "Industrie", "Académique"], default="Autre / inconnu")

    if "Model accessibility" in df:
        df["access_fr"] = df["Model accessibility"].map(ACCESS_FR).fillna("Inconnu")
        df["access_group"] = np.select(
            [df["Model accessibility"].fillna("").str.startswith("Open weights"),
             df["Model accessibility"].isin(["API access", "Hosted access (no API)", "Limited access"]),
             df["Model accessibility"] == "Unreleased"],
            ["🔓 Ouvert", "🔐 Fermé (API/hébergé)", "🙈 Non publié"], default="❓ Inconnu")
    else:
        df["access_fr"] = "Inconnu"
        df["access_group"] = "❓ Inconnu"

    df["era"] = df["year"].map(era_of)
    return df.sort_values("date").reset_index(drop=True)


def era_of(year: int) -> str:
    for start, end, name in ERAS:
        if start <= year < end:
            return name
    return ERAS[0][2]


def explode_col(df: pd.DataFrame, col: str, new: str) -> pd.DataFrame:
    """Une ligne par valeur pour les colonnes multi-valeurs ('USA,France')."""
    out = df.dropna(subset=[col]).copy()
    out[new] = out[col].astype(str).str.split(",")
    out = out.explode(new)
    out[new] = out[new].str.strip()
    # éviter de compter deux fois le même pays/domaine pour un modèle
    return out.drop_duplicates(subset=["Model", "date", new])


def compute_trend(df: pd.DataFrame, start: float, end: float, col: str = "Training compute (FLOP)"):
    """Régression log10(compute) ~ année. Renvoie (pente, intercept, doublement en mois, n)."""
    d = df[(df["decimal_year"] >= start) & (df["decimal_year"] < end)].dropna(subset=[col])
    d = d[d[col] > 0]
    if len(d) < 5:
        return None
    slope, intercept = np.polyfit(d["decimal_year"], np.log10(d[col]), 1)
    doubling_months = 12 * np.log10(2) / slope if slope > 0 else np.inf
    return slope, intercept, doubling_months, len(d)


def race_frames(df: pd.DataFrame, top: int = 12) -> pd.DataFrame:
    """Nombre cumulé de modèles par organisation et par année (pour la course animée)."""
    d = explode_col(df, "Organization", "org")
    counts = d.groupby(["year", "org"]).size().unstack(fill_value=0).sort_index()
    years = range(int(counts.index.min()), int(counts.index.max()) + 1)
    cum = counts.reindex(years, fill_value=0).cumsum()
    long = cum.stack().rename("cumul").reset_index()
    long.columns = ["year", "org", "cumul"]
    long = long[long["cumul"] > 0]
    long["rank"] = long.groupby("year")["cumul"].rank(method="first", ascending=False)
    return long[long["rank"] <= top].sort_values(["year", "cumul"])


def quiz_pool(df: pd.DataFrame) -> pd.DataFrame:
    col = "Training compute (FLOP)"
    return df.dropna(subset=[col])[["Model", "org_main", "year", col]].drop_duplicates("Model")


def fmt_big(x: float, unit: str = "") -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    for p, s in [(1e24, " Y"), (1e21, " Z"), (1e18, " E"), (1e15, " P"), (1e12, " T"), (1e9, " G"), (1e6, " M"), (1e3, " k")]:
        if abs(x) >= p:
            return f"{x / p:,.1f}{s}{unit}".replace(",", " ")
    return f"{x:,.0f}{unit}".replace(",", " ")


def fmt_sci(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)) or x <= 0:
        return "—"
    e = int(np.floor(np.log10(x)))
    return f"{x / 10**e:.1f}×10^{e}"
