# 🧪 Le Labo de l'IA

Une app Streamlit sur l'évolution de l'intelligence artificielle de 1950 à aujourd'hui,
construite à partir des données Epoch AI (« Data on AI Models »).

## Lancer l'app (WSL / Ubuntu)

```bash
cd ia_evolution
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Ouvre ensuite http://localhost:8501 dans ton navigateur Windows.

## Structure

```
ia_evolution/
├── app.py              # l'interface Streamlit (8 onglets)
├── ia_data.py          # chargement et calculs (pandas pur)
├── data/               # les 4 CSV Epoch AI
├── .streamlit/config.toml  # thème sombre néon
└── requirements.txt
```

## Les onglets

| Onglet | Contenu |
|---|---|
| 🧬 Le Labo | Chiffres clés, frise des jalons historiques, ères de l'IA |
| 📈 Explosion du compute | Nuage log + lois de croissance (temps de doublement calculé) |
| 🏁 Course des labos | Course animée du nombre de modèles par organisation, industrie vs académique |
| 🌍 Géopolitique | Carte du monde, USA vs Chine, modèles français |
| 🔓 Ouvert vs fermé | Part des poids ouverts au fil du temps, qui ouvre ses modèles |
| 💸 Coût & matériel | Coût d'entraînement, puces utilisées, taille des clusters |
| 🔎 Explorateur | Recherche + fiche détaillée d'un modèle |
| 🎮 Quiz | « Lequel a consommé le plus de FLOP ? » |

La barre latérale permet de choisir le jeu de données et de filtrer par période, domaine et organisation.

## Mettre à jour les données

Télécharge les nouveaux CSV sur https://epoch.ai/data/ai-models-documentation/downloads
et remplace ceux du dossier `data/` en gardant les mêmes noms.

Données : Epoch AI, « Data on AI Models », licence CC BY 4.0.
