# Prédiction de Température — scikit-learn

## Description
Application de prédiction de la température du jour suivant à partir d'un historique,
utilisant une série temporelle et plusieurs modèles de Machine Learning avec scikit-learn.

## Structure du projet
```
temperature_prediction/
├── main.py                     # Script principal
├── requirements.txt            # Dépendances Python
├── README.md                   # Ce fichier
```

## Fichiers générés après exécution
```
├── historique_temperatures.csv # Données simulées (365 jours)
├── features_lags.csv           # Features avec lags créés
├── evaluation_modeles.csv      # Tableau comparatif des modèles
├── resultats_prediction.png    # Graphique historique + résidus
└── scatter_reel_vs_predit.png  # Diagramme réel vs prédit
```

## Installation
```bash
pip install -r requirements.txt
```

## Utilisation
```bash
python main.py
```

## Pipeline ML
1. **Génération de données** : série temporelle simulée (saisonnalité + bruit + auto-corrélation)
2. **Feature Engineering** : création de variables lag (t-1, t-2, t-3)
3. **Split** : 80% entraînement / 20% test (sans mélange — respect de l'ordre temporel)
4. **Modèles entraînés** :
   - Régression Linéaire (`LinearRegression`)
   - Régression Polynomiale degré 2 (`PolynomialFeatures + LinearRegression`)
   - Régression Ridge L2 (`Ridge(alpha=1.0)`)
5. **Évaluation** : MAE, RMSE, R²
6. **Prédiction** : température du lendemain à partir des 3 derniers jours connus

## Métriques clés
| Métrique | Description |
|----------|-------------|
| MAE      | Erreur absolue moyenne (°C) |
| RMSE     | Racine de l'erreur quadratique moyenne (°C) |
| R²       | Coefficient de détermination (1 = parfait) |

## Concepts scikit-learn utilisés
- `LinearRegression` — régression OLS classique
- `PolynomialFeatures` — expansion des features en degrés supérieurs
- `Pipeline` — chaîne de transformations + modèle
- `Ridge` — régression régularisée L2 (réduit le surapprentissage)
- `train_test_split` — découpage temporel des données
- `mean_absolute_error`, `mean_squared_error`, `r2_score` — métriques d'évaluation
