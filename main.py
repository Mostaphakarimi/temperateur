"""
Prédiction de la température du jour suivant
Utilise une série temporelle avec scikit-learn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. GÉNÉRATION DE DONNÉES SIMULÉES
# ─────────────────────────────────────────────

def generate_temperature_data(n_days=365, seed=42):
    """
    Génère un historique de températures simulé avec :
    - tendance saisonnière (sinusoïde)
    - bruit aléatoire
    - auto-corrélation (les jours consécutifs sont liés)
    """
    np.random.seed(seed)
    dates = pd.date_range(start="2024-01-01", periods=n_days, freq="D")
    
    t = np.arange(n_days)
    seasonal = 12 * np.sin(2 * np.pi * t / 365 - 1.2)  # variation saisonnière
    trend    = 0.01 * t                                   # légère tendance haussière
    noise    = np.random.normal(0, 2, n_days)             # bruit gaussien

    temps = np.zeros(n_days)
    temps[0] = 15 + seasonal[0] + noise[0]
    for i in range(1, n_days):
        temps[i] = 15 + seasonal[i] + trend[i] + 0.6 * (temps[i-1] - 15) * 0.3 + noise[i]

    df = pd.DataFrame({"date": dates, "temperature": np.round(temps, 1)})
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING — LAGS
# ─────────────────────────────────────────────

def create_lag_features(df, lags=3):
    """
    Crée des colonnes de lags : t-1, t-2, ..., t-n
    La cible est la température du lendemain.
    """
    df = df.copy()
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df["temperature"].shift(lag)
    df["target"] = df["temperature"].shift(-1)  # T+1
    df = df.dropna()
    return df


# ─────────────────────────────────────────────
# 3. ENTRAÎNEMENT DES MODÈLES
# ─────────────────────────────────────────────

def train_models(X_train, y_train):
    """Entraîne 3 modèles : linéaire, polynomial, Ridge."""
    models = {
        "Régression Linéaire": LinearRegression(),
        "Polynomiale (deg 2)": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("reg",  LinearRegression())
        ]),
        "Ridge (L2, λ=1)": Ridge(alpha=1.0)
    }
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


# ─────────────────────────────────────────────
# 4. ÉVALUATION
# ─────────────────────────────────────────────

def evaluate_models(models, X_test, y_test):
    """Calcule MAE, RMSE, R² pour chaque modèle."""
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        results.append({
            "Modèle":  name,
            "MAE":     round(mean_absolute_error(y_test, y_pred), 3),
            "RMSE":    round(np.sqrt(mean_squared_error(y_test, y_pred)), 3),
            "R²":      round(r2_score(y_test, y_pred), 4)
        })
    return pd.DataFrame(results)


# ─────────────────────────────────────────────
# 5. PRÉDICTION DU JOUR SUIVANT
# ─────────────────────────────────────────────

def predict_tomorrow(model, df_features, lags=3):
    """Utilise les dernières valeurs connues pour prédire demain."""
    last_values = df_features["temperature"].values[-lags:][::-1]
    X_new = last_values.reshape(1, -1)
    prediction = model.predict(X_new)[0]
    return round(prediction, 1)


# ─────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────

def plot_history_and_predictions(df, models, X_test, y_test, df_features):
    """Génère le graphique principal."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle("Prédiction de température — Série temporelle", fontsize=15, fontweight='bold')

    # — Panneau 1 : historique + prédictions test
    ax = axes[0]
    dates_test = df["date"].iloc[-len(y_test):]
    ax.plot(df["date"], df["temperature"], color="#378ADD", linewidth=1.0, alpha=0.6, label="Températures réelles")

    colors = ["#D85A30", "#1D9E75", "#7F77DD"]
    for (name, model), color in zip(models.items(), colors):
        y_pred = model.predict(X_test)
        ax.plot(dates_test, y_pred, color=color, linewidth=1.4, linestyle="--", label=f"Prédit — {name}")

    ax.set_ylabel("Température (°C)")
    ax.set_title("Historique et prédictions sur le jeu de test")
    ax.legend(fontsize=9, loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.grid(alpha=0.2)

    # — Panneau 2 : résidus
    ax2 = axes[1]
    best_model = list(models.values())[0]
    y_pred_best = best_model.predict(X_test)
    residuals = y_test - y_pred_best
    ax2.bar(dates_test, residuals,
            color=["#3B6D11" if r >= 0 else "#A32D2D" for r in residuals],
            alpha=0.7, width=0.8)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Résidu (°C)")
    ax2.set_title("Résidus — Régression linéaire (réel − prédit)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig("resultats_prediction.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("→ Graphique sauvegardé : resultats_prediction.png")


def plot_scatter(models, X_test, y_test):
    """Diagramme réel vs prédit pour chaque modèle."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Réel vs Prédit — tous modèles", fontsize=13, fontweight='bold')
    colors = ["#378ADD", "#D85A30", "#7F77DD"]

    for ax, (name, model), color in zip(axes, models.items(), colors):
        y_pred = model.predict(X_test)
        ax.scatter(y_test, y_pred, alpha=0.5, s=18, color=color)
        lims = [min(y_test.min(), y_pred.min()) - 1, max(y_test.max(), y_pred.max()) + 1]
        ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Réel (°C)")
        ax.set_ylabel("Prédit (°C)")
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig("scatter_reel_vs_predit.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("→ Graphique sauvegardé : scatter_reel_vs_predit.png")


# ─────────────────────────────────────────────
# 7. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  PRÉDICTION DE TEMPÉRATURE — scikit-learn")
    print("=" * 55)

    LAGS = 3

    # Données
    df = generate_temperature_data(n_days=365)
    print(f"\n[1] Données générées : {len(df)} jours ({df['date'].min().date()} → {df['date'].max().date()})")

    # Features
    df_feat = create_lag_features(df, lags=LAGS)
    feature_cols = [f"lag_{i}" for i in range(1, LAGS + 1)]
    X = df_feat[feature_cols].values
    y = df_feat["target"].values
    print(f"[2] Features créées : {feature_cols} → {len(X)} échantillons")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    print(f"[3] Split : {len(X_train)} entraînement / {len(X_test)} test")

    # Entraînement
    models = train_models(X_train, y_train)
    print("[4] Modèles entraînés : Linéaire, Polynomiale, Ridge")

    # Évaluation
    eval_df = evaluate_models(models, X_test, y_test)
    print("\n[5] Résultats d'évaluation :")
    print(eval_df.to_string(index=False))

    # Sauvegarde CSV
    eval_df.to_csv("evaluation_modeles.csv", index=False)
    df.to_csv("historique_temperatures.csv", index=False)
    df_feat.to_csv("features_lags.csv", index=False)
    print("\n→ CSV sauvegardés : evaluation_modeles.csv, historique_temperatures.csv, features_lags.csv")

    # Prédiction demain
    print("\n[6] Prédiction du jour suivant :")
    for name, model in models.items():
        pred = predict_tomorrow(model, df, lags=LAGS)
        print(f"   {name:30s} → {pred} °C")

    # Graphiques
    print("\n[7] Génération des graphiques...")
    plot_history_and_predictions(df, models, X_test, y_test, df_feat)
    plot_scatter(models, X_test, y_test)

    print("\n✓ Terminé.")


if __name__ == "__main__":
    main()
