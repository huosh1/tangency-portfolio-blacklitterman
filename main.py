# --- Workshop 2: Multi-assets Tangency Portfolio + Black–Litterman (ESG) ---

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import warnings
warnings.simplefilter("ignore", FutureWarning)

# ---------- Paramètres ----------
symbols = [
    "EN.PA",    # Bouygues
    "ENGI.PA",  # Engie
    "TTE.PA",   # TotalEnergies
    "SU.PA",    # Schneider Electric
    "CAP.PA",   # Capgemini
    "MC.PA",    # LVMH
    "BGRN"      # iShares Global Green Bond ETF (USD)
]
names = ["Bouygues","Engie","Total","Schneider","Cap Gemini","LVMH","Green Bond"]

start = "2018-11-27"
end   = "2025-09-30"
per_year = 12                          # fréquence mensuelle
split_date = "2023-05-31"              # fin apprentissage (<=), backtest (>)
rf = 0.0                               # r_f = 0% (comme l'énoncé)

# ---------- 1) Données: prix -> rendements mensuels (arithm.) ----------
px = yf.download(symbols, start=start, end=end, auto_adjust=False, progress=False)["Adj Close"]

# Fin de mois + % change arithmétique
px_m = px.resample("ME").last()
ret_m = px_m.pct_change().dropna(how="any")

# Option: renommer colonnes pour un tableau plus lisible
ret_m.columns.name = "Ticker"

# Data check rapide (facultatif, non bloquant)
print("\nAperçu rendements mensuels (5 premières lignes):")
print(ret_m.head().to_string())

# ---------- 2) Split apprentissage / backtest ----------
learn = ret_m.loc[:split_date]
test  = ret_m.loc[pd.Timestamp(split_date) + pd.offsets.Day(1):]

n = learn.shape[1]
e = np.ones((n,1))

print(f"\nLearning obs: {learn.shape[0]} — Backtest obs: {test.shape[0]}")

# ---------- Utilitaires ----------
def unbiased_cov(R: pd.DataFrame, per_year: int = 12) -> np.ndarray:
    """
    Estimation non-biaisée de Σ annualisée (formule de l'énoncé Workshop 1/2).
    Σ_unb = Σ_sample * (T-1)/(T-n-2) * annualisation
    """
    T, n = R.shape
    S = np.cov(R.values, rowvar=False, bias=False)  # (T-1) au dénominateur
    Sigma = S * (T-1)/(T - n - 2) * per_year
    return Sigma

def tp_weights(mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """
    Poids du Tangency Portfolio (Maximum Sharpe) SANS actif sans risque dans le panier:
    w ∝ Σ^{-1} μ_excess, puis normalisation via A = μ' Σ^{-1} e → w = (1/A) Σ^{-1} μ
    avec rf=0 donc μ_excess = μ.
    """
    invS = np.linalg.inv(Sigma)
    A = (mu.reshape(1,-1) @ invS @ e).item()
    w = (1.0/A) * (invS @ mu.reshape(-1,1))
    return w  # (n x 1)

def realized_portfolio_return(R: pd.DataFrame, w: np.ndarray, per_year: int = 12) -> float:
    """ Rendement annualisé ex-post d'un portefeuille sur échantillon R (mensuel). """
    rp = (R.values @ w.reshape(-1,1)).ravel()
    return float(np.mean(rp) * per_year)

def print_weights_table(w: np.ndarray, title: str, tickers: list, labels: list):
    s = pd.Series(w.ravel(), index=tickers)
    df = pd.DataFrame({"Weight": s})
    df["Weight %"] = df["Weight"].map(lambda x: f"{x:,.2%}")
    df.index.name = "Ticker"
    print(f"\n{title}")
    print(df[["Weight %"]].to_string())

# ---------- 3) Estimation stratégique (TP "classique") ----------
# μ = moyenne mensuelle * 12 (annualisée) – rf ; ici rf=0 donc μ = mean*12
mu_hat = learn.mean().values * per_year - rf
Sigma_unb = unbiased_cov(learn, per_year)

w_tp = tp_weights(mu_hat, Sigma_unb)
print_weights_table(w_tp, "Tangency Portfolio (unbiased Σ, rf=0%) — Strategic allocation", learn.columns.tolist(), names)

ret_expost_tp = realized_portfolio_return(test, w_tp, per_year)
print(f"\nRealized annualized return (backtest) — TP strategic: {ret_expost_tp:0.2%}")

# ---------- 4) Black–Litterman avec vues ESG ----------
# Notes ESG (comme l'énoncé) -> signal directionnel (négatif = moins bon, positif = meilleur)
# Hypothèse: on transforme en vues Q = μ + θ * note * vol
vol_hat = np.sqrt(np.diag(Sigma_unb))           # vol annualisée
note = np.zeros(n)
# Aligné à l'ordre: Bouygues, Engie, Total, Schneider, Capgemini, LVMH, Green Bond
# Bouygues  -2 ; Engie -1 ; Total -2 ; Schneider +1 ; Capgemini +2 ; LVMH +1 ; Green Bond +2
assign = [-2, -1, -2, +1, +2, +1, +2]
note[:] = np.array(assign, dtype=float)

theta = 0.2                                     # intensité des vues
Q = mu_hat + vol_hat * note * theta             # vues en "retours annuels attendus"
tau = 0.5                                       # confiance relative vs prior (μ, Σ)
Omega = np.diag(np.diag(Sigma_unb))             # incertitude des vues: diag(var_i)

# μ_mixed = [ (τΣ)^-1 + Ω^-1 ]^-1 [ (τΣ)^-1 μ + Ω^-1 Q ]
inv_tauSigma = np.linalg.inv(tau * Sigma_unb)
inv_Omega = np.linalg.inv(Omega)
mu_mixed = np.linalg.inv(inv_tauSigma + inv_Omega) @ (inv_tauSigma @ mu_hat.reshape(-1,1) + inv_Omega @ Q.reshape(-1,1))
mu_mixed = mu_mixed.ravel()

# 2 variantes tactiques:
# (i) Vues directes Q (sans incertitude)
w_tp_Q = tp_weights(Q, Sigma_unb)
# (ii) Vues BL "mixées" (Bayésien)
w_tp_BL = tp_weights(mu_mixed, Sigma_unb)

print_weights_table(w_tp_Q,  "TP with direct views Q (no uncertainty)", learn.columns.tolist(), names)
print_weights_table(w_tp_BL, "TP with Black–Litterman mixed μ (tau=0.5, Ω=diag(Var))", learn.columns.tolist(), names)

ret_expost_Q  = realized_portfolio_return(test, w_tp_Q,  per_year)
ret_expost_BL = realized_portfolio_return(test, w_tp_BL, per_year)

print(f"\nRealized annualized return (backtest) — TP direct Q: {ret_expost_Q:0.2%}")
print(f"Realized annualized return (backtest) — TP Black–Litterman: {ret_expost_BL:0.2%}")

# ---------- 5) Petits graphiques (optionnels) ----------
try:
    # Barplots des poids
    def barplot_weights(w, title):
        plt.figure(figsize=(9,4))
        plt.bar(range(n), w.ravel())
        plt.xticks(range(n), names, rotation=30, ha="right")
        plt.title(title)
        plt.ylim(-1.0, 2.0)
        plt.tight_layout()
        plt.show()

    barplot_weights(w_tp,   "Weights — TP strategic (unbiased Σ)")
    barplot_weights(w_tp_Q, "Weights — TP with direct views Q")
    barplot_weights(w_tp_BL,"Weights — TP Black–Litterman (mixed μ)")
except Exception as ex:
    # Si tu es en TTY sans backend graphique, ce bloc peut être ignoré
    print("\n[Info] Impossible d'afficher les graphiques (backend matplotlib).", ex)

# ---------- Résumé comparatif (backtest) ----------

def realized_volatility(R: pd.DataFrame, w: np.ndarray, per_year: int = 12) -> float:
    """Volatilité annualisée ex-post du portefeuille."""
    rp = (R.values @ w.reshape(-1,1)).ravel()
    return float(np.std(rp, ddof=1) * np.sqrt(per_year))

def realized_sharpe(R: pd.DataFrame, w: np.ndarray, per_year: int = 12, rf: float = 0.0) -> float:
    """Ratio de Sharpe ex-post annualisé (rf=0 ici)."""
    rp = (R.values @ w.reshape(-1,1)).ravel()
    mean_rp = np.mean(rp) * per_year
    vol_rp = np.std(rp, ddof=1) * np.sqrt(per_year)
    return float((mean_rp - rf) / vol_rp)

# Calcul des métriques pour chaque portefeuille
summary = pd.DataFrame({
    "Model": ["TP Strategic", "TP Direct Q", "TP Black–Litterman"],
    "Return (annualized)": [
        realized_portfolio_return(test, w_tp, per_year),
        realized_portfolio_return(test, w_tp_Q, per_year),
        realized_portfolio_return(test, w_tp_BL, per_year)
    ],
    "Volatility (annualized)": [
        realized_volatility(test, w_tp, per_year),
        realized_volatility(test, w_tp_Q, per_year),
        realized_volatility(test, w_tp_BL, per_year)
    ],
    "Sharpe ratio": [
        realized_sharpe(test, w_tp, per_year, rf),
        realized_sharpe(test, w_tp_Q, per_year, rf),
        realized_sharpe(test, w_tp_BL, per_year, rf)
    ]
})

# Format et affichage
summary = summary.set_index("Model")
summary = summary.applymap(lambda x: f"{x:.2%}" if isinstance(x, float) else x)
print("\n===== Performance Summary (Backtest) =====")
print(summary.to_string())
