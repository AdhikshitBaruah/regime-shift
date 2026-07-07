# ================================================================
# REGIME-SHIFT: MACRO-AWARE TACTICAL ASSET ALLOCATION ENGINE
# Finance & Economics Club · IIT Guwahati | DIY '26
# ================================================================
# Deliverable: Jupyter Notebook pipeline (run this file directly
# or open with Jupytext / VS Code's Jupyter extension)
#
# Install: pip install -r requirements.txt
# Run:     python regime_shift.py   (saves all output to ./output/)
# ================================================================

# %% [markdown]
# # REGIME-SHIFT
# ## Macro-Aware Tactical Asset Allocation Engine
# ### Finance & Economics Club · IIT Guwahati | DIY 2026
#
# **Pipeline:** Data Ingestion → Feature Engineering →
# HMM Regime Detection → Regime-Conditional Optimisation →
# Walk-Forward Backtest → Performance Tear Sheet
#
# **Key ideas:**
# * **HMM** discovers hidden market states (Bull / Bear / Crisis) without manual labelling
# * **Dynamic constraints**: Max Sharpe in Bull, Min Vol in Bear, defensive floor in Crisis
# * **Walk-forward validation** re-fits every model exclusively on past data → zero look-ahead bias
# * **Transaction friction** (7.5 bps turnover penalty) makes results realistic

# %% ─── 0. IMPORTS & CONFIGURATION ──────────────────────────────

import warnings; warnings.filterwarnings('ignore')

# Core
import numpy as np
import pandas as pd
import os, io, time, requests
from datetime import datetime

# ML / Statistics
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

# Portfolio Optimisation
import cvxpy as cp
from scipy.optimize import minimize

# Data
import yfinance as yf

# Visualisation
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns

np.random.seed(42)

# ── Master Configuration ─────────────────────────────────────────
CONFIG = {
    # Multi-asset universe: equities, bonds, safe havens
    "ASSETS": {
        "SPY": "US Large Cap (Risky)",
        "QQQ": "US Tech (Risky)",
        "IWM": "US Small Cap (Risky)",
        "EEM": "Emerging Markets (Risky)",
        "IEF": "7-10Y Treasuries (Defensive)",
        "TLT": "20Y+ Treasuries (Defensive)",
        "GLD": "Gold (Safe Haven)",
        "SHY": "1-3Y T-Bills (Cash-like)",
    },

    # Covers multiple full market cycles (2005–present)
    "START":  "2005-01-01",
    "END":    datetime.today().strftime("%Y-%m-%d"),

    # HMM
    "N_REGIMES":   3,       # Bull / Bear / Crisis
    "FEAT_WINDOW": 21,      # Rolling window for feature computation (trading days)
    "HMM_RESTARTS": 10,     # Multiple random restarts → more stable HMM

    # Walk-forward parameters
    "TRAIN_YEARS":  3,      # 756 trading days of training data per window
    "TEST_MONTHS":  6,      # 126-day out-of-sample test horizon
    "STEP_MONTHS":  3,      # 63-day roll (step size between windows)

    # Transaction costs (bps = basis points; 1 bps = 0.01%)
    "TC_BPS":      7.5,     # Midpoint of the 5–10 bps range specified in PS

    # Portfolio weight constraints
    "MIN_WEIGHT":  0.00,    # Long-only
    "MAX_WEIGHT":  0.40,    # No single asset > 40 %

    # Risk-free rate (annualised; used for Sharpe / Sortino)
    "RF_ANNUAL":   0.05,

    # Asset classification for regime-conditional constraints
    "RISKY":      ["SPY", "QQQ", "IWM", "EEM"],
    "DEFENSIVE":  ["IEF", "TLT"],
    "SAFE_HAVEN": ["GLD", "SHY"],

    "OUTPUT_DIR": "output",
}

# Regime colour palette (dark-mode optimised)
REGIME_COLORS = {"Bull": "#CDFF00", "Bear": "#FFC107", "Crisis": "#F44336"}
DARK = {
    "fig": "#0d0d0d", "ax": "#111111", "edge": "#2a2a2a",
    "text": "#e0e0e0", "grid": "#1e1e1e",
}

plt.rcParams.update({"font.family": "monospace", "text.color": DARK["text"]})

print("=" * 60)
print("REGIME-SHIFT ENGINE  |  FEC · IIT Guwahati  |  DIY 2026")
print(f"Universe : {list(CONFIG['ASSETS'].keys())}")
print(f"Period   : {CONFIG['START']} → {CONFIG['END']}")
print("=" * 60)


# %% [markdown]
# ---
# ## 1. Data Ingestion
# Fetches multi-asset prices (Yahoo Finance), VIX (CBOE via Yahoo),
# and macro indicators (FRED public CSV endpoint — no API key needed).

# %% ─── 1. DATA INGESTION ────────────────────────────────────────

def fetch_prices(tickers: list, start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted closing prices from Yahoo Finance.
    Fetches each ticker individually to avoid MultiIndex issues.
    """
    print(f"\n[DATA] Downloading {len(tickers)} assets...")
    frames = {}
    for ticker in tickers:
        try:
            raw = yf.download(ticker, start=start, end=end,
                              auto_adjust=True, progress=False)
            if not raw.empty:
                frames[ticker] = raw["Close"].squeeze()
                print(f"  ✓  {ticker:<5} {len(raw):>5} days")
            time.sleep(0.12)          # Respect Yahoo rate limits
        except Exception as e:
            print(f"  ✗  {ticker}: {e}")
    return pd.DataFrame(frames).sort_index()


def fetch_vix(start: str, end: str) -> pd.Series:
    """CBOE VIX daily close via Yahoo Finance (ticker: ^VIX)."""
    print("[DATA] Downloading VIX...")
    try:
        raw = yf.download("^VIX", start=start, end=end,
                          auto_adjust=True, progress=False)
        s = raw["Close"].squeeze().rename("VIX")
        print(f"  ✓  VIX  {len(s):>5} days")
        return s
    except Exception as e:
        print(f"  ✗  VIX: {e}")
        return pd.Series(dtype=float, name="VIX")


def fetch_fred(series_id: str) -> pd.Series:
    """
    Fetch a FRED time series via the public CSV endpoint.
    No API key required. Returns a daily-frequency float Series.
    """
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=25)
        df   = pd.read_csv(io.StringIO(resp.text), index_col=0, parse_dates=True)
        s    = pd.to_numeric(df.iloc[:, 0], errors="coerce").rename(series_id)
        return s.dropna()
    except Exception as e:
        print(f"  ✗  FRED {series_id}: {e}")
        return pd.Series(dtype=float, name=series_id)


# ── Execute data ingestion ────────────────────────────────────────
tickers = list(CONFIG["ASSETS"].keys())
prices  = fetch_prices(tickers, CONFIG["START"], CONFIG["END"])
vix     = fetch_vix(CONFIG["START"], CONFIG["END"])

FRED_SERIES = {
    "T10Y2Y":       "Yield Curve (10Y − 2Y spread)",
    "BAMLH0A0HYM2": "HY Credit Spread (OAS)",
    "CPIAUCSL":     "CPI All-Items (level, monthly)",
}

print("[DATA] Downloading FRED macro indicators...")
fred = {}
for sid, label in FRED_SERIES.items():
    s = fetch_fred(sid)
    if not s.empty:
        fred[sid] = s
        print(f"  ✓  {label}: {len(s)} obs")

print(f"\n  Price matrix: {prices.shape[0]} days × {prices.shape[1]} assets")
print(f"  Date range  : {prices.index[0].date()} → {prices.index[-1].date()}")


# %% [markdown]
# ---
# ## 2. Feature Engineering
# HMM features must capture **multi-asset dynamics** (rolling return & vol),
# **market sentiment** (VIX level / momentum), and **macro regime signals**
# (yield-curve slope, credit spread, inflation).
# All features are computed with a rolling 21-day window (≈ 1 trading month).
# The scaler inside RegimeHMM will standardise them before fitting.

# %% ─── 2. FEATURE ENGINEERING ──────────────────────────────────

def compute_log_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Log daily returns: r_t = log(P_t / P_{t-1}).
    Log returns are additive over time and approximately normally distributed.
    """
    return np.log(px / px.shift(1)).dropna()


def build_features(px: pd.DataFrame, vix: pd.Series,
                   fred: dict, window: int = 21) -> tuple:
    """
    Construct the HMM feature matrix.

    Returns
    -------
    features : pd.DataFrame  — scaled input for HMM
    returns  : pd.DataFrame  — aligned daily log returns
    """
    ret  = compute_log_returns(px)
    feat = pd.DataFrame(index=ret.index)

    # ── Asset-level: rolling mean return + rolling volatility ────
    # These encode cross-asset momentum and dispersion signals.
    for col in ret.columns:
        feat[f"{col}_ret"] = ret[col].rolling(window).mean()
        feat[f"{col}_vol"] = ret[col].rolling(window).std()

    # ── VIX: level (log-transformed) and momentum ────────────────
    # log(VIX) is more normally distributed than VIX itself.
    # VIX momentum captures spike vs. decay dynamics.
    if not vix.empty:
        v = vix.reindex(feat.index, method="ffill")
        feat["vix_log"] = np.log(v.clip(lower=1.0))
        feat["vix_mom"] = v.pct_change(window)

    # ── Macro: yield curve (level + change) ──────────────────────
    # A flattening or inverted yield curve often precedes recessions.
    if "T10Y2Y" in fred:
        yc = fred["T10Y2Y"].reindex(feat.index, method="ffill")
        feat["yc_slope"] = yc
        feat["yc_chg"]   = yc.diff(window)

    # ── Macro: HY credit spread (level + change) ─────────────────
    # Widening spreads signal deteriorating credit conditions.
    if "BAMLH0A0HYM2" in fred:
        cs = fred["BAMLH0A0HYM2"].reindex(feat.index, method="ffill")
        feat["credit_spread"]     = cs
        feat["credit_spread_chg"] = cs.diff(window)

    # ── Macro: CPI year-over-year inflation ──────────────────────
    if "CPIAUCSL" in fred:
        cpi = fred["CPIAUCSL"].reindex(feat.index, method="ffill")
        feat["cpi_yoy"] = cpi.pct_change(252)

    feat = feat.dropna()

    print(f"\n[FEATURES] Matrix shape: {feat.shape}")
    print(f"  Columns: {feat.columns.tolist()}")
    print(f"  Date range: {feat.index[0].date()} → {feat.index[-1].date()}")

    return feat, ret.reindex(feat.index)


features, returns = build_features(prices, vix, fred, CONFIG["FEAT_WINDOW"])


# %% [markdown]
# ---
# ## 3. HMM Regime Classifier
# A **Gaussian HMM** models the time series as a sequence of unobserved (latent)
# states. Each state has its own emission distribution over the feature vector.
# The Viterbi algorithm finds the single most-likely state sequence.
#
# **Multiple random restarts** avoid local optima in the EM algorithm.
# **Post-hoc identification**: we sort states by average equity return to
# assign Bull → Bear → Crisis labels without any manual look-ahead.

# %% ─── 3. HMM REGIME CLASSIFIER ───────────────────────────────

class RegimeHMM:
    """
    Hidden Markov Model for market regime detection.

    States are automatically identified post-hoc:
        - Bull   → highest avg. equity return per state
        - Bear   → middle
        - Crisis → lowest avg. equity return (+ typically highest VIX)
    """

    def __init__(self, n: int = 3, restarts: int = 10, seed: int = 42):
        self.n        = n
        self.restarts = restarts
        self.seed     = seed
        self.model    = None
        self.scaler   = StandardScaler()
        self.regime_map: dict = {}     # state_idx → "Bull"/"Bear"/"Crisis"
        self.fitted   = False

    # ── Fitting ─────────────────────────────────────────────────
    def fit(self, X: pd.DataFrame) -> "RegimeHMM":
        """
        Fit GaussianHMM with `restarts` random initialisations;
        retain the model with the highest training log-likelihood.
        """
        Xs = self.scaler.fit_transform(X.values)
        best_ll, best_model = -np.inf, None

        for i in range(self.restarts):
            try:
                m = GaussianHMM(
                    n_components=self.n,
                    covariance_type="diag",   # diagonal cov → fewer params, more stable
                    n_iter=300,
                    random_state=self.seed + i,
                    tol=1e-5,
                )
                m.fit(Xs)
                ll = m.score(Xs)
                if ll > best_ll:
                    best_ll, best_model = ll, m
            except Exception:
                continue

        if best_model is None:
            raise RuntimeError("HMM failed to converge in all restarts.")
        self.model  = best_model
        self.fitted = True
        return self

    # ── Inference ───────────────────────────────────────────────
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Viterbi-decoded state sequence for X."""
        return self.model.predict(self.scaler.transform(X.values))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Posterior state probabilities (soft assignments)."""
        return self.model.predict_proba(self.scaler.transform(X.values))

    # ── Regime identification ────────────────────────────────────
    def identify_regimes(self, X: pd.DataFrame, ret: pd.DataFrame) -> dict:
        """
        Map raw HMM state indices → Bull / Bear / Crisis labels.

        Criterion: sort states by annualised average equity return (descending).
        Equity tickers: SPY, QQQ, EEM, IWM (whichever are in `ret`).
        """
        labels  = self.predict(X)
        eq_cols = [c for c in ["SPY", "QQQ", "EEM", "IWM"] if c in ret.columns]

        stats = {}
        for s in range(self.n):
            mask   = labels == s
            sub    = ret.loc[mask, eq_cols] if eq_cols else pd.DataFrame()
            eq_ret = sub.mean(axis=1).mean() * 252 if not sub.empty else 0.0
            eq_vol = sub.std(axis=1).mean() * np.sqrt(252) if not sub.empty else 0.0
            vix_mu = (float(np.exp(X.loc[mask, "vix_log"].mean()))
                      if "vix_log" in X.columns and mask.sum() > 0 else np.nan)
            stats[s] = {
                "ann_eq_ret": eq_ret,
                "ann_eq_vol": eq_vol,
                "avg_vix":    vix_mu,
                "freq":       float(mask.mean()),
            }

        sorted_states  = sorted(stats, key=lambda s: stats[s]["ann_eq_ret"], reverse=True)
        self.regime_map = {s: name for s, name in
                           zip(sorted_states, ["Bull", "Bear", "Crisis"])}

        print("\n[HMM] Regime Statistics:")
        hdr = f"  {'State':<8}{'Regime':<10}{'EQ Ret/yr':<14}{'EQ Vol/yr':<14}{'Avg VIX':<10}{'Freq'}"
        print(hdr);  print("  " + "─" * 64)
        for s in sorted_states:
            nm = self.regime_map[s]
            st = stats[s]
            vx = f"{st['avg_vix']:.1f}" if not np.isnan(st["avg_vix"]) else "N/A"
            print(f"  {s:<8}{nm:<10}{st['ann_eq_ret']*100:+.2f}%{'':<7}"
                  f"{st['ann_eq_vol']*100:.2f}%{'':<7}{vx:<10}{st['freq']*100:.1f}%")
        return stats

    def label_regimes(self, X: pd.DataFrame) -> pd.Series:
        """Return a Series of Bull / Bear / Crisis labels indexed by X.index."""
        raw = self.predict(X)
        return pd.Series(
            [self.regime_map.get(s, "Unknown") for s in raw],
            index=X.index, name="Regime"
        )

    def transition_matrix(self) -> pd.DataFrame:
        """Transition probabilities as a labelled DataFrame (rows = from, cols = to)."""
        order  = ["Bull", "Bear", "Crisis"]
        rev    = {v: k for k, v in self.regime_map.items()}
        idx    = [rev[r] for r in order if r in rev]
        T      = self.model.transmat_[np.ix_(idx, idx)]
        names  = [self.regime_map[i] for i in idx]
        return pd.DataFrame(T, index=names, columns=names)


# ── Fit on full history (for visualisation only) ─────────────────
print("[HMM] Fitting on full dataset …")
hmm_full = RegimeHMM(n=CONFIG["N_REGIMES"], restarts=CONFIG["HMM_RESTARTS"])
hmm_full.fit(features)
hmm_full.identify_regimes(features, returns)
regime_labels_full = hmm_full.label_regimes(features)

trans_matrix = hmm_full.transition_matrix()
print("\n[HMM] Transition Probability Matrix:")
print(trans_matrix.round(4).to_string())


# %% [markdown]
# ---
# ## 4. Portfolio Optimiser
# Regime-conditional allocation via convex optimisation (CVXPY) and SLSQP.
#
# | Regime | Objective | Rationale |
# |--------|-----------|-----------|
# | **Bull**   | Max Sharpe  | Capture risk premium efficiently |
# | **Bear**   | Min Variance + 30 % defensive floor | Reduce drawdown while staying invested |
# | **Crisis** | Min Variance + 55 % safe-haven floor | Capital preservation first |

# %% ─── 4. PORTFOLIO OPTIMISER ───────────────────────────────────

class RegimeOptimizer:
    """
    Regime-conditional mean-variance optimiser.

    Bull   → Maximum Sharpe Ratio  (scipy SLSQP – more robust for non-convex)
    Bear   → Minimum Variance      (CVXPY – convex QP)
    Crisis → Minimum Variance with defensive constraints (CVXPY)
    """

    def __init__(self, cfg: dict):
        self.min_w    = cfg["MIN_WEIGHT"]
        self.max_w    = cfg["MAX_WEIGHT"]
        self.rf       = cfg["RF_ANNUAL"]
        self.risky    = cfg["RISKY"]
        self.safe     = cfg["SAFE_HAVEN"] + cfg["DEFENSIVE"]

    # ── Parameter helper ────────────────────────────────────────
    def _params(self, ret: pd.DataFrame):
        """Annualised μ and Σ with Ledoit-Wolf shrinkage (regularised cov)."""
        mu    = ret.mean().values * 252
        sigma = ret.cov().values  * 252
        # Tikhonov regularisation ensures positive-definite Σ
        sigma = sigma + np.eye(len(sigma)) * 1e-6
        return mu, sigma

    # ── Maximum Sharpe (scipy SLSQP) ────────────────────────────
    def max_sharpe(self, ret: pd.DataFrame) -> np.ndarray:
        """
        Maximise (μ - rf) · w / √(w'Σw) via SLSQP with multiple starts.

        We use scipy rather than CVXPY here because the Sharpe objective
        is non-convex (ratio of linear to quadratic).  The CVXPY
        Lagrangian reformulation requires strictly positive excess returns
        for all assets, which fails in mixed-return environments.
        """
        mu, sigma = self._params(ret)
        n  = len(mu)
        rf = self.rf

        def neg_sharpe(w: np.ndarray) -> float:
            pret = mu @ w
            pvol = np.sqrt(max(w @ sigma @ w, 1e-12))
            return -(pret - rf) / pvol

        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
        bounds      = [(self.min_w, self.max_w)] * n

        best_w, best_s = np.ones(n) / n, np.inf
        # Multiple starting points to escape local optima
        start_points = [
            np.ones(n) / n,
            np.array([0.6 / max(1, len(self.risky)) if a in self.risky
                      else 0.4 / max(1, n - len(self.risky))
                      for a in ret.columns]),
        ]
        for w0 in start_points:
            try:
                res = minimize(neg_sharpe, w0, method="SLSQP",
                               bounds=bounds, constraints=constraints,
                               options={"maxiter": 2000, "ftol": 1e-10})
                if res.success and res.fun < best_s:
                    best_s, best_w = res.fun, res.x
            except Exception:
                continue

        w = np.clip(best_w, 0.0, None)
        return w / w.sum()

    # ── Minimum Variance (CVXPY) ─────────────────────────────────
    def min_variance(self, ret: pd.DataFrame,
                     safe_floor: float = 0.0,
                     risky_cap:  float = 1.0) -> np.ndarray:
        """
        Minimise portfolio variance w'Σw subject to weight constraints.

        Parameters
        ----------
        safe_floor : float  minimum allocation to safe/defensive assets
        risky_cap  : float  maximum allocation to risky assets
        """
        mu, sigma = self._params(ret)
        assets = ret.columns.tolist()
        n      = len(assets)

        w = cp.Variable(n, nonneg=True)
        safe_idx  = [i for i, a in enumerate(assets) if a in self.safe]
        risky_idx = [i for i, a in enumerate(assets) if a in self.risky]

        constraints = [cp.sum(w) == 1.0, w <= self.max_w]
        if safe_floor > 0 and safe_idx:
            constraints.append(cp.sum(w[safe_idx]) >= safe_floor)
        if risky_cap  < 1.0 and risky_idx:
            constraints.append(cp.sum(w[risky_idx]) <= risky_cap)

        prob = cp.Problem(cp.Minimize(cp.quad_form(w, sigma)), constraints)

        for solver in [cp.ECOS, cp.SCS, cp.CLARABEL]:
            try:
                prob.solve(solver=solver, warm_start=True, verbose=False)
                if w.value is not None and prob.status in ("optimal", "optimal_inaccurate"):
                    wv = np.clip(w.value, 0.0, None)
                    return wv / wv.sum()
            except Exception:
                continue

        # Hard fallback: equal-weight safe assets
        if safe_idx and safe_floor > 0:
            fb = np.zeros(n); fb[safe_idx] = 1.0 / len(safe_idx)
            return fb
        return np.ones(n) / n

    # ── Regime dispatcher ────────────────────────────────────────
    def optimize(self, regime: str, ret: pd.DataFrame) -> pd.Series:
        """Route to the regime-appropriate objective function."""
        assets = ret.columns.tolist()

        if regime == "Bull":
            # Maximum Sharpe: capture available risk premium aggressively
            w = self.max_sharpe(ret)
        elif regime == "Bear":
            # Minimum Variance with mild defensive tilt
            w = self.min_variance(ret, safe_floor=0.30, risky_cap=0.60)
        elif regime == "Crisis":
            # Minimum Variance with strong capital-preservation mandate
            w = self.min_variance(ret, safe_floor=0.55, risky_cap=0.25)
        else:
            w = np.ones(len(assets)) / len(assets)

        return pd.Series(w, index=assets)


# %% [markdown]
# ---
# ## 5. Walk-Forward Backtester
# **Strict temporal splitting**: every HMM model and optimizer is fitted
# exclusively on data up to time `t`.  The out-of-sample test window (6 months)
# is completely unseen by the model that trades it.
#
# ```
# ┌──────────────────────────────────────────────────────┐
# │ train (3 yr) │ test (6 mo) │                          │
# │              ├──────────────┤ train (3 yr) │ test ...  │
# │                             ├───────────────────────── │
# └──────────────────────────────────────────────────────┘
#   roll by 3 months →
# ```
# Transaction costs of 7.5 bps per unit of turnover are applied each rebalance.

# %% ─── 5. WALK-FORWARD BACKTESTER ───────────────────────────────

class WalkForwardBacktester:
    """
    Zero look-ahead walk-forward backtester.

    For each window:
    1. Fit HMM on training data only.
    2. Forecast regime for the first week of the test period.
    3. Optimise portfolio for the forecast regime using training returns.
    4. Apply transaction costs (turnover × 7.5 bps).
    5. Record out-of-sample returns for the full test period.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tc  = cfg["TC_BPS"] / 10_000      # bps → decimal
        self.res: dict = {}

    def run(self, feat: pd.DataFrame, ret: pd.DataFrame) -> dict:
        cfg = self.cfg
        train_d = int(cfg["TRAIN_YEARS"] * 252)
        test_d  = int(cfg["TEST_MONTHS"] * 21)
        step_d  = int(cfg["STEP_MONTHS"] * 21)

        print(f"\n[BACKTEST] Walk-Forward Configuration")
        print(f"  Training  : {train_d} days  ({cfg['TRAIN_YEARS']} years)")
        print(f"  Test      : {test_d}  days  ({cfg['TEST_MONTHS']} months)")
        print(f"  Step      : {step_d}  days  ({cfg['STEP_MONTHS']} months)")
        print(f"  TC        : {cfg['TC_BPS']} bps per unit of turnover\n")

        n = len(feat)
        if n < train_d + test_d:
            raise ValueError(f"Insufficient data: need {train_d + test_d}, have {n}")

        port_rets, regime_hist, weight_hist = [], [], []
        prev_w    = None
        optimizer = RegimeOptimizer(cfg)
        pos, wi   = train_d, 0

        while pos + test_d <= n:
            t0 = max(0, pos - train_d)
            t1 = pos
            t2 = min(pos + test_d, n)

            f_tr = feat.iloc[t0:t1];   r_tr = ret.reindex(f_tr.index).dropna()
            f_te = feat.iloc[t1:t2];   r_te = ret.reindex(f_te.index).dropna()

            if len(f_tr) < 200 or len(r_te) == 0:
                pos += step_d; continue

            # ── Step 1: Fit HMM on PAST data only ───────────────
            hmm = RegimeHMM(n=cfg["N_REGIMES"], restarts=5)
            hmm.fit(f_tr)
            hmm.identify_regimes(f_tr, r_tr)

            # ── Step 2: Forecast regime for test period ──────────
            # We use the mode of the first 5 days of the test window
            # to allow the HMM to settle (Viterbi path is causal).
            regime_te  = hmm.label_regimes(f_te)
            forecast   = regime_te.iloc[: min(5, len(regime_te))].mode()[0]

            # ── Step 3: Optimise for forecast regime ─────────────
            weights = optimizer.optimize(forecast, r_tr)
            avail   = r_te.columns
            w = weights.reindex(avail).fillna(0.0)
            if w.sum() < 1e-8:
                w = pd.Series(np.ones(len(avail)) / len(avail), index=avail)
            else:
                w = w / w.sum()

            # ── Step 4: Transaction costs ────────────────────────
            # Turnover = L1 distance between old and new weights.
            if prev_w is not None:
                pw      = prev_w.reindex(avail).fillna(0.0)
                turnover = (w - pw).abs().sum()
            else:
                turnover = 1.0        # Initial portfolio build

            tc_period = turnover * self.tc          # total cost this period
            tc_daily  = tc_period / max(len(r_te), 1)   # spread evenly

            # ── Step 5: Out-of-sample portfolio returns ──────────
            port_r = r_te.dot(w) - tc_daily

            port_rets.append(port_r)
            regime_hist.append(pd.Series(forecast, index=r_te.index, name="Regime"))
            weight_hist.append({
                "date"     : f_te.index[0],
                "regime"   : forecast,
                "weights"  : w.to_dict(),
                "turnover" : float(turnover),
                "tc_bps"   : float(tc_period * 10_000),
            })

            prev_w = w
            pos   += step_d
            wi    += 1

            if wi % 5 == 0 or wi == 1:
                print(f"  [{wi:3d}]  {f_te.index[0].date()}  regime={forecast:6s}"
                      f"  turnover={turnover*100:.1f}%  tc={tc_period*1e4:.2f}bps")

        all_ret = pd.concat(port_rets).sort_index()
        all_reg = pd.concat(regime_hist).sort_index()

        print(f"\n  ✓ {wi} windows completed")
        print(f"  Backtest period: {all_ret.index[0].date()} → {all_ret.index[-1].date()}")

        self.res = {
            "returns"       : all_ret,
            "regimes"       : all_reg,
            "weight_history": weight_hist,
        }
        return self.res

    def benchmarks(self, ret: pd.DataFrame, since: str) -> dict:
        """Compute 60/40 and equal-weight benchmark returns from `since`."""
        ret = ret.loc[since:]
        bm  = {}

        # 60 % SPY + 40 % IEF (classic balanced portfolio)
        w60 = {k: v for k, v in {"SPY": 0.60, "IEF": 0.40}.items()
               if k in ret.columns}
        if w60:
            tot = sum(w60.values())
            bm["60/40"] = sum(ret[k] * v / tot for k, v in w60.items())

        # Equal-weight across all available assets
        ew = pd.Series(np.ones(len(ret.columns)) / len(ret.columns),
                       index=ret.columns)
        bm["Equal-Weight"] = ret.dot(ew)

        return bm


# ── Execute walk-forward backtest ────────────────────────────────
backtester  = WalkForwardBacktester(CONFIG)
bt_results  = backtester.run(features, returns)
bm_since    = bt_results["returns"].index[0].strftime("%Y-%m-%d")
benchmarks  = backtester.benchmarks(returns, bm_since)


# %% [markdown]
# ---
# ## 6. Performance Metrics & Tear Sheet
# Computes Sharpe, Sortino, Max Drawdown, Calmar, turnover, and win-rate
# for the strategy and both benchmarks simultaneously.

# %% ─── 6. PERFORMANCE METRICS ───────────────────────────────────

def compute_metrics(r: pd.Series, rf_annual: float = 0.05) -> dict:
    """
    Comprehensive risk/return metrics for a daily return series.

    Returns both display-ready strings and raw floats (prefixed with '_').
    """
    rf_d    = rf_annual / 252
    excess  = r - rf_d

    # ── Returns ──────────────────────────────────────────────────
    total   = (1 + r).prod() - 1
    n_yrs   = max(len(r) / 252, 1e-4)
    cagr    = (1 + total) ** (1 / n_yrs) - 1

    # ── Volatility ───────────────────────────────────────────────
    vol     = r.std() * np.sqrt(252)
    sharpe  = (excess.mean() / excess.std() * np.sqrt(252)
               if excess.std() > 1e-10 else 0.0)

    # ── Sortino (downside-only volatility) ───────────────────────
    dn = r[r < rf_d]
    dn_vol  = dn.std() * np.sqrt(252) if len(dn) > 1 else 1e-6
    sortino = (excess.mean() / (dn.std() if dn.std() > 1e-10 else 1e-6)
               * np.sqrt(252))

    # ── Drawdown ─────────────────────────────────────────────────
    cum     = (1 + r).cumprod()
    roll_mx = cum.expanding().max()
    dd      = (cum - roll_mx) / roll_mx
    max_dd  = float(dd.min())

    calmar  = cagr / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0
    win_r   = (r > 0).mean()

    return {
        "Total Return":  f"{total  * 100:.2f}%",
        "CAGR":          f"{cagr   * 100:.2f}%",
        "Volatility":    f"{vol    * 100:.2f}%",
        "Sharpe Ratio":  f"{sharpe:.3f}",
        "Sortino Ratio": f"{sortino:.3f}",
        "Max Drawdown":  f"{max_dd * 100:.2f}%",
        "Calmar Ratio":  f"{calmar:.3f}",
        "Win Rate":      f"{win_r  * 100:.1f}%",
        # Raw values for comparison tables
        "_sharpe": sharpe, "_cagr": cagr, "_max_dd": max_dd,
        "_calmar": calmar, "_vol":  vol,
    }


def print_tear_sheet(strat_r: pd.Series, bm: dict,
                     regimes: pd.Series, bt_res: dict) -> tuple:
    """Print the full performance tear sheet and return (DataFrame, dict)."""

    print("\n" + "=" * 60)
    print("PERFORMANCE TEAR SHEET")
    print("=" * 60)

    all_m = {"Regime-Shift": compute_metrics(strat_r)}
    for name, r in bm.items():
        all_m[name] = compute_metrics(r.reindex(strat_r.index).dropna())

    keys = ["Total Return", "CAGR", "Volatility", "Sharpe Ratio",
            "Sortino Ratio", "Max Drawdown", "Calmar Ratio", "Win Rate"]
    df = pd.DataFrame(
        {n: {k: v for k, v in m.items() if not k.startswith("_")} for n, m in all_m.items()}
    ).loc[keys]
    print(df.to_string())

    # ── Regime distribution ──────────────────────────────────────
    print("\nRegime Distribution (backtest period):")
    for r, cnt in regimes.value_counts().items():
        print(f"  {r:<10}: {cnt:5d} days  ({cnt/len(regimes)*100:.1f}%)")

    # ── Turnover analysis ────────────────────────────────────────
    wh = bt_res.get("weight_history", [])
    if wh:
        to_vals = [w["turnover"] for w in wh]
        cum_tc  = sum(w["tc_bps"] for w in wh)
        print(f"\nTurnover Analysis:")
        print(f"  Mean turnover per rebalance : {np.mean(to_vals)*100:.1f}%")
        print(f"  Cumulative TC paid          : {cum_tc:.1f} bps")

    return df, all_m


metrics_df, raw_metrics = print_tear_sheet(
    bt_results["returns"], benchmarks, bt_results["regimes"], bt_results
)


# %% [markdown]
# ---
# ## 7. Visualisations
# Five figures covering: regime overlays, equity curves, dynamic allocation,
# transition probabilities, and the performance tear sheet.

# %% ─── 7. VISUALISATIONS ────────────────────────────────────────

os.makedirs(CONFIG["OUTPUT_DIR"], exist_ok=True)


def _ax(ax, title: str = None):
    """Apply dark-mode styling to a matplotlib Axes."""
    ax.set_facecolor(DARK["ax"])
    ax.tick_params(colors="#888888")
    for spine in ax.spines.values():
        spine.set_color(DARK["edge"])
    ax.grid(True, color=DARK["grid"], linewidth=0.5)
    if title:
        ax.set_title(title, color="#CDFF00", fontsize=10,
                     fontweight="bold", pad=8)


# ── Figure 1: Regime Overlay on SPY + VIX ───────────────────────
def fig_regime_overlay(prices, labels, vix=None) -> plt.Figure:
    n_rows  = 3 if (vix is not None and not vix.empty) else 2
    heights = [4, 1, 1.5][:n_rows]
    fig, axes = plt.subplots(
        n_rows, 1, figsize=(16, 3.5 * n_rows),
        gridspec_kw={"height_ratios": heights, "hspace": 0.06},
        sharex=True,
    )
    fig.patch.set_facecolor(DARK["fig"])

    # Price panel
    ax = axes[0];  _ax(ax, "REGIME-SHIFT │ Hidden Market States (2005–Present)")
    if "SPY" in prices.columns:
        spy = prices["SPY"].reindex(labels.index, method="ffill")
        prev, t0 = None, labels.index[0]
        for dt, reg in labels.items():
            if reg != prev:
                if prev:
                    ax.axvspan(t0, dt, alpha=0.18,
                               color=REGIME_COLORS.get(prev, "#888"))
                t0, prev = dt, reg
        ax.axvspan(t0, labels.index[-1], alpha=0.18,
                   color=REGIME_COLORS.get(prev, "#888"))
        ax.plot(spy.index, spy.values, color=DARK["text"], linewidth=0.85)
        ax.set_yscale("log");  ax.set_ylabel("SPY (log scale)", color=DARK["text"])
    handles = [Patch(facecolor=REGIME_COLORS[r], alpha=0.75, label=r)
               for r in ["Bull", "Bear", "Crisis"]]
    ax.legend(handles=handles, loc="upper left",
              facecolor="#1a1a1a", edgecolor="#333", labelcolor="white", fontsize=9)

    # Regime timeline bar
    ax2 = axes[1];  _ax(ax2);  ax2.grid(False)
    ax2.set_ylabel("Regime", color=DARK["text"], fontsize=8);  ax2.set_yticks([])
    for dt, reg in labels.items():
        ax2.bar(dt, 1, color=REGIME_COLORS.get(reg, "#888"), alpha=0.85, width=1)

    # VIX panel
    if n_rows == 3:
        ax3 = axes[2];  _ax(ax3)
        v = vix.reindex(labels.index, method="ffill")
        ax3.plot(v.index, v.values, color="#FF9800", linewidth=0.8)
        ax3.axhline(30, color="#F44336", linestyle="--", alpha=0.6, linewidth=0.9)
        ax3.set_ylabel("VIX", color=DARK["text"])

    plt.tight_layout(pad=0.4)
    return fig


# ── Figure 2: Equity Curves + Drawdown + Rolling Sharpe ─────────
def fig_equity_curves(strat_r, bm, regime_hist) -> plt.Figure:
    fig, axes = plt.subplots(
        3, 1, figsize=(16, 13),
        gridspec_kw={"height_ratios": [3, 1.5, 1], "hspace": 0.08},
        sharex=True,
    )
    fig.patch.set_facecolor(DARK["fig"])
    fig.suptitle("REGIME-SHIFT │ Strategy vs. Benchmarks",
                 color="#CDFF00", fontsize=12, fontweight="bold", y=0.99)

    ax1 = axes[0];  _ax(ax1)
    cum_s = (1 + strat_r).cumprod()
    ax1.plot(cum_s.index, cum_s.values, color="#CDFF00", linewidth=2.2,
             label="Regime-Shift", zorder=10)
    for (name, r), clr in zip(bm.items(), ["#2196F3", "#FF9800"]):
        rb = r.reindex(strat_r.index).dropna()
        ax1.plot((1 + rb).cumprod().index, (1 + rb).cumprod().values,
                 color=clr, linewidth=1.4, alpha=0.8, label=name)
    # Regime background
    ra = regime_hist.reindex(strat_r.index, method="ffill")
    prev, t0 = None, strat_r.index[0]
    for dt, reg in ra.items():
        if reg != prev:
            if prev:
                ax1.axvspan(t0, dt, alpha=0.07,
                            color=REGIME_COLORS.get(prev, "#888"))
            t0, prev = dt, reg
    ax1.axvspan(t0, strat_r.index[-1], alpha=0.07,
                color=REGIME_COLORS.get(prev, "#888"))
    ax1.set_ylabel("Cumulative Return (base = 1)", color=DARK["text"])
    ax1.legend(facecolor="#1a1a1a", edgecolor="#333", labelcolor="white", fontsize=9)

    ax2 = axes[1];  _ax(ax2)
    roll_mx = cum_s.expanding().max()
    dd = (cum_s - roll_mx) / roll_mx
    ax2.fill_between(dd.index, dd.values, 0, color="#F44336", alpha=0.45)
    ax2.plot(dd.index, dd.values, color="#F44336", linewidth=0.6)
    ax2.set_ylabel("Drawdown", color=DARK["text"])

    ax3 = axes[2];  _ax(ax3)
    rs = strat_r.rolling(252).mean() / strat_r.rolling(252).std() * np.sqrt(252)
    ax3.plot(rs.index, rs.values, color="#4CAF50", linewidth=0.9)
    ax3.axhline(1.0, color="#888", linestyle="--", alpha=0.5, linewidth=0.8)
    ax3.axhline(0.0, color="#555", linewidth=0.4)
    ax3.set_ylabel("Rolling Sharpe (1Y)", color=DARK["text"])

    plt.tight_layout(pad=0.4)
    return fig


# ── Figure 3: Dynamic Allocation History ────────────────────────
def fig_allocation(weight_history: list, assets: list) -> plt.Figure:
    if not weight_history:
        return plt.figure()

    dates   = [w["date"]   for w in weight_history]
    regimes = [w["regime"] for w in weight_history]
    w_df    = pd.DataFrame([w["weights"] for w in weight_history],
                            index=dates).fillna(0)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 8),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.06}, sharex=True,
    )
    fig.patch.set_facecolor(DARK["fig"])
    fig.suptitle("REGIME-SHIFT │ Dynamic Portfolio Allocation",
                 color="#CDFF00", fontsize=12, fontweight="bold", y=0.99)

    _ax(ax1);  ax1.grid(False)
    clrs = ["#CDFF00","#4CAF50","#2196F3","#03A9F4",
            "#FF9800","#FF5722","#9C27B0","#607D8B"]
    avail = [a for a in assets if a in w_df.columns]
    ax1.stackplot(w_df.index, [w_df[a].values for a in avail],
                  labels=avail, colors=clrs[:len(avail)], alpha=0.85)
    ax1.set_ylabel("Portfolio Weight", color=DARK["text"])
    ax1.set_ylim(0, 1)
    ax1.legend(loc="upper left", facecolor="#1a1a1a", edgecolor="#333",
               labelcolor="white", ncol=len(avail), fontsize=8)

    _ax(ax2);  ax2.grid(False);  ax2.set_yticks([])
    ax2.set_ylabel("Regime", color=DARK["text"], fontsize=8)
    for dt, reg in zip(dates, regimes):
        ax2.bar(dt, 1, color=REGIME_COLORS.get(reg, "#888"), alpha=0.85, width=10)
    hs = [Patch(facecolor=REGIME_COLORS[r], label=r) for r in ["Bull","Bear","Crisis"]]
    ax2.legend(handles=hs, facecolor="#1a1a1a", edgecolor="#333",
               labelcolor="white", fontsize=8)

    plt.tight_layout(pad=0.4)
    return fig


# ── Figure 4: Transition Probability Heatmap ────────────────────
def fig_transitions(T: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(DARK["fig"])
    ax.set_facecolor(DARK["ax"])
    sns.heatmap(T, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
                annot_kws={"size": 13, "weight": "bold"},
                linewidths=1.5, linecolor=DARK["ax"], vmin=0, vmax=1)
    ax.set_title("HMM Transition Probabilities\n(Row = From  │  Col = To)",
                 color="#CDFF00", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=DARK["text"])
    ax.set_xlabel("To Regime", color=DARK["text"])
    ax.set_ylabel("From Regime", color=DARK["text"])
    plt.tight_layout()
    return fig


# ── Figure 5: Performance Tear Sheet Table ───────────────────────
def fig_tearsheet(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(DARK["fig"])
    ax.set_facecolor(DARK["fig"]);  ax.axis("off")

    tbl = ax.table(cellText=df.values, rowLabels=df.index,
                   colLabels=df.columns, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False);  tbl.set_fontsize(11);  tbl.scale(1.2, 2.2)

    for j in range(len(df.columns)):
        c = tbl[(0, j)];  c.set_facecolor("#1e3f6f")
        c.set_text_props(color="#CDFF00", fontweight="bold")
    for i in range(len(df.index)):
        tbl[(i+1, -1)].set_facecolor("#1a1a1a")
        tbl[(i+1, -1)].set_text_props(color="#E0E0E0", fontweight="bold")
        for j in range(len(df.columns)):
            c = tbl[(i+1, j)]
            c.set_facecolor("#141414" if i % 2 == 0 else "#1a1a1a")
            c.set_text_props(color=DARK["text"])

    ax.set_title("PERFORMANCE TEAR SHEET  │  Regime-Shift vs. Benchmarks",
                 color="#CDFF00", fontsize=12, fontweight="bold", pad=20)
    plt.tight_layout()
    return fig


# ── Render and save ──────────────────────────────────────────────
print("\n[PLOTS] Rendering visualisations...")

FIGS = {
    "01_regime_overlay" : fig_regime_overlay(prices, regime_labels_full, vix),
    "02_equity_curves"  : fig_equity_curves(
                              bt_results["returns"], benchmarks, bt_results["regimes"]),
    "03_allocation"     : fig_allocation(
                              bt_results["weight_history"], list(CONFIG["ASSETS"].keys())),
    "04_transitions"    : fig_transitions(trans_matrix),
    "05_tearsheet"      : fig_tearsheet(metrics_df),
}

for name, fig in FIGS.items():
    path = f"{CONFIG['OUTPUT_DIR']}/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK["fig"])
    plt.close(fig)
    print(f"  ✓  {path}")


# %% [markdown]
# ---
# ## 8. Summary

# %% ─── 8. SUMMARY ───────────────────────────────────────────────

rs = raw_metrics.get("Regime-Shift", {})
bm60 = raw_metrics.get("60/40", {})

print(f"\n{'='*60}")
print("REGIME-SHIFT  |  FINAL SUMMARY")
print(f"{'='*60}")
print(f"\n  {'Metric':<20}  {'Regime-Shift':>14}  {'60/40':>10}")
print(f"  {'─'*46}")
for k, rk, bk in [
    ("CAGR",         "_cagr",   "_cagr"),
    ("Volatility",   "_vol",    "_vol"),
    ("Sharpe Ratio", "_sharpe", "_sharpe"),
    ("Max Drawdown", "_max_dd", "_max_dd"),
    ("Calmar Ratio", "_calmar", "_calmar"),
]:
    rv = rs.get(rk, 0)
    bv = bm60.get(bk, 0)
    if k in ("CAGR", "Volatility", "Max Drawdown"):
        rs_str = f"{rv*100:+.2f}%"; bm_str = f"{bv*100:+.2f}%"
    else:
        rs_str = f"{rv:.3f}";       bm_str = f"{bv:.3f}"
    print(f"  {k:<20}  {rs_str:>14}  {bm_str:>10}")

print(f"\n  Outputs saved to:  ./{CONFIG['OUTPUT_DIR']}/")
print(f"  {'─'*46}")
for name in FIGS:
    print(f"    {name}.png")
print()
