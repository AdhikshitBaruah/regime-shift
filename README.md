# REGIME-SHIFT
## Macro-Aware Tactical Asset Allocation Engine
**Finance & Economics Club · IIT Guwahati | DIY 2026**

---

## Overview

REGIME-SHIFT bridges unsupervised machine learning and classical convex portfolio theory. It detects hidden economic regimes with a **Hidden Markov Model (HMM)** and dynamically shifts capital across equities, fixed income, and safe havens — applying the right portfolio objective for each detected state.

```
Multi-Asset Data + Macro Indicators
            │
            ▼
  Feature Engineering (rolling ret/vol, VIX, yield curve, spreads)
            │
            ▼
  HMM Regime Classifier  →  Bull / Bear / Crisis
            │
            ├── Bull   →  Max Sharpe Ratio  (SLSQP)
            ├── Bear   →  Min Variance + 30% defensive floor  (CVXPY)
            └── Crisis →  Min Variance + 55% safe-haven floor (CVXPY)
                              │
                              ▼
              Walk-Forward Backtest (no look-ahead bias)
              Apply 7.5 bps transaction cost per unit turnover
                              │
                              ▼
                  Performance Tear Sheet
          Sharpe · Sortino · Max DD · Calmar vs. 60/40 & EW
```

---

## Architecture Decisions

### 1. Why Hidden Markov Models?
Market regimes are **latent** — they cannot be directly observed. HMMs model the time series as emissions from hidden states, using the Baum-Welch EM algorithm to learn state-transition and emission parameters simultaneously. The Viterbi algorithm then decodes the most-likely state sequence.

**Diagonal covariance** (`covariance_type='diag'`) is used to reduce parameter count and improve convergence, especially when the feature dimension is high relative to training samples.

**Multiple random restarts** (default: 10) guard against local optima in the non-convex EM landscape — we retain the model with the highest training log-likelihood.

### 2. Regime Identification (Post-Hoc Labelling)
HMM state indices are arbitrary integers. We assign `Bull / Bear / Crisis` labels **after** fitting by sorting states on average annualised equity return (descending). This is strictly data-driven; no human labelling is required.

### 3. Dynamic Objective Mapping
| Detected Regime | Objective | Constraint | Rationale |
|-----------------|-----------|------------|-----------|
| **Bull**   | Max Sharpe Ratio | Min 0%, Max 40% per asset | Capture risk premium; efficiency matters most |
| **Bear**   | Min Variance | ≥ 30% in defensive assets | Reduce vol; stay invested but tilt safe |
| **Crisis** | Min Variance | ≥ 55% in safe havens | Capital preservation; survivability first |

**Max Sharpe uses scipy SLSQP** (not CVXPY) because the Sharpe ratio is a ratio of a linear to a quadratic function — it is non-convex. The standard CVXPY Lagrangian reformulation (`y = w/(μ−rf)'w`) fails when some assets have negative excess returns, which happens frequently in bear markets. SLSQP handles this robustly with multiple starting points.

**Min Variance uses CVXPY** because `min w'Σw s.t. constraints` is a convex QP — CVXPY handles it exactly and efficiently. Fallback solver chain: `ECOS → SCS → CLARABEL`.

### 4. Walk-Forward Validation — Eliminating Look-Ahead Bias
```
time →
├── [TRAIN 3yr]─────────────┤[TEST 6mo]│
│                            ├──────────────────[TRAIN 3yr]─────────────┤[TEST 6mo]│
│                                        ← step 3 months →
```
Every HMM and optimizer is fitted **exclusively on data available at the rebalance date**. The test window (6 months) is completely unseen. Standard k-fold cross-validation is invalid for time series; walk-forward is the correct approach.

### 5. Transaction Cost Modelling
Turnover per rebalance = Σ|w_new − w_old| (L1 distance).
Transaction cost = Turnover × 7.5 bps (midpoint of 5–10 bps per the problem statement).
Cost is spread uniformly over the test period to avoid P&L distortion from lumpy costs.

---

## Asset Universe

| Ticker | Description | Role |
|--------|-------------|------|
| SPY | SPDR S&P 500 ETF | Risky |
| QQQ | Invesco NASDAQ-100 ETF | Risky |
| IWM | iShares Russell 2000 ETF | Risky |
| EEM | iShares MSCI Emerging Markets ETF | Risky |
| IEF | iShares 7-10Y Treasury Bond ETF | Defensive |
| TLT | iShares 20+ Year Treasury ETF | Defensive |
| GLD | SPDR Gold Shares | Safe Haven |
| SHY | iShares 1-3Y Treasury ETF | Cash-like |

---

## Data Sources

| Source | Data | Access |
|--------|------|--------|
| Yahoo Finance (`yfinance`) | Daily adjusted prices, VIX (^VIX) | Free, no key |
| FRED (St. Louis Fed) | Yield curve (T10Y2Y), HY spreads (BAMLH0A0HYM2), CPI (CPIAUCSL) | Free CSV endpoint, no API key |

---

## Deliverables

| # | File | Description |
|---|------|-------------|
| 1 | `regime_shift.py` | Complete pipeline (run as script or open with Jupytext) |
| 2 | `output/01_regime_overlay.png` | SPY price chart with Bull/Bear/Crisis shading + VIX overlay |
| 3 | `output/02_equity_curves.png` | Equity curves, drawdown, and rolling Sharpe vs. benchmarks |
| 4 | `output/03_allocation.png` | Stacked area chart of dynamic allocation over time |
| 5 | `output/04_transitions.png` | HMM regime transition probability heatmap |
| 6 | `output/05_tearsheet.png` | Performance metrics comparison table |

---

## Setup & Reproduction

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run as a script
```bash
python regime_shift.py
# → Plots saved to ./output/
```

### 3. Run as a Jupyter notebook (recommended for exploration)

**Option A — VS Code:**
Install the Jupyter extension. Open `regime_shift.py` → right-click → *Open as Jupyter Notebook*.

**Option B — Jupytext:**
```bash
pip install jupytext
jupytext regime_shift.py --to notebook   # creates regime_shift.ipynb
jupyter lab regime_shift.ipynb
```

**Option C — Google Colab:**
Upload `regime_shift.py` to Colab, open a terminal, and run:
```bash
!pip install -r requirements.txt
%run regime_shift.py
```

---

## Key Concepts

| Concept | Where Used | Notes |
|---------|-----------|-------|
| **Hidden Markov Models** | Section 3 | `hmmlearn.GaussianHMM`, diagonal covariance, multiple restarts |
| **Viterbi Algorithm** | `RegimeHMM.predict()` | Most-likely state path (calls `model.predict()` internally) |
| **Convex Portfolio Optimization** | Section 4 | CVXPY for Min-Var; scipy SLSQP for Max-Sharpe |
| **Walk-Forward Validation** | Section 5 | Strict temporal splits; re-fit on each window |
| **Sharpe / Sortino / Calmar** | Section 6 | Computed from daily log returns; annualised ×√252 |
| **Transaction Friction** | Section 5 | 7.5 bps × L1 turnover per rebalance |
| **Tikhonov Regularization** | `RegimeOptimizer._params()` | σ + 1e-6·I → ensures positive-definite covariance |

---

## Expected Results

Across 2008–present (backtest start depends on your training window), a well-tuned run typically shows:
- **Sharpe Ratio** above 0.8 (vs. ~0.6–0.7 for the 60/40 benchmark)
- **Max Drawdown** meaningfully smaller than equal-weight (regime shifts to crisis allocation help)
- **Calmar Ratio** improvement of 20–40% over static benchmarks
- **Regime frequencies** roughly: 55–60% Bull, 25–30% Bear, 10–15% Crisis

*Exact numbers depend on HMM convergence (random seed) and the current macro environment.*

---

## Mentors
- Shubham Rane: 98205 59692
- Tanishq Kothari: 98318 23372

---

*Built for FEC IIT Guwahati DIY '26 Project Series*
