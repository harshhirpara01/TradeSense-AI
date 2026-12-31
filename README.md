# TradeSense AI – Multi-Pair Forex Prediction & Analysis System

An end-to-end AI-powered Forex and Gold market analysis and prediction platform built with Python, FastAPI, PostgreSQL, Scikit-learn, XGBoost, TensorFlow/Keras (LSTM), Streamlit, and Plotly.

> **Important:** TradeSense AI uses real market data from the [Twelve Data API](https://twelvedata.com/) and trains separate models per instrument. It does not generate hardcoded prices or mock live predictions. Model outputs and confidence scores are analytical signals, not guaranteed trading profits.

## Supported Trading Instruments

| Symbol | Instrument | Asset Class | Default Spread (pips) |
| --- | --- | --- | --- |
| `XAU/USD` | Gold | Metal | 2.5 |
| `EUR/USD` | Euro vs US Dollar | Forex | 1.2 |
| `GBP/USD` | British Pound vs US Dollar | Forex | 1.5 |
| `USD/JPY` | US Dollar vs Japanese Yen | Forex | 1.3 |
| `AUD/USD` | Australian Dollar vs US Dollar | Forex | 1.4 |
| `USD/CHF` | US Dollar vs Swiss Franc | Forex | 1.6 |

Supported timeframes: `5min`, `15min`, `1h`, `4h`.
Additional pairs can be added declaratively in [config/instruments.py](config/instruments.py).

## Project Structure

```text
tradesens-ai/
├── backend/          # FastAPI backend application & routes (Phase 7)
├── frontend/         # Streamlit & Plotly dark-themed dashboard (Phase 8)
├── models/           # Saved per-instrument RF, XGBoost (.joblib) & LSTM (.keras) artifacts
├── dataset/
│   ├── raw/          # Cached raw OHLCV candles from Twelve Data
│   └── processed/    # Cleaned feature datasets with technical indicators
├── database/         # SQLAlchemy ORM models & PostgreSQL session setup (Phase 7)
├── services/         # Market data providers, caching, rate limiting & prediction engine
├── utils/            # Shared logging and helper utilities
├── config/           # Instrument registry & environment-driven settings
├── training/         # RF, XGBoost, and LSTM training pipelines (Phases 4–5)
├── backtesting/      # Walk-forward historical backtesting engine (Phase 9)
├── reports/          # Evaluation reports, metrics, and confusion matrices
├── tests/            # Automated phase-by-phase tests
├── requirements.txt  # Python dependencies
├── .env.example      # Environment variable template
└── README.md
```

## Installation Requirements

### 1. Python Version
- **Recommended:** Python **3.11** or **3.12** (64-bit).
- **Compatibility Note:** If your machine only has Python **3.15.x** installed, install Python 3.11 or 3.12 alongside it before installing dependencies — TensorFlow, XGBoost, and scientific wheels typically lag behind brand-new Python releases.

### 2. PostgreSQL Database
- PostgreSQL **14+** (local installation or Docker).
- Create a database named `tradesense_ai`:
  ```sql
  CREATE DATABASE tradesense_ai;
  ```
- Note: PostgreSQL is required starting in **Phase 7**. Phases 1–6 operate with local cached files (`dataset/` and `models/`).

### 3. Twelve Data API Key
- Register a free (or paid) account at [twelvedata.com](https://twelvedata.com/).
- Copy your API key into `.env` as `TWELVE_DATA_API_KEY`.
- Free-tier limits default to **8 requests/minute** and **800 requests/day** (configurable in `.env`).

### 4. Optional: MetaTrader 5
- Optional future provider supported via the modular market data service.
- Windows only; uncomment `MetaTrader5` in `requirements.txt` if you plan to enable it.

## Quick Setup (Phase 1)

```powershell
# 1. Create and activate a virtual environment (use Python 3.11 or 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Create your local environment file
Copy-Item .env.example .env
# Then edit .env to add your TWELVE_DATA_API_KEY and DATABASE_URL

# 4. Run Phase 1 verification tests
python -m unittest tests.test_phase1_setup -v
```

## End-to-End Execution Guide

```powershell
# 1. Create and activate a virtual environment (Python 3.11 or 3.12 recommended)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install all dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Configure environment variables (add TWELVE_DATA_API_KEY and DATABASE_URL)
Copy-Item .env.example .env

# 4. Collect real historical OHLCV candles from Twelve Data (cached under dataset/raw/)
python -m services.collect_historical_data --symbols XAU/USD EUR/USD GBP/USD USD/JPY AUD/USD USD/CHF --timeframes 1h --outputsize 1000

# 5. Clean data & compute technical indicators (saved under dataset/processed/)
python -m services.build_features --symbols XAU/USD EUR/USD GBP/USD USD/JPY AUD/USD USD/CHF --timeframes 1h

# 6. Train per-instrument Random Forest & XGBoost classifiers
python -m training.train_classifiers --symbols XAU/USD EUR/USD GBP/USD USD/JPY AUD/USD USD/CHF --timeframe 1h

# 7. Train per-instrument TensorFlow/Keras LSTM price forecasters (50-candle sequences)
python -m training.train_lstm --symbols XAU/USD EUR/USD GBP/USD USD/JPY AUD/USD USD/CHF --timeframe 1h --epochs 40

# 8. Run leak-free expanding walk-forward backtests (RF vs XGBoost vs Combined)
python -m backtesting.walk_forward --symbols XAU/USD EUR/USD GBP/USD USD/JPY AUD/USD USD/CHF --timeframe 1h --folds 4

# 9. Start the FastAPI backend (Terminal 1)
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# 10. Start the Streamlit dashboard (Terminal 2)
streamlit run frontend/app.py

# 11. Run the full automated test suite
python -m unittest discover -s tests -v
```

### Troubleshooting
- **Python 3.15 wheel errors:** Install Python **3.11 or 3.12** and recreate `.venv` (`py -3.12 -m venv .venv`) for full TensorFlow, XGBoost, and `ta` wheel support.
- **Twelve Data quota reached (HTTP 429):** The service automatically stops making live requests, serves the last locally cached dataset with its exact timestamp, and marks the feed as **NOT live** (`QUOTA_EXHAUSTED` / `STALE`).
- **PostgreSQL offline:** FastAPI starts cleanly in local-cache/reports mode and surfaces `database_connected: false` on `/api/v1/health`. Once PostgreSQL is running and `DATABASE_URL` is valid, tables are created automatically on startup.
- **Adding new pairs:** Append an `InstrumentConfig` entry to [config/instruments.py](config/instruments.py); all services, trainers, backtesters, API routes, and UI selectors pick it up automatically.

## Development Roadmap

- [x] **Phase 1:** Project setup, folder structure, configuration & instrument registry
- [x] **Phase 2:** Twelve Data API integration, caching, rate limiting & historical data collection
- [x] **Phase 3:** Data cleaning & technical indicator calculation (RSI, EMAs, SMA, MACD, Bollinger Bands, ATR, Stochastic)
- [x] **Phase 4:** Random Forest & XGBoost classification models with cost-aware labeling
- [x] **Phase 5:** LSTM deep learning price forecasting model (50-candle sequences)
- [x] **Phase 6:** Multi-pair prediction engine with agreement/conflict detection
- [x] **Phase 7:** FastAPI backend & PostgreSQL integration
- [x] **Phase 8:** Streamlit & Plotly dark-themed trading dashboard
- [x] **Phase 9:** Walk-forward backtesting & performance evaluation
- [x] **Phase 10:** End-to-end testing, debugging & documentation
