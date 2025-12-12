# Queue Management Capstone Project

## Overview
A comprehensive Python queue management system for dining hall operations featuring discrete event simulation, queueing theory calculations, forecasting models, and an interactive web dashboard.

## Project Structure
```
/
├── main.py                         # FastAPI server entry point
├── app.py                          # Legacy Flask application
├── src/
│   ├── __init__.py                 # Package exports
│   ├── queue_simulator.py          # Discrete event simulation engine
│   ├── queueing_theory.py          # Analytical queueing models
│   ├── synthetic_data_generator.py # 14-day dining hall arrival data generator
│   ├── mm_s_analysis.py            # M/M/s queueing theory analysis
│   ├── scenario_comparison.py      # Baseline vs improved scenario comparison
│   ├── arima_lstm_models.py        # ARIMA and LSTM forecasting models
│   └── dashboard_api.py            # FastAPI REST API endpoints
├── templates/
│   ├── index.html                  # Legacy Flask dashboard
│   └── dashboard.html              # FastAPI dashboard
├── static/
│   ├── style.css                   # Dashboard styles
│   └── app.js                      # Legacy frontend JavaScript
└── replit.md                       # Project documentation
```

## Features

### 1. Synthetic Data Generation
- Generates 14 days of realistic dining hall arrival data
- Configurable meal periods (breakfast, lunch, dinner)
- Day-of-week variations and random noise
- Exports to JSON/CSV formats

### 2. Queue Simulation Engine
- Discrete event simulation with arrival and departure events
- Configurable parameters: arrival rate, service rate, number of servers
- Multiple simulation runs for statistical averaging
- Tracks metrics: wait times, system times, queue lengths, utilization

### 3. M/M/s Queueing Theory Analysis
- M/M/s queue calculations for multi-server systems
- Staffing optimization with target wait time goals
- Sensitivity analysis for varying arrival rates
- Probability calculations (wait time, queue length)

### 4. Scenario Comparison
- Compare baseline vs improved staffing scenarios
- Combined simulation and theory validation
- Improvement recommendations based on KPIs
- Sensitivity analysis across server configurations

### 5. Forecasting Models
- **ARIMA**: Auto-regressive time series forecasting
- **Simple LSTM**: Neural network-based predictions
- **Hybrid**: Weighted combination of ARIMA and LSTM
- Confidence intervals and forecast evaluation metrics

### 6. Interactive Dashboard
- Overview with data summaries and hourly charts
- Simulation runner with real-time results
- M/M/s theory calculator with staffing recommendations
- Scenario comparison with improvement analysis
- Forecast visualization with confidence bounds

## API Endpoints
- `GET /` - Dashboard HTML
- `POST /api/simulate` - Run queue simulation
- `POST /api/theory` - M/M/s analysis
- `POST /api/staffing` - Staffing recommendation
- `POST /api/scenarios/compare` - Compare scenarios
- `POST /api/forecast` - Generate arrival forecast
- `POST /api/data/generate` - Generate synthetic data
- `GET /api/data/summary` - Get data summary
- `GET /api/health` - Health check

## Key Metrics
- **L**: Average number of customers in system
- **Lq**: Average number of customers in queue
- **W**: Average time in system
- **Wq**: Average waiting time in queue
- **ρ (rho)**: Server utilization
- **P₀**: Probability of empty system
- **Pw**: Probability of waiting

## Technical Stack
- Python 3.11
- FastAPI + Uvicorn (REST API)
- NumPy, Pandas, SciPy (data processing)
- Statsmodels (ARIMA forecasting)
- Scikit-learn (ML utilities)
- Chart.js (visualizations)
- Modern CSS with dark theme

## Running the Application
The application runs on port 5000 with FastAPI/Uvicorn via `python main.py`.
