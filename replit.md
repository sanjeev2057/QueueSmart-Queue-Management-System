# QueueSmart - Educational Queue Management System

## Overview
An immersive educational website (ages 10+) for dining hall queue management, featuring storytelling, visual learning, interactive simulation tools, and comprehensive queueing theory functionality. Built as a solo capstone project by Sanjeev Raila (Industrial Engineering Junior, Mercer University) demonstrating M/M/s analysis, ARIMA/LSTM forecasting, and discrete-event simulation. Project completed August - December 2025 as part of Operations Research course. All data is synthetic/simulated for educational purposes.

## Project Structure
```
/
├── main.py                         # FastAPI server entry point (port 5000)
├── src/
│   ├── __init__.py                 # Package exports
│   ├── queue_simulator.py          # Discrete event simulation engine
│   ├── queueing_theory.py          # Analytical queueing models (M/M/1, M/M/c, M/M/1/K, M/G/1)
│   ├── synthetic_data_generator.py # 14-day dining hall arrival data generator
│   ├── mm_s_analysis.py            # M/M/s queueing theory analysis & staffing optimization
│   ├── scenario_comparison.py      # Baseline vs improved scenario comparison
│   ├── arima_lstm_models.py        # ARIMA and LSTM forecasting models
│   ├── cost_optimization.py        # Cost analysis and optimal staffing
│   ├── predictive_calculator.py    # Reverse queueing theory solver (scipy.optimize)
│   └── dashboard_api.py            # FastAPI REST API endpoints
├── templates/
│   └── dashboard.html              # Single-page educational website (10 pages via SPA routing)
└── replit.md                       # Project documentation
```

## Website Pages (SPA)

### 1. Home
- Hero section with tagline "See the wait. Skip the stress."
- Navigation bar with 8 page links
- Feature cards for quick access
- Stats: 50% reduced wait time, 3 prediction models, 24/7 updates

### 2. How It Works
- Visual step-by-step diagrams explaining:
  - Data collection with sensors
  - M/M/s queueing theory
  - AI forecasting (ARIMA & LSTM)
  - Dashboard decision-making
- Interactive tooltips for technical terms

### 3. Simulation
- Flexible dual-input controls: sliders AND text inputs that sync together
- Extended ranges for precise values (arrival rate 1-500, service time 0.1-20, servers 1-30)
- NEW: Number of Runs parameter (1-100) for averaging randomness
- Real-time simulation results
- Metrics: avg wait, system time, utilization, throughput
- Simulation history with localStorage persistence
- Educational analogies (roller coaster analogy)

### 4. Forecast
- Three model options: ARIMA, LSTM, Hybrid
- Interactive chart with confidence intervals
- Peak/low hour predictions
- Educational explanations of each model

### 5. Scenarios
- Flexible dual-input controls: sliders AND text inputs that sync together
- Expanded ranges for realistic university dining hall operations:
  - Arrivals: 10-1500+/hour (supports peak lunch, game days)
  - Service Time: 0.5-30 min (grab-n-go to made-to-order)
  - Baseline Servers: 1-50 (large dining hall scale)
  - Improved Servers: 1-60 (proposed capacity increases)
- Default example: 600 arrivals, 4 min service, 20 vs 30 servers
- Real-time utilization preview with color-coded status indicators
- Smart error messages explaining WHY systems fail and HOW to fix them
- Color-coded utilization: Green (0-70%), Yellow (70-85%), Orange (85-95%), Red (95-100%), Unstable (>100%)
- Helpful slider hints with real dining hall examples
- Baseline vs Improved comparison cards with dynamic styling
- Visual improvement metrics with emoji feedback

### 6. Cost Optimizer
- Cost calculator: Enter arrivals, service rate, servers, and costs
- Calculates server cost, waiting cost, and total cost per hour
- Find Optimal Staffing: Algorithm finds cost-minimizing number of servers
- Displays optimization table with all analyzed options
- Based on OR Textbook Section 9.7 cost optimization formulas
- Formula: Total Cost = (Cost per Server x Servers) + (Cost per Wait x Avg Customers in System)

### 7. Predictive Calculator (NEW)
- Reverse-engineering queueing theory: solve for unknown parameters
- Three calculation modes via tabs:
  - Estimate Arrival Rate: Given wait time, servers, and service rate
  - Estimate Service Rate: Given wait time, servers, and arrival rate
  - Estimate Servers Needed: Given target wait time, arrival rate, and service rate
- Uses scipy.optimize (Brent's method) for numerical root-finding
- Displays utilization, actual wait time, and queue length
- Educational explanations of the reverse-engineering methodology

### 8. Glossary
- 14 key terms with icons, analogies, and simple definitions
- "Did You Know?" trivia for each term
- Extended explanations for simulation concepts with real-world examples
- Terms: Queue, Arrival Rate, Service Rate, Utilization, Wait Time, System Time, Queue Length, M/M/s Model, Throughput, Little's Law, Erlang C, Simulation, Simulation Time, Number of Runs

### 9. About
- Sanjeev's story (developer who created the project)
- Problem statement and solution
- Educational project note (synthetic/simulated data disclaimer)
- Project timeline (August - December 2025, Operations Research course)
- Developer bio: Sanjeev Raila, IE Junior @ Mercer University, Lean Six Sigma Green Belt, IISE Chapter President

### 10. Contact
- Name, email, subject, message form
- Contact information cards

## API Endpoints
- `GET /` - Educational website (SPA)
- `POST /api/simulate` - Run queue simulation
- `POST /api/theory` - M/M/s analysis
- `POST /api/staffing` - Staffing recommendation
- `POST /api/scenarios/compare` - Compare baseline vs improved scenarios
- `POST /api/forecast` - Generate ARIMA/LSTM/Hybrid forecast
- `POST /api/data/generate` - Generate synthetic arrival data
- `GET /api/data/summary` - Get data summary statistics
- `POST /api/cost-analysis` - Calculate total cost for given configuration
- `POST /api/optimal-servers` - Find cost-minimizing number of servers
- `POST /api/sensitivity` - Sensitivity analysis for arrival rate variations
- `POST /api/estimate-arrival-rate` - Reverse-solve for arrival rate from wait time
- `POST /api/estimate-service-rate` - Reverse-solve for service rate from wait time
- `POST /api/estimate-servers` - Find servers needed for target wait time
- `GET /api/health` - Health check

## Key Formulas (Verified)
- **Utilization**: ρ = λ/(s×μ) - correctly accounts for multiple servers
- **Little's Law**: L = λ×W, Lq = λ×Wq
- **M/M/s**: P₀, Pw (Erlang C), Lq, L, Wq, W
- **Erlang B & C**: Standard formulas for blocking and waiting probability

## Technical Stack
- Python 3.11
- FastAPI + Uvicorn (REST API on port 5000)
- NumPy, Pandas, SciPy (data processing)
- Statsmodels (ARIMA forecasting)
- Scikit-learn (ML utilities)
- Chart.js (interactive visualizations)
- Modern CSS with dark theme, animations, mobile-responsive

## Design Features
- Dark theme with purple accent (#6366f1)
- Smooth page transitions and animations
- Mobile-responsive with hamburger menu
- Accessibility features (ARIA roles, focus states)
- Educational tooltips and analogies for young audiences

## Running the Application
The application runs on port 5000 with FastAPI/Uvicorn via `python main.py`.
