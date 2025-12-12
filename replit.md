# Queue Management Capstone Project

## Overview
A comprehensive Python queue management system featuring discrete event simulation, queueing theory calculations, and an interactive web dashboard.

## Project Structure
```
/
├── app.py                    # Flask web application
├── src/
│   ├── __init__.py          # Package exports
│   ├── queue_simulator.py   # Discrete event simulation engine
│   └── queueing_theory.py   # Analytical queueing models
├── templates/
│   └── index.html           # Dashboard HTML template
├── static/
│   ├── style.css            # Dashboard styles
│   └── app.js               # Frontend JavaScript
└── replit.md                # Project documentation
```

## Features

### 1. Queue Simulation Engine
- Discrete event simulation with arrival and departure events
- Configurable parameters: arrival rate, service rate, number of servers
- Multiple simulation runs for statistical averaging
- Tracks metrics: wait times, system times, queue lengths, utilization

### 2. Queueing Theory Models
- **M/M/1**: Single server, infinite queue (Poisson arrivals, exponential service)
- **M/M/c**: Multiple servers, infinite queue
- **M/M/1/K**: Single server, finite queue capacity
- **M/G/1**: Single server, general service distribution (Pollaczek-Khinchin)
- **M/D/1**: Single server, deterministic service
- Erlang B and Erlang C formulas

### 3. Interactive Dashboard
- Run simulations with custom parameters
- Calculate analytical metrics for different queue models
- Compare multiple models side-by-side
- Real-time visualizations with Chart.js

## Key Metrics
- **L**: Average number of customers in system
- **Lq**: Average number of customers in queue
- **W**: Average time in system
- **Wq**: Average waiting time in queue
- **ρ (rho)**: Server utilization
- **P₀**: Probability of empty system

## Technical Stack
- Python 3.11, Flask, NumPy, SciPy
- Chart.js for visualizations
- Modern CSS with dark theme

## Running the Application
The application runs on port 5000 with Flask.
