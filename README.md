# QueueSmart - Educational Queue Management System

![QueueSmart Banner](https://img.shields.io/badge/QueueSmart-Queue%20Management-6366f1?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?style=flat-square&logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

> **See the wait. Skip the stress.**

An immersive educational website designed for ages 10+ that teaches dining hall queue management through interactive simulations, queueing theory, and AI-powered forecasting. Built as a solo capstone project demonstrating M/M/s analysis, ARIMA/LSTM forecasting, and discrete-event simulation.

---

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [API Endpoints](#api-endpoints)
- [Live Demo](#live-demo)
- [Screenshots](#screenshots)
- [Contributing](#contributing)
- [License](#license)
- [Author](#author)

---

## Features

### Core Functionality

| Feature | Description |
|---------|-------------|
| **Queue Simulation** | Discrete-event simulation engine with configurable arrival rates, service times, and multi-server support |
| **Queueing Theory** | M/M/1, M/M/c, M/M/1/K, and M/G/1 analytical models with real-time calculations |
| **AI Forecasting** | ARIMA, LSTM, and Hybrid forecasting models for predicting crowd patterns |
| **Scenario Comparison** | Compare baseline vs. improved staffing configurations side-by-side |
| **Cost Optimizer** | Find the optimal number of servers to minimize total operational costs |
| **Predictive Calculator** | Reverse-engineer queueing parameters using numerical methods (scipy.optimize) |

### Educational Features

- **Interactive Tutorials** - Step-by-step explanations of queueing theory concepts
- **Visual Analogies** - Relatable examples (roller coasters, checkout lines) for young learners
- **Glossary** - 14 key terms with icons, analogies, and "Did You Know?" trivia
- **Dark Theme Interface** - Modern, accessible design with purple accents

### Technical Highlights

- Real-time calculations using Little's Law and Erlang C formulas
- Numerical root-finding (Brent's method) for reverse queueing calculations
- Responsive SPA design with smooth page transitions
- RESTful API architecture with comprehensive error handling

---

## Tech Stack

### Backend
- **Python 3.11** - Core programming language
- **FastAPI** - Modern async web framework
- **Uvicorn** - ASGI server
- **NumPy & Pandas** - Data processing and analysis
- **SciPy** - Numerical optimization and statistics
- **Statsmodels** - ARIMA time series forecasting
- **Scikit-learn** - Machine learning utilities

### Frontend
- **HTML5/CSS3** - Semantic markup with modern styling
- **Vanilla JavaScript** - No framework dependencies
- **Chart.js** - Interactive data visualizations
- **CSS Variables** - Consistent theming system

### Design
- Dark theme with purple accent (#6366f1)
- Mobile-responsive layout
- Accessibility features (ARIA roles, focus states)
- Smooth animations and transitions

---

## Installation

### Prerequisites
- Python 3.11 or higher
- pip package manager

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/sanjeev2057/QueueSmart-Queue-Management-System.git
   cd QueueSmart-Queue-Management-System
   ```

2. **Install dependencies**
   ```bash
   pip install fastapi uvicorn numpy pandas scipy statsmodels scikit-learn
   ```

3. **Run the application**
   ```bash
   python main.py
   ```

4. **Open in browser**
   ```
   http://localhost:5000
   ```

### Docker (Optional)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

---

## Usage Guide

### Navigation

The application features 10 interactive pages accessible via the navigation bar:

1. **Home** - Overview and quick access to features
2. **How It Works** - Visual explanations of the system
3. **Simulation** - Run discrete-event queue simulations
4. **Forecast** - Generate AI-powered predictions
5. **Scenarios** - Compare staffing configurations
6. **Cost Optimizer** - Find cost-minimizing staffing levels
7. **Calculator** - Reverse-engineer queueing parameters
8. **Glossary** - Learn key terminology
9. **About** - Project background and developer info
10. **Contact** - Get in touch

### Running a Simulation

1. Navigate to the **Simulation** page
2. Adjust parameters:
   - Arrival Rate (customers per hour)
   - Service Time (minutes per customer)
   - Number of Servers
   - Simulation Duration
   - Number of Runs
3. Click **Run Simulation**
4. View results: average wait time, utilization, throughput

### Using the Predictive Calculator

Access directly at `/calculator` or via navigation:

1. **Estimate Arrival Rate**: Given wait time, servers, and service rate
2. **Estimate Service Rate**: Given wait time, servers, and arrival rate
3. **Estimate Servers Needed**: Given target wait time and rates

---

## Project Structure

```
QueueSmart-Queue-Management-System/
├── main.py                         # FastAPI server entry point (port 5000)
├── README.md                       # Project documentation
├── replit.md                       # Replit-specific configuration
├── src/
│   ├── __init__.py                 # Package exports
│   ├── dashboard_api.py            # FastAPI REST API endpoints
│   ├── queue_simulator.py          # Discrete event simulation engine
│   ├── queueing_theory.py          # Analytical models (M/M/1, M/M/c, etc.)
│   ├── mm_s_analysis.py            # M/M/s queueing theory analysis
│   ├── scenario_comparison.py      # Baseline vs improved comparison
│   ├── arima_lstm_models.py        # ARIMA and LSTM forecasting
│   ├── cost_optimization.py        # Cost analysis and optimization
│   ├── predictive_calculator.py    # Reverse queueing theory solver
│   └── synthetic_data_generator.py # 14-day arrival data generator
└── templates/
    └── dashboard.html              # Single-page application (SPA)
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main dashboard (SPA) |
| GET | `/calculator` | Standalone predictive calculator |
| POST | `/api/simulate` | Run queue simulation |
| POST | `/api/theory` | M/M/s analysis |
| POST | `/api/staffing` | Staffing recommendation |
| POST | `/api/scenarios/compare` | Compare scenarios |
| POST | `/api/forecast` | Generate forecast |
| POST | `/api/cost-analysis` | Calculate total cost |
| POST | `/api/optimal-servers` | Find optimal staffing |
| POST | `/api/estimate-arrival-rate` | Reverse-solve for λ |
| POST | `/api/estimate-service-rate` | Reverse-solve for μ |
| POST | `/api/estimate-servers` | Find servers needed |
| GET | `/api/health` | Health check |

---

## Live Demo

**Replit Deployment**: [QueueSmart on Replit](https://replit.com/@sanjeev2057/QueueSmart)

---

## Screenshots

### Home Page
*Hero section with tagline and feature overview*

### Simulation Dashboard
*Interactive queue simulation with real-time metrics*

### Predictive Calculator
*Reverse-engineer queueing parameters*

### Cost Optimizer
*Find the optimal number of servers to minimize costs*

---

## Contributing

Contributions are welcome! Please follow these steps:

1. **Fork the repository**
2. **Create a feature branch**
   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. **Commit your changes**
   ```bash
   git commit -m 'Add some AmazingFeature'
   ```
4. **Push to the branch**
   ```bash
   git push origin feature/AmazingFeature
   ```
5. **Open a Pull Request**

### Code Style
- Follow PEP 8 for Python code
- Use descriptive variable and function names
- Add docstrings to all functions
- Include type hints where applicable

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025 Sanjeev Raila

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Author

### Sanjeev Raila

**Industrial Engineering Junior** | Mercer University

- **GPA**: 3.77 (Dean's List)
- **Certification**: Lean Six Sigma Green Belt
- **Leadership**: IISE Chapter President
- **Email**: sanjeev.raila15@gmail.com
- **LinkedIn**: [linkedin.com/in/sanjeev-raila](https://linkedin.com/in/sanjeev-raila)
- **GitHub**: [github.com/sanjeev2057](https://github.com/sanjeev2057)

### Project Context

This project was developed as a **solo capstone project** for the Operations Research course at Mercer University (August - December 2025). It demonstrates practical applications of:

- Queueing Theory (M/M/s models, Erlang formulas)
- Statistical Forecasting (ARIMA, LSTM)
- Discrete-Event Simulation
- Cost Optimization
- Web Application Development

**Note**: All data used in this project is synthetic/simulated for educational purposes. No real dining hall sensor data was collected.

---

## Acknowledgments

- Mercer University School of Engineering
- Operations Research course faculty
- IISE (Institute of Industrial and Systems Engineers)

---

<p align="center">
  Made with ❤️ by Sanjeev Raila
</p>

<p align="center">
  <a href="#queuesmart---educational-queue-management-system">Back to Top</a>
</p>
