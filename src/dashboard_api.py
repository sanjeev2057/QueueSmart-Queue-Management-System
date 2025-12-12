from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import numpy as np
import os

from .synthetic_data_generator import DiningHallDataGenerator, generate_sample_data
from .mm_s_analysis import (
    MMsAnalyzer, analyze_dining_hall_scenario, 
    recommend_staffing, StaffingOptimizer
)
from .scenario_comparison import (
    ScenarioComparator, ScenarioConfig, 
    create_baseline_vs_improved, analyze_peak_hours
)
from .arima_lstm_models import forecast_arrivals, ARIMAForecaster, SimpleLSTMForecaster
from .queue_simulator import run_multiple_simulations
from .cost_optimization import calculate_total_cost, find_optimal_servers, sensitivity_analysis
from .predictive_calculator import (
    estimate_arrival_rate, estimate_service_rate, estimate_servers_needed
)

app = FastAPI(
    title="Queue Management API",
    description="Dining Hall Queue Management System with Simulation, Theory, and Forecasting",
    version="1.0.0"
)

class SimulationRequest(BaseModel):
    arrival_rate: float = Field(..., gt=0, description="Arrivals per time unit")
    service_rate: float = Field(..., gt=0, description="Service rate per server")
    num_servers: int = Field(1, ge=1, le=50, description="Number of servers")
    simulation_time: float = Field(1000, gt=0, description="Simulation duration")
    num_runs: int = Field(10, ge=1, le=100, description="Number of simulation runs")

class TheoryRequest(BaseModel):
    arrivals_per_hour: float = Field(..., gt=0)
    service_time_minutes: float = Field(..., gt=0)
    num_servers: int = Field(..., ge=1)

class StaffingRequest(BaseModel):
    arrivals_per_hour: float = Field(..., gt=0)
    service_time_minutes: float = Field(..., gt=0)
    target_wait_minutes: float = Field(5.0, gt=0)

class ScenarioRequest(BaseModel):
    arrivals_per_hour: float = Field(180, gt=0)
    service_time_minutes: float = Field(2, gt=0)
    baseline_servers: int = Field(5, ge=1)
    improved_servers: int = Field(7, ge=1)

class ForecastRequest(BaseModel):
    forecast_hours: int = Field(24, ge=1, le=168)
    model_type: str = Field("hybrid", pattern="^(arima|lstm|hybrid)$")

class DataGenerationRequest(BaseModel):
    num_days: int = Field(14, ge=1, le=30)
    seed: int = Field(42)

class CostAnalysisRequest(BaseModel):
    arrival_rate: float = Field(..., gt=0, description="Arrivals per hour")
    service_rate: float = Field(..., gt=0, description="Service rate per server per hour")
    num_servers: int = Field(..., ge=1, description="Number of servers")
    cost_per_server: float = Field(..., gt=0, description="Cost per server per hour ($)")
    cost_per_wait: float = Field(..., gt=0, description="Cost per customer waiting per hour ($)")

class OptimalServersRequest(BaseModel):
    arrival_rate: float = Field(..., gt=0, description="Arrivals per hour")
    service_rate: float = Field(..., gt=0, description="Service rate per server per hour")
    cost_per_server: float = Field(..., gt=0, description="Cost per server per hour ($)")
    cost_per_wait: float = Field(..., gt=0, description="Cost per customer waiting per hour ($)")
    max_servers: int = Field(50, ge=1, le=100, description="Maximum servers to consider")

class SensitivityRequest(BaseModel):
    arrival_rate: float = Field(..., gt=0, description="Base arrival rate per hour")
    service_rate: float = Field(..., gt=0, description="Service rate per server per hour")
    num_servers: int = Field(..., ge=1, description="Number of servers")
    variation_percent: int = Field(10, ge=1, le=50, description="Variation percentage")

class EstimateArrivalRateRequest(BaseModel):
    target_wait_time: float = Field(..., gt=0, description="Target wait time in minutes")
    num_servers: int = Field(..., ge=1, description="Number of servers")
    service_rate: float = Field(..., gt=0, description="Service rate per server per hour")

class EstimateServiceRateRequest(BaseModel):
    target_wait_time: float = Field(..., gt=0, description="Target wait time in minutes")
    num_servers: int = Field(..., ge=1, description="Number of servers")
    arrival_rate: float = Field(..., gt=0, description="Arrival rate per hour")

class EstimateServersRequest(BaseModel):
    target_wait_time: float = Field(..., gt=0, description="Target wait time in minutes")
    arrival_rate: float = Field(..., gt=0, description="Arrival rate per hour")
    service_rate: float = Field(..., gt=0, description="Service rate per server per hour")

@app.get("/", response_class=HTMLResponse)
async def root():
    dashboard_path = os.path.join(os.path.dirname(__file__), '..', 'templates', 'dashboard.html')
    if os.path.exists(dashboard_path):
        with open(dashboard_path, 'r') as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Dashboard not found</h1>")

@app.get("/calculator", response_class=HTMLResponse)
async def calculator_page():
    return HTMLResponse(content='''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Predictive Calculator - QueueSmart</title>
    <style>
        :root {
            --bg-primary: #0f0f23;
            --bg-secondary: #1a1a2e;
            --bg-card: #16213e;
            --text-primary: #e4e4e7;
            --text-secondary: #a1a1aa;
            --primary: #6366f1;
            --border: #27272a;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: system-ui, -apple-system, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            padding: 2rem;
        }
        .container { max-width: 800px; margin: 0 auto; }
        h1 { color: var(--primary); margin-bottom: 0.5rem; }
        .subtitle { color: var(--text-secondary); margin-bottom: 2rem; }
        .card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
        }
        .tabs { display: flex; gap: 0.5rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
        .tab-btn {
            padding: 0.75rem 1.25rem;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            color: var(--text-secondary);
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s;
        }
        .tab-btn:hover { border-color: var(--primary); }
        .tab-btn.active { background: var(--primary); color: white; border-color: var(--primary); }
        .form-group { margin-bottom: 1rem; }
        label { display: block; margin-bottom: 0.5rem; color: var(--text-secondary); }
        input[type="number"], input[type="range"] {
            width: 100%;
            padding: 0.75rem;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--text-primary);
        }
        input[type="range"] { padding: 0; }
        .btn {
            padding: 1rem 2rem;
            background: var(--primary);
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            font-size: 1rem;
            margin-top: 1rem;
        }
        .btn:hover { opacity: 0.9; }
        .results {
            background: linear-gradient(135deg, var(--primary), #818cf8);
            border-radius: 12px;
            padding: 2rem;
            text-align: center;
            margin-top: 1.5rem;
        }
        .results h2 { font-size: 3rem; margin: 0.5rem 0; }
        .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-top: 1.5rem; }
        .metric { background: var(--bg-secondary); padding: 1rem; border-radius: 8px; text-align: center; }
        .metric-value { font-size: 1.5rem; font-weight: bold; color: var(--primary); }
        .metric-label { font-size: 0.85rem; color: var(--text-secondary); }
        .hidden { display: none; }
        .back-link { color: var(--primary); text-decoration: none; display: inline-block; margin-bottom: 1rem; }
        .panel { display: none; }
        .panel.active { display: block; }
    </style>
</head>
<body>
    <div class="container">
        <a href="/" class="back-link">&larr; Back to Dashboard</a>
        <h1>Predictive Calculator</h1>
        <p class="subtitle">Reverse-engineer queueing parameters from observed performance</p>
        
        <div class="card">
            <div class="tabs">
                <button class="tab-btn active" onclick="showTab(\'arrival\')">Estimate Arrival Rate</button>
                <button class="tab-btn" onclick="showTab(\'service\')">Estimate Service Rate</button>
                <button class="tab-btn" onclick="showTab(\'servers\')">Estimate Servers Needed</button>
            </div>
            
            <div id="arrival-panel" class="panel active">
                <div class="form-group">
                    <label>Observed Wait Time (minutes)</label>
                    <input type="number" id="arr-wait" value="3" min="0.1" step="0.1">
                </div>
                <div class="form-group">
                    <label>Number of Servers</label>
                    <input type="number" id="arr-servers" value="5" min="1">
                </div>
                <div class="form-group">
                    <label>Service Rate (per server/hour)</label>
                    <input type="number" id="arr-service" value="20" min="1">
                </div>
                <button class="btn" onclick="calcArrival()">Calculate Arrival Rate</button>
            </div>
            
            <div id="service-panel" class="panel">
                <div class="form-group">
                    <label>Target Wait Time (minutes)</label>
                    <input type="number" id="svc-wait" value="3" min="0.1" step="0.1">
                </div>
                <div class="form-group">
                    <label>Number of Servers</label>
                    <input type="number" id="svc-servers" value="5" min="1">
                </div>
                <div class="form-group">
                    <label>Arrival Rate (per hour)</label>
                    <input type="number" id="svc-arrivals" value="80" min="1">
                </div>
                <button class="btn" onclick="calcService()">Calculate Service Rate</button>
            </div>
            
            <div id="servers-panel" class="panel">
                <div class="form-group">
                    <label>Target Wait Time (minutes)</label>
                    <input type="number" id="srv-wait" value="3" min="0.1" step="0.1">
                </div>
                <div class="form-group">
                    <label>Arrival Rate (per hour)</label>
                    <input type="number" id="srv-arrivals" value="100" min="1">
                </div>
                <div class="form-group">
                    <label>Service Rate (per server/hour)</label>
                    <input type="number" id="srv-service" value="20" min="1">
                </div>
                <button class="btn" onclick="calcServers()">Calculate Servers Needed</button>
            </div>
        </div>
        
        <div id="results" class="card hidden">
            <div class="results">
                <p id="result-label">Estimated Value</p>
                <h2 id="result-value">--</h2>
                <p id="result-unit"></p>
            </div>
            <div class="metrics">
                <div class="metric"><div class="metric-value" id="res-util">--%</div><div class="metric-label">Utilization</div></div>
                <div class="metric"><div class="metric-value" id="res-wait">-- min</div><div class="metric-label">Actual Wait</div></div>
                <div class="metric"><div class="metric-value" id="res-queue">--</div><div class="metric-label">Queue Length</div></div>
            </div>
        </div>
    </div>
    
    <script>
        function showTab(tab) {
            document.querySelectorAll(\'.tab-btn\').forEach(b => b.classList.remove(\'active\'));
            document.querySelectorAll(\'.panel\').forEach(p => p.classList.remove(\'active\'));
            event.target.classList.add(\'active\');
            document.getElementById(tab + \'-panel\').classList.add(\'active\');
            document.getElementById(\'results\').classList.add(\'hidden\');
        }
        
        function showResult(label, value, unit, data) {
            document.getElementById(\'result-label\').textContent = label;
            document.getElementById(\'result-value\').textContent = value;
            document.getElementById(\'result-unit\').textContent = unit;
            document.getElementById(\'res-util\').textContent = data.utilization.toFixed(1) + \'%\';
            document.getElementById(\'res-wait\').textContent = data.actual_wait_time.toFixed(2) + \' min\';
            document.getElementById(\'res-queue\').textContent = data.avg_queue_length.toFixed(2);
            document.getElementById(\'results\').classList.remove(\'hidden\');
        }
        
        async function calcArrival() {
            const res = await fetch(\'/api/estimate-arrival-rate\', {
                method: \'POST\',
                headers: {\'Content-Type\': \'application/json\'},
                body: JSON.stringify({
                    target_wait_time: parseFloat(document.getElementById(\'arr-wait\').value),
                    num_servers: parseInt(document.getElementById(\'arr-servers\').value),
                    service_rate: parseFloat(document.getElementById(\'arr-service\').value)
                })
            });
            if (!res.ok) { alert((await res.json()).detail); return; }
            const data = await res.json();
            showResult(\'Estimated Arrival Rate\', data.estimated_arrival_rate, \'customers/hour\', data);
        }
        
        async function calcService() {
            const res = await fetch(\'/api/estimate-service-rate\', {
                method: \'POST\',
                headers: {\'Content-Type\': \'application/json\'},
                body: JSON.stringify({
                    target_wait_time: parseFloat(document.getElementById(\'svc-wait\').value),
                    num_servers: parseInt(document.getElementById(\'svc-servers\').value),
                    arrival_rate: parseFloat(document.getElementById(\'svc-arrivals\').value)
                })
            });
            if (!res.ok) { alert((await res.json()).detail); return; }
            const data = await res.json();
            showResult(\'Estimated Service Rate\', data.estimated_service_rate, \'customers/server/hour\', data);
        }
        
        async function calcServers() {
            const res = await fetch(\'/api/estimate-servers\', {
                method: \'POST\',
                headers: {\'Content-Type\': \'application/json\'},
                body: JSON.stringify({
                    target_wait_time: parseFloat(document.getElementById(\'srv-wait\').value),
                    arrival_rate: parseFloat(document.getElementById(\'srv-arrivals\').value),
                    service_rate: parseFloat(document.getElementById(\'srv-service\').value)
                })
            });
            if (!res.ok) { alert((await res.json()).detail); return; }
            const data = await res.json();
            showResult(\'Servers Needed\', data.estimated_servers, \'servers\', data);
        }
    </script>
</body>
</html>''')

@app.post("/api/simulate")
async def simulate(request: SimulationRequest):
    try:
        if request.arrival_rate >= request.service_rate * request.num_servers:
            raise HTTPException(
                status_code=400, 
                detail="System unstable: arrival rate must be less than total service capacity"
            )
        
        results = run_multiple_simulations(
            arrival_rate=request.arrival_rate,
            service_rate=request.service_rate,
            num_servers=request.num_servers,
            simulation_time=request.simulation_time,
            num_runs=request.num_runs
        )
        
        return results
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/theory")
async def theory_analysis(request: TheoryRequest):
    try:
        result = analyze_dining_hall_scenario(
            arrivals_per_hour=request.arrivals_per_hour,
            service_time_minutes=request.service_time_minutes,
            num_servers=request.num_servers
        )
        
        if result.get('status') == 'unstable':
            raise HTTPException(status_code=400, detail=result.get('error'))
        
        return result
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/staffing")
async def staffing_recommendation(request: StaffingRequest):
    try:
        result = recommend_staffing(
            arrivals_per_hour=request.arrivals_per_hour,
            service_time_minutes=request.service_time_minutes,
            target_wait_minutes=request.target_wait_minutes
        )
        
        if 'error' in result:
            raise HTTPException(status_code=400, detail=result['error'])
        
        return result
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/scenarios/compare")
async def compare_scenarios(request: ScenarioRequest):
    try:
        result = create_baseline_vs_improved(
            arrivals_per_hour=request.arrivals_per_hour,
            service_time_minutes=request.service_time_minutes,
            baseline_servers=request.baseline_servers,
            improved_servers=request.improved_servers
        )
        
        return result
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/forecast")
async def forecast(request: ForecastRequest):
    try:
        sample_data = generate_sample_data(num_days=7)
        hourly_arrivals = sample_data['data'].groupby('hour')['arrivals'].mean().values
        
        full_data = np.tile(hourly_arrivals, 7)
        
        result = forecast_arrivals(
            historical_data=full_data,
            forecast_hours=request.forecast_hours,
            model_type=request.model_type
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/data/generate")
async def generate_data(request: DataGenerationRequest):
    try:
        result = generate_sample_data(
            num_days=request.num_days,
            seed=request.seed
        )
        
        data_records = result['data'].to_dict(orient='records')
        for record in data_records:
            record['timestamp'] = str(record['timestamp'])
        
        return {
            'data': data_records[:100],
            'hourly_rates': result['hourly_rates'].to_dict(orient='records'),
            'daily_rates': result['daily_rates'].to_dict(orient='records'),
            'summary': result['summary']
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/data/summary")
async def data_summary():
    try:
        result = generate_sample_data(num_days=14)
        return {
            'summary': result['summary'],
            'hourly_rates': result['hourly_rates'].to_dict(orient='records'),
            'daily_rates': result['daily_rates'].to_dict(orient='records')
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/cost-analysis")
async def cost_analysis(request: CostAnalysisRequest):
    try:
        result = calculate_total_cost(
            arrival_rate=request.arrival_rate,
            service_rate=request.service_rate,
            num_servers=request.num_servers,
            cost_per_server_hour=request.cost_per_server,
            cost_per_customer_hour=request.cost_per_wait
        )
        
        return {
            'num_servers': result.num_servers,
            'server_cost_per_hour': result.server_cost_per_hour,
            'waiting_cost_per_hour': result.waiting_cost_per_hour,
            'avg_customers_in_system': round(result.avg_customers_in_system, 2),
            'server_cost_total': round(result.server_cost_total, 2),
            'waiting_cost_total': round(result.waiting_cost_total, 2),
            'total_cost': round(result.total_cost, 2),
            'utilization': round(result.utilization * 100, 1),
            'avg_wait_time': round(result.avg_wait_time * 60, 2)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/optimal-servers")
async def optimal_servers(request: OptimalServersRequest):
    try:
        optimal, analyses = find_optimal_servers(
            arrival_rate=request.arrival_rate,
            service_rate=request.service_rate,
            cost_per_server_hour=request.cost_per_server,
            cost_per_customer_hour=request.cost_per_wait,
            max_servers=request.max_servers
        )
        
        analysis_list = []
        for a in analyses:
            analysis_list.append({
                'num_servers': a.num_servers,
                'server_cost': round(a.server_cost_total, 2),
                'waiting_cost': round(a.waiting_cost_total, 2),
                'total_cost': round(a.total_cost, 2),
                'utilization': round(a.utilization * 100, 1),
                'avg_wait_minutes': round(a.avg_wait_time * 60, 2)
            })
        
        return {
            'optimal_servers': optimal,
            'analyses': analysis_list
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/sensitivity")
async def sensitivity(request: SensitivityRequest):
    import math
    try:
        scenarios = sensitivity_analysis(
            arrival_rate=request.arrival_rate,
            service_rate=request.service_rate,
            num_servers=request.num_servers,
            variation_percent=request.variation_percent
        )
        
        scenario_list = []
        for s in scenarios:
            is_stable = not (math.isinf(s.avg_wait_time) or math.isinf(s.avg_queue_length))
            scenario_list.append({
                'scenario_name': s.scenario_name,
                'arrival_rate': round(s.arrival_rate, 1),
                'percent_change': round(s.percent_change, 1),
                'avg_wait_minutes': round(s.avg_wait_time * 60, 2) if is_stable else 'Unstable',
                'utilization': round(s.utilization * 100, 1),
                'avg_queue_length': round(s.avg_queue_length, 2) if is_stable else 'Unstable',
                'is_stable': is_stable
            })
        
        return {'scenarios': scenario_list}
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/estimate-arrival-rate")
async def api_estimate_arrival_rate(request: EstimateArrivalRateRequest):
    try:
        service_rate_per_min = request.service_rate / 60
        result = estimate_arrival_rate(
            target_wait_time=request.target_wait_time,
            num_servers=request.num_servers,
            service_rate=service_rate_per_min
        )
        return {
            'estimated_arrival_rate': round(result.value * 60, 2),
            'utilization': round(result.utilization * 100, 1),
            'actual_wait_time': round(result.avg_wait_time, 2),
            'avg_queue_length': round(result.avg_queue_length, 2),
            'is_stable': result.is_stable,
            'method': result.method
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/estimate-service-rate")
async def api_estimate_service_rate(request: EstimateServiceRateRequest):
    try:
        arrival_rate_per_min = request.arrival_rate / 60
        result = estimate_service_rate(
            target_wait_time=request.target_wait_time,
            num_servers=request.num_servers,
            arrival_rate=arrival_rate_per_min
        )
        service_time_minutes = 1.0 / result.value
        return {
            'estimated_service_rate': round(result.value * 60, 2),
            'estimated_service_time': round(service_time_minutes, 2),
            'utilization': round(result.utilization * 100, 1),
            'actual_wait_time': round(result.avg_wait_time, 2),
            'avg_queue_length': round(result.avg_queue_length, 2),
            'is_stable': result.is_stable,
            'method': result.method
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/estimate-servers")
async def api_estimate_servers(request: EstimateServersRequest):
    try:
        arrival_rate_per_min = request.arrival_rate / 60
        service_rate_per_min = request.service_rate / 60
        result = estimate_servers_needed(
            target_wait_time=request.target_wait_time,
            arrival_rate=arrival_rate_per_min,
            service_rate=service_rate_per_min
        )
        return {
            'estimated_servers': int(result.value),
            'utilization': round(result.utilization * 100, 1),
            'actual_wait_time': round(result.avg_wait_time, 2),
            'avg_queue_length': round(result.avg_queue_length, 2),
            'is_stable': result.is_stable,
            'method': result.method
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}

def create_app():
    return app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
