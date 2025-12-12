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
