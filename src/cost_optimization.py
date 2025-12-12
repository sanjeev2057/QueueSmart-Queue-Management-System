# Cost Optimization Module - Based on OR Textbook Section 9.7
import math
from dataclasses import dataclass
from typing import List, Tuple
from .queueing_theory import MMcQueue


@dataclass
class CostAnalysis:
    num_servers: int
    server_cost_per_hour: float
    waiting_cost_per_hour: float
    avg_customers_in_system: float
    server_cost_total: float
    waiting_cost_total: float
    total_cost: float
    utilization: float
    avg_wait_time: float


def calculate_total_cost(arrival_rate, service_rate, num_servers,
                         cost_per_server_hour, cost_per_customer_hour):
    queue = MMcQueue(arrival_rate, service_rate, num_servers)
    metrics = queue.calculate_metrics()
    server_cost_total = cost_per_server_hour * num_servers
    waiting_cost_total = cost_per_customer_hour * metrics.L
    total_cost = server_cost_total + waiting_cost_total
    return CostAnalysis(num_servers, cost_per_server_hour,
                        cost_per_customer_hour, metrics.L, server_cost_total,
                        waiting_cost_total, total_cost, metrics.rho,
                        metrics.Wq)


def find_optimal_servers(arrival_rate,
                         service_rate,
                         cost_per_server_hour,
                         cost_per_customer_hour,
                         max_servers=50):
    min_servers = math.ceil(arrival_rate / service_rate) + 1
    cost_analyses = []
    min_cost = float('inf')
    optimal_servers = min_servers
    for c in range(min_servers, min(max_servers + 1, 100)):
        try:
            analysis = calculate_total_cost(arrival_rate, service_rate, c,
                                            cost_per_server_hour,
                                            cost_per_customer_hour)
            cost_analyses.append(analysis)
            if analysis.total_cost < min_cost:
                min_cost = analysis.total_cost
                optimal_servers = c
            if len(cost_analyses
                   ) >= 3 and cost_analyses[-1].total_cost > cost_analyses[
                       -2].total_cost > cost_analyses[-3].total_cost:
                break
        except:
            continue
    return optimal_servers, cost_analyses


@dataclass
class SensitivityScenario:
    scenario_name: str
    arrival_rate: float
    percent_change: float
    avg_wait_time: float
    utilization: float
    avg_queue_length: float


def sensitivity_analysis(arrival_rate,
                         service_rate,
                         num_servers,
                         variation_percent=10):
    scenarios = []
    for var in [-variation_percent, 0, variation_percent]:
        adjusted_rate = arrival_rate * (1 + var / 100)
        if adjusted_rate >= service_rate * num_servers:
            scenarios.append(
                SensitivityScenario(
                    f"{var:+.0f}%" if var != 0 else "Baseline", adjusted_rate,
                    var,
                    float('inf'), adjusted_rate / (service_rate * num_servers),
                    float('inf')))
            continue
        try:
            queue = MMcQueue(adjusted_rate, service_rate, num_servers)
            metrics = queue.calculate_metrics()
            scenarios.append(
                SensitivityScenario(f"{var:+.0f}%" if var != 0 else "Baseline",
                                    adjusted_rate, var, metrics.Wq,
                                    metrics.rho, metrics.Lq))
        except:
            scenarios.append(
                SensitivityScenario(f"{var:+.0f}%" if var != 0 else "Baseline",
                                    adjusted_rate, var, float('inf'), 1.0,
                                    float('inf')))
    return scenarios
