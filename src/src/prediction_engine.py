# Prediction Engine - Reverse Queueing Theory Formulas
# Given observed metrics, predict arrival and service rates

import math
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class PredictionInput:
    """Input metrics from observed system"""
    utilization: float  # ρ (0-1)
    throughput: float  # λ_eff (customers/hour)
    avg_wait_time: float  # W (hours)
    num_servers: int  # c


@dataclass
class PredictionOutput:
    """Predicted system parameters"""
    arrival_rate: float  # λ (customers/hour)
    service_rate: float  # μ (customers/hour/server)
    traffic_intensity: float  # a = λ/μ
    is_stable: bool
    confidence: str
    notes: List[str]


def predict_rates(input_data: PredictionInput) -> PredictionOutput:
    """
    Reverse engineer arrival rate (λ) and service rate (μ) from observed metrics.

    Key Formulas:
    - Utilization: ρ = λ/(c*μ)  →  λ = ρ * c * μ
    - Throughput: λ_eff = λ (for stable systems)
    - Little's Law: L = λ * W  →  λ = L / W
    - For M/M/c: W = Wq + 1/μ

    Strategy:
    1. From throughput: λ ≈ λ_eff (assuming stable system)
    2. From utilization and servers: μ = λ / (ρ * c)
    3. Validate with Little's Law
    """

    notes = []

    # Step 1: Estimate arrival rate from throughput
    # In stable systems, throughput ≈ arrival rate
    lambda_est = input_data.throughput
    notes.append(f"Estimated λ from throughput: {lambda_est:.2f} customers/hr")

    # Step 2: Calculate service rate from utilization
    # ρ = λ/(c*μ) → μ = λ/(ρ*c)
    if input_data.utilization > 0 and input_data.utilization < 1:
        mu_est = lambda_est / (input_data.utilization * input_data.num_servers)
        notes.append(f"Calculated μ from ρ: {mu_est:.2f} customers/hr/server")
    else:
        # Fallback: use wait time
        if input_data.avg_wait_time > 0:
            # Rough estimate: W ≈ 1/μ for lightly loaded systems
            mu_est = 1 / input_data.avg_wait_time
            notes.append(
                f"Estimated μ from wait time: {mu_est:.2f} customers/hr/server"
            )
        else:
            mu_est = lambda_est * 1.5  # Conservative fallback
            notes.append("Used fallback service rate estimation")

    # Step 3: Calculate traffic intensity
    traffic_intensity = lambda_est / mu_est

    # Step 4: Stability check
    is_stable = traffic_intensity < input_data.num_servers

    # Step 5: Confidence assessment
    if 0.1 < input_data.utilization < 0.9:
        confidence = "High"
        notes.append("Utilization in reliable range (0.1-0.9)")
    elif input_data.utilization < 0.1:
        confidence = "Medium (Low utilization - estimates less precise)"
        notes.append("Low utilization may indicate underutilized system")
    else:
        confidence = "Medium (High utilization - near saturation)"
        notes.append("High utilization - system near capacity")

    # Step 6: Validation with Little's Law (if wait time available)
    if input_data.avg_wait_time > 0:
        # L = λ * W (average customers in system)
        expected_L = lambda_est * input_data.avg_wait_time
        notes.append(f"Expected customers in system (L): {expected_L:.2f}")

    return PredictionOutput(arrival_rate=lambda_est,
                            service_rate=mu_est,
                            traffic_intensity=traffic_intensity,
                            is_stable=is_stable,
                            confidence=confidence,
                            notes=notes)


def validate_prediction(pred: PredictionOutput,
                        input_data: PredictionInput) -> Dict[str, any]:
    """
    Validate predicted values by recalculating metrics and comparing.
    """

    # Recalculate utilization
    calc_utilization = pred.arrival_rate / (input_data.num_servers *
                                            pred.service_rate)

    # Recalculate throughput (should equal arrival rate if stable)
    calc_throughput = pred.arrival_rate if pred.is_stable else input_data.num_servers * pred.service_rate

    # Calculate errors
    util_error = abs(calc_utilization - input_data.utilization) / max(
        input_data.utilization, 0.01)
    throughput_error = abs(calc_throughput - input_data.throughput) / max(
        input_data.throughput, 0.01)

    return {
        "recalculated_utilization": calc_utilization,
        "utilization_error_pct": util_error * 100,
        "recalculated_throughput": calc_throughput,
        "throughput_error_pct": throughput_error * 100,
        "is_accurate": util_error < 0.05 and throughput_error < 0.05
    }


def get_recommendations(pred: PredictionOutput,
                        input_data: PredictionInput) -> List[str]:
    """
    Generate operational recommendations based on predicted parameters.
    """
    recommendations = []

    rho = input_data.utilization

    if rho > 0.85:
        recommendations.append(
            "⚠️ System is heavily loaded. Consider adding more servers.")
        additional_servers = math.ceil(
            pred.traffic_intensity) + 1 - input_data.num_servers
        if additional_servers > 0:
            recommendations.append(
                f"💡 Add {additional_servers} more server(s) to improve performance."
            )

    elif rho < 0.3:
        recommendations.append(
            "ℹ️ System is underutilized. You may have excess capacity.")
        optimal_servers = max(1, math.ceil(pred.traffic_intensity * 1.2))
        if optimal_servers < input_data.num_servers:
            savings = input_data.num_servers - optimal_servers
            recommendations.append(
                f"💡 Consider reducing to {optimal_servers} servers (save {savings} server(s))."
            )

    else:
        recommendations.append(
            "✅ System utilization is in healthy range (30-85%).")

    # Arrival rate insights
    if pred.arrival_rate > 100:
        recommendations.append(
            f"📊 High arrival rate ({pred.arrival_rate:.1f}/hr) - ensure adequate capacity during peak hours."
        )

    # Service rate insights
    avg_service_time_min = 60 / pred.service_rate
    recommendations.append(
        f"⏱️ Average service time: {avg_service_time_min:.1f} minutes per customer."
    )

    return recommendations
