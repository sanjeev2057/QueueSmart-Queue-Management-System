"""
Predictive Calculator - Reverse Queueing Theory Solver

This module provides functions that reverse-engineer M/M/c queueing formulas
to estimate unknown parameters from observed metrics.

Uses scipy.optimize numerical methods to solve implicit equations.
"""

import math
from scipy.optimize import brentq, minimize_scalar
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class CalculationResult:
    """Result of a predictive calculation"""
    value: float
    utilization: float
    avg_wait_time: float
    avg_queue_length: float
    is_stable: bool
    method: str
    iterations: int = 0


def erlang_c(num_servers: int, traffic_intensity: float) -> float:
    """
    Calculate Erlang C formula (probability of waiting).
    
    Args:
        num_servers: Number of servers (c)
        traffic_intensity: Total traffic intensity (λ/μ)
    
    Returns:
        Probability that an arriving customer has to wait
    """
    c = num_servers
    a = traffic_intensity
    
    if a >= c:
        return 1.0
    
    sum_terms = sum((a ** k) / math.factorial(k) for k in range(c))
    last_term = (a ** c) / math.factorial(c) * (c / (c - a))
    
    p_wait = last_term / (sum_terms + last_term)
    return p_wait


def calculate_wait_time(arrival_rate: float, service_rate: float, num_servers: int) -> float:
    """
    Calculate expected wait time in queue (Wq) for M/M/c system.
    
    Args:
        arrival_rate: λ (arrivals per unit time)
        service_rate: μ (service completions per server per unit time)
        num_servers: c (number of parallel servers)
    
    Returns:
        Expected wait time in queue (Wq)
    """
    lam = arrival_rate
    mu = service_rate
    c = num_servers
    
    rho = lam / (c * mu)
    
    if rho >= 1:
        return float('inf')
    
    a = lam / mu
    p_wait = erlang_c(c, a)
    
    wq = p_wait / (c * mu - lam)
    return wq


def estimate_arrival_rate(
    target_wait_time: float,
    num_servers: int,
    service_rate: float,
    tolerance: float = 1e-6
) -> CalculationResult:
    """
    Estimate arrival rate (λ) given observed wait time.
    
    Solves: Find λ such that Wq(λ, μ, c) = target_wait_time
    
    Args:
        target_wait_time: Observed average wait time in queue (minutes)
        num_servers: Number of servers (c)
        service_rate: Service rate per server (μ, customers per minute)
        tolerance: Numerical tolerance for solution
    
    Returns:
        CalculationResult with estimated arrival rate
    """
    mu = service_rate
    c = num_servers
    
    max_stable_rate = c * mu * 0.9999
    
    if target_wait_time <= 0:
        raise ValueError("Wait time must be positive")
    if num_servers < 1:
        raise ValueError("Number of servers must be at least 1")
    if service_rate <= 0:
        raise ValueError("Service rate must be positive")
    
    def objective(lam):
        wq = calculate_wait_time(lam, mu, c)
        return wq - target_wait_time
    
    min_rate = 0.001
    
    wq_at_max = calculate_wait_time(max_stable_rate, mu, c)
    if wq_at_max < target_wait_time:
        raise ValueError(
            f"Cannot achieve wait time of {target_wait_time:.2f} min with {c} servers. "
            f"Maximum stable wait time is {wq_at_max:.2f} min."
        )
    
    try:
        estimated_lambda: float = brentq(objective, min_rate, max_stable_rate, xtol=tolerance)
    except ValueError as e:
        raise ValueError(f"Could not find solution: {str(e)}")
    
    final_wq = calculate_wait_time(estimated_lambda, mu, c)
    rho = estimated_lambda / (c * mu)
    a = estimated_lambda / mu
    lq = erlang_c(c, a) * rho / (1 - rho)
    
    return CalculationResult(
        value=estimated_lambda,
        utilization=rho,
        avg_wait_time=final_wq,
        avg_queue_length=lq,
        is_stable=rho < 1,
        method="Brent's method (root finding)"
    )


def estimate_service_rate(
    target_wait_time: float,
    num_servers: int,
    arrival_rate: float,
    tolerance: float = 1e-6
) -> CalculationResult:
    """
    Estimate service rate (μ) given observed wait time.
    
    Solves: Find μ such that Wq(λ, μ, c) = target_wait_time
    
    Args:
        target_wait_time: Observed average wait time in queue (minutes)
        num_servers: Number of servers (c)
        arrival_rate: Arrival rate (λ, customers per minute)
        tolerance: Numerical tolerance for solution
    
    Returns:
        CalculationResult with estimated service rate
    """
    lam = arrival_rate
    c = num_servers
    
    if target_wait_time <= 0:
        raise ValueError("Wait time must be positive")
    if num_servers < 1:
        raise ValueError("Number of servers must be at least 1")
    if arrival_rate <= 0:
        raise ValueError("Arrival rate must be positive")
    
    min_stable_rate = (lam / c) * 1.0001
    
    def objective(mu):
        wq = calculate_wait_time(lam, mu, c)
        return wq - target_wait_time
    
    max_rate = min_stable_rate * 100
    
    try:
        estimated_mu: float = brentq(objective, min_stable_rate, max_rate, xtol=tolerance)
    except ValueError as e:
        raise ValueError(f"Could not find solution: {str(e)}")
    
    final_wq = calculate_wait_time(lam, estimated_mu, c)
    rho = lam / (c * estimated_mu)
    a = lam / estimated_mu
    lq = erlang_c(c, a) * rho / (1 - rho)
    
    return CalculationResult(
        value=estimated_mu,
        utilization=rho,
        avg_wait_time=final_wq,
        avg_queue_length=lq,
        is_stable=rho < 1,
        method="Brent's method (root finding)"
    )


def estimate_servers_needed(
    target_wait_time: float,
    arrival_rate: float,
    service_rate: float
) -> CalculationResult:
    """
    Estimate number of servers (c) needed to achieve target wait time.
    
    Solves: Find minimum c such that Wq(λ, μ, c) ≤ target_wait_time
    
    Args:
        target_wait_time: Target average wait time in queue (minutes)
        arrival_rate: Arrival rate (λ, customers per minute)
        service_rate: Service rate per server (μ, customers per minute)
    
    Returns:
        CalculationResult with estimated number of servers
    """
    lam = arrival_rate
    mu = service_rate
    
    if target_wait_time <= 0:
        raise ValueError("Target wait time must be positive")
    if arrival_rate <= 0:
        raise ValueError("Arrival rate must be positive")
    if service_rate <= 0:
        raise ValueError("Service rate must be positive")
    
    min_servers = math.ceil(lam / mu)
    
    for c in range(min_servers, min_servers + 100):
        wq = calculate_wait_time(lam, mu, c)
        if wq <= target_wait_time:
            rho = lam / (c * mu)
            a = lam / mu
            lq = erlang_c(c, a) * rho / (1 - rho)
            
            return CalculationResult(
                value=c,
                utilization=rho,
                avg_wait_time=wq,
                avg_queue_length=lq,
                is_stable=rho < 1,
                method="Iterative search"
            )
    
    raise ValueError(
        f"Could not find feasible solution within 100 servers. "
        f"Consider increasing service rate or target wait time."
    )


def validate_parameters(
    arrival_rate: Optional[float] = None,
    service_rate: Optional[float] = None,
    num_servers: Optional[int] = None,
    wait_time: Optional[float] = None
) -> Tuple[bool, str]:
    """
    Validate input parameters for queueing calculations.
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    errors = []
    
    if arrival_rate is not None and arrival_rate <= 0:
        errors.append("Arrival rate must be positive")
    
    if service_rate is not None and service_rate <= 0:
        errors.append("Service rate must be positive")
    
    if num_servers is not None and num_servers < 1:
        errors.append("Number of servers must be at least 1")
    
    if wait_time is not None and wait_time <= 0:
        errors.append("Wait time must be positive")
    
    if arrival_rate is not None and service_rate is not None and num_servers is not None:
        rho = arrival_rate / (num_servers * service_rate)
        if rho >= 1:
            errors.append(f"System is unstable (utilization {rho:.1%} >= 100%)")
    
    if errors:
        return False, "; ".join(errors)
    
    return True, ""
