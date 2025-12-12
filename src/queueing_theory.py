import math
from dataclasses import dataclass
from typing import Optional
from scipy import special

@dataclass
class QueueMetrics:
    L: float
    Lq: float
    W: float
    Wq: float
    rho: float
    P0: float
    description: str = ""

class MM1Queue:
    def __init__(self, arrival_rate: float, service_rate: float):
        if arrival_rate <= 0 or service_rate <= 0:
            raise ValueError("Rates must be positive")
        if arrival_rate >= service_rate:
            raise ValueError("Arrival rate must be less than service rate for stability")
        
        self.lambda_ = arrival_rate
        self.mu = service_rate
        self.rho = arrival_rate / service_rate
    
    def calculate_metrics(self) -> QueueMetrics:
        L = self.rho / (1 - self.rho)
        Lq = (self.rho ** 2) / (1 - self.rho)
        W = 1 / (self.mu - self.lambda_)
        Wq = self.rho / (self.mu - self.lambda_)
        P0 = 1 - self.rho
        
        return QueueMetrics(
            L=L, Lq=Lq, W=W, Wq=Wq, rho=self.rho, P0=P0,
            description="M/M/1 Queue (Single Server, Infinite Queue)"
        )
    
    def probability_n_in_system(self, n: int) -> float:
        return ((1 - self.rho) * (self.rho ** n))
    
    def probability_wait_greater_than(self, t: float) -> float:
        return self.rho * math.exp(-self.mu * (1 - self.rho) * t)

class MMcQueue:
    def __init__(self, arrival_rate: float, service_rate: float, num_servers: int):
        if arrival_rate <= 0 or service_rate <= 0 or num_servers <= 0:
            raise ValueError("Parameters must be positive")
        
        self.lambda_ = arrival_rate
        self.mu = service_rate
        self.c = num_servers
        self.rho = arrival_rate / (num_servers * service_rate)
        
        if self.rho >= 1:
            raise ValueError("System utilization must be less than 1 for stability")
    
    def _calculate_P0(self) -> float:
        sum_term = sum((self.lambda_ / self.mu) ** n / math.factorial(n) 
                      for n in range(self.c))
        
        last_term = ((self.lambda_ / self.mu) ** self.c / math.factorial(self.c)) * \
                    (1 / (1 - self.rho))
        
        return 1 / (sum_term + last_term)
    
    def calculate_metrics(self) -> QueueMetrics:
        P0 = self._calculate_P0()
        
        Lq = (P0 * ((self.lambda_ / self.mu) ** self.c) * self.rho) / \
             (math.factorial(self.c) * ((1 - self.rho) ** 2))
        
        L = Lq + (self.lambda_ / self.mu)
        Wq = Lq / self.lambda_
        W = Wq + (1 / self.mu)
        
        return QueueMetrics(
            L=L, Lq=Lq, W=W, Wq=Wq, rho=self.rho, P0=P0,
            description=f"M/M/{self.c} Queue ({self.c} Servers, Infinite Queue)"
        )
    
    def probability_all_servers_busy(self) -> float:
        P0 = self._calculate_P0()
        return (((self.lambda_ / self.mu) ** self.c) / math.factorial(self.c)) * \
               (1 / (1 - self.rho)) * P0

class MM1KQueue:
    def __init__(self, arrival_rate: float, service_rate: float, max_capacity: int):
        if arrival_rate <= 0 or service_rate <= 0 or max_capacity <= 0:
            raise ValueError("Parameters must be positive")
        
        self.lambda_ = arrival_rate
        self.mu = service_rate
        self.K = max_capacity
        self.rho = arrival_rate / service_rate
    
    def calculate_metrics(self) -> QueueMetrics:
        if abs(self.rho - 1) < 1e-10:
            P0 = 1 / (self.K + 1)
            L = self.K / 2
        else:
            P0 = (1 - self.rho) / (1 - self.rho ** (self.K + 1))
            L = self.rho * (1 - (self.K + 1) * self.rho ** self.K + 
                          self.K * self.rho ** (self.K + 1)) / \
                ((1 - self.rho) * (1 - self.rho ** (self.K + 1)))
        
        PK = P0 * (self.rho ** self.K)
        lambda_eff = self.lambda_ * (1 - PK)
        
        Lq = L - (1 - P0)
        W = L / lambda_eff if lambda_eff > 0 else 0
        Wq = Lq / lambda_eff if lambda_eff > 0 else 0
        
        return QueueMetrics(
            L=L, Lq=Lq, W=W, Wq=Wq, rho=self.rho, P0=P0,
            description=f"M/M/1/{self.K} Queue (Single Server, Max Capacity {self.K})"
        )
    
    def blocking_probability(self) -> float:
        if abs(self.rho - 1) < 1e-10:
            return 1 / (self.K + 1)
        P0 = (1 - self.rho) / (1 - self.rho ** (self.K + 1))
        return P0 * (self.rho ** self.K)

class MG1Queue:
    def __init__(self, arrival_rate: float, service_rate: float, service_variance: float):
        if arrival_rate <= 0 or service_rate <= 0:
            raise ValueError("Rates must be positive")
        if service_variance < 0:
            raise ValueError("Variance must be non-negative")
        
        self.lambda_ = arrival_rate
        self.mu = service_rate
        self.sigma_sq = service_variance
        self.rho = arrival_rate / service_rate
        
        if self.rho >= 1:
            raise ValueError("Utilization must be less than 1 for stability")
    
    def calculate_metrics(self) -> QueueMetrics:
        Cs_sq = self.sigma_sq * (self.mu ** 2)
        
        Lq = (self.rho ** 2 * (1 + Cs_sq)) / (2 * (1 - self.rho))
        L = self.rho + Lq
        Wq = Lq / self.lambda_
        W = Wq + 1 / self.mu
        P0 = 1 - self.rho
        
        return QueueMetrics(
            L=L, Lq=Lq, W=W, Wq=Wq, rho=self.rho, P0=P0,
            description="M/G/1 Queue (Pollaczek-Khinchin Formula)"
        )

def compare_queues(arrival_rate: float, service_rate: float, 
                   num_servers: int = 1, max_capacity: Optional[int] = None) -> dict:
    results = {}
    
    try:
        mm1 = MM1Queue(arrival_rate, service_rate)
        results["M/M/1"] = mm1.calculate_metrics()
    except ValueError as e:
        results["M/M/1"] = {"error": str(e)}
    
    if num_servers > 1:
        try:
            mmc = MMcQueue(arrival_rate, service_rate, num_servers)
            results[f"M/M/{num_servers}"] = mmc.calculate_metrics()
        except ValueError as e:
            results[f"M/M/{num_servers}"] = {"error": str(e)}
    
    if max_capacity:
        try:
            mm1k = MM1KQueue(arrival_rate, service_rate, max_capacity)
            results[f"M/M/1/{max_capacity}"] = mm1k.calculate_metrics()
        except ValueError as e:
            results[f"M/M/1/{max_capacity}"] = {"error": str(e)}
    
    try:
        mg1_exp = MG1Queue(arrival_rate, service_rate, 1 / (service_rate ** 2))
        results["M/G/1 (Exponential)"] = mg1_exp.calculate_metrics()
    except ValueError as e:
        results["M/G/1 (Exponential)"] = {"error": str(e)}
    
    try:
        mg1_det = MG1Queue(arrival_rate, service_rate, 0)
        results["M/D/1 (Deterministic)"] = mg1_det.calculate_metrics()
    except ValueError as e:
        results["M/D/1 (Deterministic)"] = {"error": str(e)}
    
    return results

def erlang_c(arrival_rate: float, service_rate: float, num_servers: int) -> float:
    rho = arrival_rate / (num_servers * service_rate)
    if rho >= 1:
        return 1.0
    
    a = arrival_rate / service_rate
    
    sum_term = sum(a ** n / math.factorial(n) for n in range(num_servers))
    last_term = (a ** num_servers / math.factorial(num_servers)) * (1 / (1 - rho))
    
    return last_term / (sum_term + last_term)

def erlang_b(arrival_rate: float, service_rate: float, num_servers: int) -> float:
    a = arrival_rate / service_rate
    
    numerator = (a ** num_servers) / math.factorial(num_servers)
    denominator = sum(a ** n / math.factorial(n) for n in range(num_servers + 1))
    
    return numerator / denominator
