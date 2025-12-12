import math
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from scipy import special

@dataclass
class MMsMetrics:
    arrival_rate: float
    service_rate: float
    num_servers: int
    utilization: float
    L: float
    Lq: float
    W: float
    Wq: float
    P0: float
    Pw: float
    description: str = ""

class MMsAnalyzer:
    def __init__(self, arrival_rate: float, service_rate: float, num_servers: int):
        if arrival_rate <= 0 or service_rate <= 0 or num_servers <= 0:
            raise ValueError("All parameters must be positive")
        
        self.lambda_ = arrival_rate
        self.mu = service_rate
        self.s = num_servers
        self.rho = arrival_rate / (num_servers * service_rate)
        
        if self.rho >= 1:
            raise ValueError(f"System is unstable: utilization {self.rho:.2%} >= 100%")
    
    def _calculate_P0(self) -> float:
        a = self.lambda_ / self.mu
        
        sum_term = sum((a ** n) / math.factorial(n) for n in range(self.s))
        last_term = ((a ** self.s) / math.factorial(self.s)) * (1 / (1 - self.rho))
        
        return 1 / (sum_term + last_term)
    
    def _calculate_Pw(self, P0: float) -> float:
        a = self.lambda_ / self.mu
        return ((a ** self.s) / math.factorial(self.s)) * (1 / (1 - self.rho)) * P0
    
    def calculate_metrics(self) -> MMsMetrics:
        P0 = self._calculate_P0()
        Pw = self._calculate_Pw(P0)
        
        Lq = (Pw * self.rho) / (1 - self.rho)
        L = Lq + (self.lambda_ / self.mu)
        Wq = Lq / self.lambda_
        W = Wq + (1 / self.mu)
        
        return MMsMetrics(
            arrival_rate=self.lambda_,
            service_rate=self.mu,
            num_servers=self.s,
            utilization=self.rho,
            L=L,
            Lq=Lq,
            W=W,
            Wq=Wq,
            P0=P0,
            Pw=Pw,
            description=f"M/M/{self.s} Queue Analysis"
        )
    
    def probability_n_customers(self, n: int) -> float:
        P0 = self._calculate_P0()
        a = self.lambda_ / self.mu
        
        if n < self.s:
            return ((a ** n) / math.factorial(n)) * P0
        else:
            return ((a ** n) / (math.factorial(self.s) * (self.s ** (n - self.s)))) * P0
    
    def probability_wait_exceeds(self, t: float) -> float:
        Pw = self._calculate_Pw(self._calculate_P0())
        return Pw * math.exp(-self.s * self.mu * (1 - self.rho) * t)


class StaffingOptimizer:
    def __init__(self, arrival_rate: float, service_rate: float):
        self.lambda_ = arrival_rate
        self.mu = service_rate
    
    def minimum_servers(self) -> int:
        return max(1, math.ceil(self.lambda_ / self.mu))
    
    def find_optimal_staffing(self, max_wait_time: float, 
                               target_probability: float = 0.95) -> Dict:
        min_servers = self.minimum_servers()
        results = []
        
        for s in range(min_servers, min_servers + 20):
            try:
                analyzer = MMsAnalyzer(self.lambda_, self.mu, s)
                metrics = analyzer.calculate_metrics()
                
                wait_target_met = metrics.Wq <= max_wait_time
                
                P_wait_under_target = 1 - analyzer.probability_wait_exceeds(max_wait_time)
                probability_met = P_wait_under_target >= target_probability
                
                results.append({
                    'servers': s,
                    'utilization': metrics.utilization,
                    'avg_wait': metrics.Wq,
                    'avg_queue': metrics.Lq,
                    'wait_target_met': wait_target_met,
                    'probability_met': probability_met,
                    'P_wait_under_target': P_wait_under_target
                })
                
                if wait_target_met and probability_met:
                    break
                    
            except ValueError:
                continue
        
        if not results:
            return {'error': 'No valid staffing configuration found'}
        
        optimal = None
        for r in results:
            if r['wait_target_met'] and r['probability_met']:
                optimal = r
                break
        
        if optimal is None:
            optimal = results[-1]
        
        return {
            'optimal': optimal,
            'all_options': results,
            'min_servers': min_servers
        }
    
    def sensitivity_analysis(self, base_servers: int, 
                             arrival_rate_range: Tuple[float, float],
                             steps: int = 10) -> List[Dict]:
        results = []
        
        rates = np.linspace(arrival_rate_range[0], arrival_rate_range[1], steps)
        
        for rate in rates:
            try:
                analyzer = MMsAnalyzer(rate, self.mu, base_servers)
                metrics = analyzer.calculate_metrics()
                
                results.append({
                    'arrival_rate': rate,
                    'utilization': metrics.utilization,
                    'avg_wait': metrics.Wq,
                    'avg_queue': metrics.Lq,
                    'stable': True
                })
            except ValueError:
                results.append({
                    'arrival_rate': rate,
                    'utilization': rate / (base_servers * self.mu),
                    'avg_wait': float('inf'),
                    'avg_queue': float('inf'),
                    'stable': False
                })
        
        return results


def analyze_dining_hall_scenario(arrivals_per_hour: float, 
                                  service_time_minutes: float,
                                  num_servers: int) -> Dict:
    arrival_rate = arrivals_per_hour / 60
    service_rate = 1 / service_time_minutes
    
    try:
        analyzer = MMsAnalyzer(arrival_rate, service_rate, num_servers)
        metrics = analyzer.calculate_metrics()
        
        return {
            'input': {
                'arrivals_per_hour': arrivals_per_hour,
                'service_time_minutes': service_time_minutes,
                'num_servers': num_servers
            },
            'metrics': {
                'utilization_pct': round(metrics.utilization * 100, 1),
                'avg_wait_minutes': round(metrics.Wq * 60, 2),
                'avg_system_time_minutes': round(metrics.W * 60, 2),
                'avg_queue_length': round(metrics.Lq, 2),
                'avg_in_system': round(metrics.L, 2),
                'prob_wait': round(metrics.Pw * 100, 1),
                'prob_empty': round(metrics.P0 * 100, 1)
            },
            'status': 'stable'
        }
    except ValueError as e:
        return {
            'input': {
                'arrivals_per_hour': arrivals_per_hour,
                'service_time_minutes': service_time_minutes,
                'num_servers': num_servers
            },
            'error': str(e),
            'status': 'unstable'
        }


def recommend_staffing(arrivals_per_hour: float, 
                        service_time_minutes: float,
                        target_wait_minutes: float = 5.0) -> Dict:
    arrival_rate = arrivals_per_hour / 60
    service_rate = 1 / service_time_minutes
    target_wait = target_wait_minutes / 60
    
    optimizer = StaffingOptimizer(arrival_rate, service_rate)
    result = optimizer.find_optimal_staffing(target_wait)
    
    if 'error' in result:
        return result
    
    for option in result['all_options']:
        option['avg_wait_minutes'] = round(option['avg_wait'] * 60, 2)
        option['utilization_pct'] = round(option['utilization'] * 100, 1)
    
    result['optimal']['avg_wait_minutes'] = round(result['optimal']['avg_wait'] * 60, 2)
    result['optimal']['utilization_pct'] = round(result['optimal']['utilization'] * 100, 1)
    
    return result


if __name__ == '__main__':
    scenario = analyze_dining_hall_scenario(
        arrivals_per_hour=180,
        service_time_minutes=2,
        num_servers=8
    )
    
    print("Dining Hall Analysis:")
    print(f"  Utilization: {scenario['metrics']['utilization_pct']}%")
    print(f"  Avg Wait: {scenario['metrics']['avg_wait_minutes']} minutes")
    print(f"  Avg Queue Length: {scenario['metrics']['avg_queue_length']}")
    
    staffing = recommend_staffing(
        arrivals_per_hour=180,
        service_time_minutes=2,
        target_wait_minutes=3.0
    )
    
    print(f"\nRecommended Staffing: {staffing['optimal']['servers']} servers")
    print(f"  Expected Wait: {staffing['optimal']['avg_wait_minutes']} minutes")
