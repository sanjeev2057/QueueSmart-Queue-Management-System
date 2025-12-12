import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from .mm_s_analysis import MMsAnalyzer, analyze_dining_hall_scenario, recommend_staffing
from .queue_simulator import QueueSimulator, run_multiple_simulations

@dataclass
class ScenarioConfig:
    name: str
    arrivals_per_hour: float
    service_time_minutes: float
    num_servers: int
    description: str = ""

@dataclass
class ScenarioResult:
    config: ScenarioConfig
    theory_metrics: Dict
    simulation_metrics: Dict
    comparison: Dict

class ScenarioComparator:
    def __init__(self, simulation_time: float = 480, num_runs: int = 10):
        self.simulation_time = simulation_time
        self.num_runs = num_runs
    
    def analyze_scenario(self, config: ScenarioConfig) -> ScenarioResult:
        theory = analyze_dining_hall_scenario(
            config.arrivals_per_hour,
            config.service_time_minutes,
            config.num_servers
        )
        
        arrival_rate = config.arrivals_per_hour / 60
        service_rate = 1 / config.service_time_minutes
        utilization = arrival_rate / (config.num_servers * service_rate)
        
        min_servers_needed = int(np.ceil(arrival_rate / service_rate)) + 1
        
        if utilization >= 1.0:
            sim_metrics = {
                'avg_wait_minutes': None,
                'avg_system_time_minutes': None,
                'utilization_pct': round(utilization * 100, 1),
                'throughput_per_hour': round(config.num_servers * service_rate * 60, 1),
                'max_queue_length': None,
                'is_stable': False,
                'min_servers_needed': min_servers_needed,
                'warning': f'System unstable! Arrivals ({config.arrivals_per_hour}/hr) exceed capacity ({round(config.num_servers * service_rate * 60, 1)}/hr). Need at least {min_servers_needed} servers.'
            }
        else:
            sim_results = run_multiple_simulations(
                arrival_rate=arrival_rate,
                service_rate=service_rate,
                num_servers=config.num_servers,
                simulation_time=self.simulation_time,
                num_runs=self.num_runs
            )
            
            sim_metrics = {
                'avg_wait_minutes': round(sim_results['avg_wait_time'] * 60, 2),
                'avg_system_time_minutes': round(sim_results['avg_system_time'] * 60, 2),
                'utilization_pct': round(sim_results['avg_utilization'] * 100, 1),
                'throughput_per_hour': round(sim_results['avg_throughput'] * 60, 1),
                'max_queue_length': round(sim_results['avg_max_queue_length'], 1),
                'is_stable': True,
                'min_servers_needed': min_servers_needed
            }
        
        comparison = self._compare_theory_simulation(theory, sim_metrics)
        
        return ScenarioResult(
            config=config,
            theory_metrics=theory.get('metrics', {}),
            simulation_metrics=sim_metrics,
            comparison=comparison
        )
    
    def _compare_theory_simulation(self, theory: Dict, simulation: Dict) -> Dict:
        if theory.get('status') != 'stable':
            return {'error': 'Theory analysis unstable'}
        
        theory_metrics = theory.get('metrics', {})
        
        wait_diff = abs(theory_metrics.get('avg_wait_minutes', 0) - 
                       simulation.get('avg_wait_minutes', 0))
        util_diff = abs(theory_metrics.get('utilization_pct', 0) - 
                       simulation.get('utilization_pct', 0))
        
        return {
            'wait_time_difference': round(wait_diff, 2),
            'utilization_difference': round(util_diff, 1),
            'theory_wait': theory_metrics.get('avg_wait_minutes', 0),
            'simulation_wait': simulation.get('avg_wait_minutes', 0),
            'theory_utilization': theory_metrics.get('utilization_pct', 0),
            'simulation_utilization': simulation.get('utilization_pct', 0)
        }
    
    def compare_scenarios(self, baseline: ScenarioConfig, 
                          improved: ScenarioConfig) -> Dict:
        baseline_result = self.analyze_scenario(baseline)
        improved_result = self.analyze_scenario(improved)
        
        improvement = self._calculate_improvement(baseline_result, improved_result)
        
        return {
            'baseline': {
                'config': asdict(baseline_result.config),
                'theory': baseline_result.theory_metrics,
                'simulation': baseline_result.simulation_metrics
            },
            'improved': {
                'config': asdict(improved_result.config),
                'theory': improved_result.theory_metrics,
                'simulation': improved_result.simulation_metrics
            },
            'improvement': improvement
        }
    
    def _calculate_improvement(self, baseline: ScenarioResult, 
                               improved: ScenarioResult) -> Dict:
        baseline_stable = baseline.simulation_metrics.get('is_stable', True)
        improved_stable = improved.simulation_metrics.get('is_stable', True)
        
        baseline_wait = baseline.simulation_metrics.get('avg_wait_minutes')
        improved_wait = improved.simulation_metrics.get('avg_wait_minutes')
        
        baseline_util = baseline.simulation_metrics.get('utilization_pct', 0)
        improved_util = improved.simulation_metrics.get('utilization_pct', 0)
        
        if not baseline_stable or not improved_stable or baseline_wait is None or improved_wait is None:
            min_servers = baseline.simulation_metrics.get('min_servers_needed') or improved.simulation_metrics.get('min_servers_needed')
            return {
                'wait_reduction_minutes': None,
                'wait_reduction_pct': None,
                'utilization_change_pct': round(improved_util - baseline_util, 1) if baseline_util and improved_util else None,
                'throughput_change_per_hour': None,
                'servers_added': improved.config.num_servers - baseline.config.num_servers,
                'recommendation': f'System unstable - need at least {min_servers} servers for arrivals to be served.',
                'has_unstable': True
            }
        
        wait_reduction = baseline_wait - improved_wait
        wait_reduction_pct = (wait_reduction / baseline_wait * 100) if baseline_wait > 0 else 0
        
        util_change = improved_util - baseline_util
        
        throughput_baseline = baseline.simulation_metrics.get('throughput_per_hour', 0)
        throughput_improved = improved.simulation_metrics.get('throughput_per_hour', 0)
        throughput_change = throughput_improved - throughput_baseline
        
        return {
            'wait_reduction_minutes': round(wait_reduction, 2),
            'wait_reduction_pct': round(wait_reduction_pct, 1),
            'utilization_change_pct': round(util_change, 1),
            'throughput_change_per_hour': round(throughput_change, 1),
            'servers_added': improved.config.num_servers - baseline.config.num_servers,
            'recommendation': self._get_recommendation(wait_reduction_pct, util_change),
            'has_unstable': False
        }
    
    def _get_recommendation(self, wait_reduction_pct: float, 
                            util_change: float) -> str:
        if wait_reduction_pct > 50 and util_change < 10:
            return "Highly Recommended: Significant wait time improvement with reasonable utilization"
        elif wait_reduction_pct > 25:
            return "Recommended: Good wait time improvement"
        elif wait_reduction_pct > 10:
            return "Marginally Recommended: Modest improvement"
        else:
            return "Not Recommended: Minimal improvement for the additional resources"
    
    def run_sensitivity_analysis(self, base_config: ScenarioConfig,
                                  server_range: Tuple[int, int]) -> List[Dict]:
        results = []
        
        for num_servers in range(server_range[0], server_range[1] + 1):
            config = ScenarioConfig(
                name=f"{num_servers} Servers",
                arrivals_per_hour=base_config.arrivals_per_hour,
                service_time_minutes=base_config.service_time_minutes,
                num_servers=num_servers,
                description=f"Scenario with {num_servers} servers"
            )
            
            try:
                result = self.analyze_scenario(config)
                results.append({
                    'servers': num_servers,
                    'avg_wait_minutes': result.simulation_metrics.get('avg_wait_minutes', 0),
                    'utilization_pct': result.simulation_metrics.get('utilization_pct', 0),
                    'throughput_per_hour': result.simulation_metrics.get('throughput_per_hour', 0),
                    'max_queue': result.simulation_metrics.get('max_queue_length', 0),
                    'status': 'stable'
                })
            except ValueError as e:
                results.append({
                    'servers': num_servers,
                    'error': str(e),
                    'status': 'unstable'
                })
        
        return results


def create_baseline_vs_improved(arrivals_per_hour: float = 180,
                                 service_time_minutes: float = 2,
                                 baseline_servers: int = 5,
                                 improved_servers: int = 7) -> Dict:
    baseline = ScenarioConfig(
        name="Baseline",
        arrivals_per_hour=arrivals_per_hour,
        service_time_minutes=service_time_minutes,
        num_servers=baseline_servers,
        description="Current staffing level"
    )
    
    improved = ScenarioConfig(
        name="Improved",
        arrivals_per_hour=arrivals_per_hour,
        service_time_minutes=service_time_minutes,
        num_servers=improved_servers,
        description="Proposed staffing increase"
    )
    
    comparator = ScenarioComparator(simulation_time=480, num_runs=10)
    return comparator.compare_scenarios(baseline, improved)


def analyze_peak_hours(hourly_arrivals: List[float], 
                        service_time_minutes: float,
                        num_servers: int) -> List[Dict]:
    results = []
    
    for hour, arrivals in enumerate(hourly_arrivals):
        if arrivals > 0:
            scenario = analyze_dining_hall_scenario(
                arrivals_per_hour=arrivals,
                service_time_minutes=service_time_minutes,
                num_servers=num_servers
            )
            
            results.append({
                'hour': hour,
                'arrivals': arrivals,
                'status': scenario.get('status'),
                'metrics': scenario.get('metrics', {}),
                'error': scenario.get('error')
            })
    
    return results


if __name__ == '__main__':
    result = create_baseline_vs_improved(
        arrivals_per_hour=180,
        service_time_minutes=2,
        baseline_servers=5,
        improved_servers=7
    )
    
    print("Scenario Comparison Results:")
    print(f"\nBaseline ({result['baseline']['config']['num_servers']} servers):")
    print(f"  Avg Wait: {result['baseline']['simulation']['avg_wait_minutes']} min")
    print(f"  Utilization: {result['baseline']['simulation']['utilization_pct']}%")
    
    print(f"\nImproved ({result['improved']['config']['num_servers']} servers):")
    print(f"  Avg Wait: {result['improved']['simulation']['avg_wait_minutes']} min")
    print(f"  Utilization: {result['improved']['simulation']['utilization_pct']}%")
    
    print(f"\nImprovement:")
    print(f"  Wait Reduction: {result['improvement']['wait_reduction_pct']}%")
    print(f"  Recommendation: {result['improvement']['recommendation']}")
