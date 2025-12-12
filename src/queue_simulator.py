import random
import heapq
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum

class EventType(Enum):
    ARRIVAL = "arrival"
    DEPARTURE = "departure"

@dataclass(order=True)
class Event:
    time: float
    event_type: EventType = field(compare=False)
    customer_id: int = field(compare=False)

@dataclass
class Customer:
    id: int
    arrival_time: float
    service_start_time: Optional[float] = None
    departure_time: Optional[float] = None
    
    @property
    def wait_time(self) -> Optional[float]:
        if self.service_start_time is not None:
            return self.service_start_time - self.arrival_time
        return None
    
    @property
    def system_time(self) -> Optional[float]:
        if self.departure_time is not None:
            return self.departure_time - self.arrival_time
        return None

@dataclass
class SimulationMetrics:
    total_customers: int = 0
    customers_served: int = 0
    total_wait_time: float = 0.0
    total_system_time: float = 0.0
    max_queue_length: int = 0
    server_busy_time: float = 0.0
    simulation_time: float = 0.0
    num_servers: int = 1
    queue_length_over_time: List[tuple] = field(default_factory=list)
    wait_times: List[float] = field(default_factory=list)
    system_times: List[float] = field(default_factory=list)
    
    @property
    def avg_wait_time(self) -> float:
        return self.total_wait_time / self.customers_served if self.customers_served > 0 else 0
    
    @property
    def avg_system_time(self) -> float:
        return self.total_system_time / self.customers_served if self.customers_served > 0 else 0
    
    @property
    def server_utilization(self) -> float:
        total_server_capacity = self.simulation_time * self.num_servers
        if total_server_capacity > 0:
            util = self.server_busy_time / total_server_capacity
            return min(util, 1.0)
        return 0
    
    @property
    def throughput(self) -> float:
        return self.customers_served / self.simulation_time if self.simulation_time > 0 else 0

class QueueSimulator:
    def __init__(self, arrival_rate: float, service_rate: float, num_servers: int = 1, 
                 max_queue_size: Optional[int] = None, seed: Optional[int] = None):
        self.arrival_rate = arrival_rate
        self.service_rate = service_rate
        self.num_servers = num_servers
        self.max_queue_size = max_queue_size
        
        if seed is not None:
            random.seed(seed)
        
        self.reset()
    
    def reset(self):
        self.current_time = 0.0
        self.event_queue: List[Event] = []
        self.waiting_queue: List[Customer] = []
        self.customers: dict = {}
        self.next_customer_id = 0
        self.servers_busy = 0
        self.metrics = SimulationMetrics()
        self.customers_rejected = 0
    
    def generate_interarrival_time(self) -> float:
        return random.expovariate(self.arrival_rate)
    
    def generate_service_time(self) -> float:
        return random.expovariate(self.service_rate)
    
    def schedule_event(self, event: Event):
        heapq.heappush(self.event_queue, event)
    
    def handle_arrival(self, event: Event):
        customer = Customer(id=event.customer_id, arrival_time=event.time)
        self.customers[customer.id] = customer
        self.metrics.total_customers += 1
        
        total_in_system = len(self.waiting_queue) + self.servers_busy
        if self.max_queue_size is not None and total_in_system >= self.max_queue_size:
            self.customers_rejected += 1
            return
        
        if self.servers_busy < self.num_servers:
            self.servers_busy += 1
            customer.service_start_time = event.time
            service_time = self.generate_service_time()
            departure_event = Event(
                time=event.time + service_time,
                event_type=EventType.DEPARTURE,
                customer_id=customer.id
            )
            self.schedule_event(departure_event)
        else:
            self.waiting_queue.append(customer)
        
        self.metrics.max_queue_length = max(self.metrics.max_queue_length, len(self.waiting_queue))
        self.metrics.queue_length_over_time.append((event.time, len(self.waiting_queue)))
        
        next_arrival_time = event.time + self.generate_interarrival_time()
        self.next_customer_id += 1
        next_arrival = Event(
            time=next_arrival_time,
            event_type=EventType.ARRIVAL,
            customer_id=self.next_customer_id
        )
        self.schedule_event(next_arrival)
    
    def handle_departure(self, event: Event):
        customer = self.customers[event.customer_id]
        customer.departure_time = event.time
        
        self.metrics.customers_served += 1
        wait_time = customer.wait_time or 0
        system_time = customer.system_time or 0
        
        self.metrics.total_wait_time += wait_time
        self.metrics.total_system_time += system_time
        self.metrics.wait_times.append(wait_time)
        self.metrics.system_times.append(system_time)
        
        service_duration = customer.departure_time - customer.service_start_time
        self.metrics.server_busy_time += service_duration
        
        if self.waiting_queue:
            next_customer = self.waiting_queue.pop(0)
            next_customer.service_start_time = event.time
            service_time = self.generate_service_time()
            departure_event = Event(
                time=event.time + service_time,
                event_type=EventType.DEPARTURE,
                customer_id=next_customer.id
            )
            self.schedule_event(departure_event)
        else:
            self.servers_busy -= 1
        
        self.metrics.queue_length_over_time.append((event.time, len(self.waiting_queue)))
    
    def run(self, simulation_time: float) -> SimulationMetrics:
        self.reset()
        
        first_arrival = Event(
            time=self.generate_interarrival_time(),
            event_type=EventType.ARRIVAL,
            customer_id=self.next_customer_id
        )
        self.schedule_event(first_arrival)
        self.next_customer_id += 1
        
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            
            if event.time > simulation_time:
                break
            
            self.current_time = event.time
            
            if event.event_type == EventType.ARRIVAL:
                self.handle_arrival(event)
            elif event.event_type == EventType.DEPARTURE:
                self.handle_departure(event)
        
        self.metrics.simulation_time = simulation_time
        self.metrics.num_servers = self.num_servers
        return self.metrics

def run_multiple_simulations(arrival_rate: float, service_rate: float, num_servers: int,
                             simulation_time: float, num_runs: int = 10) -> dict:
    all_metrics = []
    
    for i in range(num_runs):
        simulator = QueueSimulator(arrival_rate, service_rate, num_servers, seed=i)
        metrics = simulator.run(simulation_time)
        all_metrics.append(metrics)
    
    avg_wait = sum(m.avg_wait_time for m in all_metrics) / num_runs
    avg_system = sum(m.avg_system_time for m in all_metrics) / num_runs
    avg_utilization = sum(m.server_utilization for m in all_metrics) / num_runs
    avg_throughput = sum(m.throughput for m in all_metrics) / num_runs
    avg_queue_length = sum(m.max_queue_length for m in all_metrics) / num_runs
    
    return {
        "avg_wait_time": avg_wait,
        "avg_system_time": avg_system,
        "avg_utilization": avg_utilization,
        "avg_throughput": avg_throughput,
        "avg_max_queue_length": avg_queue_length,
        "num_runs": num_runs
    }
