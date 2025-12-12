import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import json

class DiningHallDataGenerator:
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        self.seed = seed
        
        self.meal_periods = {
            'breakfast': {'start': 7, 'end': 10, 'peak': 8.5, 'base_rate': 120},
            'lunch': {'start': 11, 'end': 14, 'peak': 12.5, 'base_rate': 300},
            'dinner': {'start': 17, 'end': 21, 'peak': 18.5, 'base_rate': 250}
        }
        
        self.day_multipliers = {
            0: 1.0,   # Monday
            1: 1.05,  # Tuesday
            2: 1.1,   # Wednesday
            3: 1.0,   # Thursday
            4: 0.85,  # Friday
            5: 0.6,   # Saturday
            6: 0.7    # Sunday
        }
    
    def _gaussian_rate(self, hour: float, peak: float, base_rate: float, 
                       spread: float = 1.0) -> float:
        return base_rate * np.exp(-((hour - peak) ** 2) / (2 * spread ** 2))
    
    def _generate_hourly_arrivals(self, date: datetime, hour: int) -> int:
        day_of_week = date.weekday()
        day_mult = self.day_multipliers[day_of_week]
        
        total_rate = 0
        for period_name, period in self.meal_periods.items():
            if period['start'] <= hour < period['end']:
                rate = self._gaussian_rate(hour + 0.5, period['peak'], 
                                          period['base_rate'])
                total_rate += rate
        
        total_rate *= day_mult
        
        noise = np.random.normal(1, 0.15)
        total_rate *= max(0.5, min(1.5, noise))
        
        arrivals = np.random.poisson(max(0, total_rate))
        return int(arrivals)
    
    def generate_daily_data(self, date: datetime) -> pd.DataFrame:
        records = []
        
        for hour in range(7, 22):
            arrivals = self._generate_hourly_arrivals(date, hour)
            
            for minute_slot in range(0, 60, 15):
                slot_arrivals = int(arrivals * 0.25 * np.random.uniform(0.8, 1.2))
                
                timestamp = date.replace(hour=hour, minute=minute_slot, 
                                         second=0, microsecond=0)
                
                records.append({
                    'timestamp': timestamp,
                    'date': date.strftime('%Y-%m-%d'),
                    'day_of_week': date.strftime('%A'),
                    'hour': hour,
                    'minute': minute_slot,
                    'timeslot': f"{hour:02d}:{minute_slot:02d}",
                    'arrivals': max(0, slot_arrivals),
                    'meal_period': self._get_meal_period(hour)
                })
        
        return pd.DataFrame(records)
    
    def _get_meal_period(self, hour: int) -> str:
        for period_name, period in self.meal_periods.items():
            if period['start'] <= hour < period['end']:
                return period_name
        return 'closed'
    
    def generate_multi_day_data(self, start_date: datetime, 
                                 num_days: int = 14) -> pd.DataFrame:
        all_data = []
        
        for day_offset in range(num_days):
            current_date = start_date + timedelta(days=day_offset)
            daily_data = self.generate_daily_data(current_date)
            all_data.append(daily_data)
        
        return pd.concat(all_data, ignore_index=True)
    
    def generate_arrival_times(self, date: datetime, hour: int, 
                               num_arrivals: int) -> List[datetime]:
        if num_arrivals <= 0:
            return []
        
        minutes = np.random.uniform(0, 60, num_arrivals)
        minutes.sort()
        
        arrival_times = []
        for minute in minutes:
            arrival_time = date.replace(hour=hour, minute=0, second=0, 
                                        microsecond=0) + timedelta(minutes=minute)
            arrival_times.append(arrival_time)
        
        return arrival_times
    
    def get_arrival_rate_by_hour(self, data: pd.DataFrame) -> pd.DataFrame:
        hourly = data.groupby('hour').agg({
            'arrivals': ['mean', 'std', 'sum']
        }).round(2)
        hourly.columns = ['avg_arrivals', 'std_arrivals', 'total_arrivals']
        return hourly.reset_index()
    
    def get_arrival_rate_by_day(self, data: pd.DataFrame) -> pd.DataFrame:
        daily = data.groupby('day_of_week').agg({
            'arrivals': ['mean', 'sum']
        }).round(2)
        daily.columns = ['avg_arrivals', 'total_arrivals']
        
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                     'Friday', 'Saturday', 'Sunday']
        daily = daily.reindex(day_order)
        return daily.reset_index()
    
    def export_to_json(self, data: pd.DataFrame, filepath: str):
        data_copy = data.copy()
        data_copy['timestamp'] = data_copy['timestamp'].astype(str)
        
        with open(filepath, 'w') as f:
            json.dump(data_copy.to_dict(orient='records'), f, indent=2)
    
    def export_to_csv(self, data: pd.DataFrame, filepath: str):
        data.to_csv(filepath, index=False)


def generate_sample_data(num_days: int = 14, seed: int = 42) -> Dict:
    generator = DiningHallDataGenerator(seed=seed)
    start_date = datetime(2024, 1, 1)
    
    data = generator.generate_multi_day_data(start_date, num_days)
    
    hourly_rates = generator.get_arrival_rate_by_hour(data)
    daily_rates = generator.get_arrival_rate_by_day(data)
    
    total_arrivals = data['arrivals'].sum()
    avg_per_day = data.groupby('date')['arrivals'].sum().mean()
    
    peak_hour = hourly_rates.loc[hourly_rates['avg_arrivals'].idxmax()]
    
    return {
        'data': data,
        'hourly_rates': hourly_rates,
        'daily_rates': daily_rates,
        'summary': {
            'total_arrivals': int(total_arrivals),
            'avg_per_day': round(avg_per_day, 1),
            'peak_hour': int(peak_hour['hour']),
            'peak_hour_avg': round(peak_hour['avg_arrivals'], 1),
            'num_days': num_days
        }
    }


if __name__ == '__main__':
    result = generate_sample_data(14)
    print(f"Generated {result['summary']['num_days']} days of data")
    print(f"Total arrivals: {result['summary']['total_arrivals']}")
    print(f"Average per day: {result['summary']['avg_per_day']}")
    print(f"Peak hour: {result['summary']['peak_hour']}:00 with avg {result['summary']['peak_hour_avg']} arrivals")
