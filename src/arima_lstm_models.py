import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, acf, pacf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

@dataclass
class ForecastResult:
    predictions: np.ndarray
    confidence_lower: Optional[np.ndarray]
    confidence_upper: Optional[np.ndarray]
    metrics: Dict
    model_type: str

class ARIMAForecaster:
    def __init__(self, order: Tuple[int, int, int] = (5, 1, 0)):
        self.order = order
        self.model = None
        self.fitted_model = None
        self.scaler = MinMaxScaler()
    
    def check_stationarity(self, data: np.ndarray) -> Dict:
        result = adfuller(data, autolag='AIC')
        return {
            'adf_statistic': result[0],
            'p_value': result[1],
            'is_stationary': result[1] < 0.05,
            'critical_values': result[4]
        }
    
    def fit(self, data: np.ndarray) -> 'ARIMAForecaster':
        self.model = ARIMA(data, order=self.order)
        self.fitted_model = self.model.fit()
        return self
    
    def predict(self, steps: int, return_conf_int: bool = True) -> ForecastResult:
        if self.fitted_model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        forecast = self.fitted_model.get_forecast(steps=steps)
        pred_mean = forecast.predicted_mean
        predictions = np.asarray(pred_mean).flatten()
        
        conf_lower = None
        conf_upper = None
        if return_conf_int:
            conf_int = forecast.conf_int()
            conf_int_arr = np.asarray(conf_int)
            conf_lower = conf_int_arr[:, 0]
            conf_upper = conf_int_arr[:, 1]
        
        return ForecastResult(
            predictions=predictions,
            confidence_lower=conf_lower,
            confidence_upper=conf_upper,
            metrics=self._get_model_metrics(),
            model_type='ARIMA'
        )
    
    def _get_model_metrics(self) -> Dict:
        if self.fitted_model is None:
            return {}
        
        return {
            'aic': self.fitted_model.aic,
            'bic': self.fitted_model.bic,
            'order': self.order
        }
    
    def auto_select_order(self, data: np.ndarray, 
                          max_p: int = 5, max_d: int = 2, max_q: int = 5) -> Tuple[int, int, int]:
        best_aic = float('inf')
        best_order = (1, 1, 0)
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        model = ARIMA(data, order=(p, d, q))
                        fitted = model.fit()
                        if fitted.aic < best_aic:
                            best_aic = fitted.aic
                            best_order = (p, d, q)
                    except:
                        continue
        
        self.order = best_order
        return best_order


class SimpleLSTMForecaster:
    def __init__(self, lookback: int = 24, units: int = 50):
        self.lookback = lookback
        self.units = units
        self.scaler = MinMaxScaler()
        self.weights = None
        self.is_fitted = False
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(data) - self.lookback):
            X.append(data[i:(i + self.lookback)])
            y.append(data[i + self.lookback])
        return np.array(X), np.array(y)
    
    def fit(self, data: np.ndarray, epochs: int = 50) -> 'SimpleLSTMForecaster':
        scaled_data = self.scaler.fit_transform(data.reshape(-1, 1)).flatten()
        X, y = self._create_sequences(scaled_data)
        
        np.random.seed(42)
        self.weights = {
            'input': np.random.randn(self.lookback, self.units) * 0.1,
            'hidden': np.random.randn(self.units, 1) * 0.1,
            'bias': np.zeros(1)
        }
        
        learning_rate = 0.01
        for epoch in range(epochs):
            for i in range(len(X)):
                hidden = np.tanh(X[i] @ self.weights['input'])
                pred = hidden @ self.weights['hidden'] + self.weights['bias']
                
                error = y[i] - pred[0]
                
                self.weights['hidden'] += learning_rate * error * hidden.reshape(-1, 1)
                self.weights['bias'] += learning_rate * error
        
        self.is_fitted = True
        self.last_sequence = scaled_data[-self.lookback:]
        return self
    
    def predict(self, steps: int) -> ForecastResult:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        predictions = []
        current_seq = self.last_sequence.copy()
        
        for _ in range(steps):
            hidden = np.tanh(current_seq @ self.weights['input'])
            pred = hidden @ self.weights['hidden'] + self.weights['bias']
            predictions.append(pred[0])
            
            current_seq = np.roll(current_seq, -1)
            current_seq[-1] = pred[0]
        
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions).flatten()
        
        std_dev = np.std(predictions) * 0.1
        conf_lower = predictions - 1.96 * std_dev
        conf_upper = predictions + 1.96 * std_dev
        
        return ForecastResult(
            predictions=predictions,
            confidence_lower=conf_lower,
            confidence_upper=conf_upper,
            metrics={'lookback': self.lookback, 'units': self.units},
            model_type='SimpleLSTM'
        )


class HybridForecaster:
    def __init__(self):
        self.arima = ARIMAForecaster(order=(5, 1, 0))
        self.lstm = SimpleLSTMForecaster(lookback=24, units=32)
        self.arima_weight = 0.6
        self.lstm_weight = 0.4
    
    def fit(self, data: np.ndarray) -> 'HybridForecaster':
        self.arima.fit(data)
        self.lstm.fit(data)
        return self
    
    def predict(self, steps: int) -> ForecastResult:
        arima_result = self.arima.predict(steps)
        lstm_result = self.lstm.predict(steps)
        
        predictions = (self.arima_weight * arima_result.predictions + 
                      self.lstm_weight * lstm_result.predictions)
        
        conf_lower = (self.arima_weight * arima_result.confidence_lower + 
                     self.lstm_weight * lstm_result.confidence_lower)
        conf_upper = (self.arima_weight * arima_result.confidence_upper + 
                     self.lstm_weight * lstm_result.confidence_upper)
        
        return ForecastResult(
            predictions=predictions,
            confidence_lower=conf_lower,
            confidence_upper=conf_upper,
            metrics={
                'arima_weight': self.arima_weight,
                'lstm_weight': self.lstm_weight,
                'arima_metrics': arima_result.metrics,
                'lstm_metrics': lstm_result.metrics
            },
            model_type='Hybrid'
        )


def evaluate_forecast(actual: np.ndarray, predicted: np.ndarray) -> Dict:
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-10))) * 100
    
    return {
        'mse': round(mse, 4),
        'rmse': round(rmse, 4),
        'mae': round(mae, 4),
        'mape': round(mape, 2)
    }


def forecast_arrivals(historical_data: np.ndarray, 
                      forecast_hours: int = 24,
                      model_type: str = 'hybrid') -> Dict:
    if model_type == 'arima':
        forecaster = ARIMAForecaster()
    elif model_type == 'lstm':
        forecaster = SimpleLSTMForecaster()
    else:
        forecaster = HybridForecaster()
    
    forecaster.fit(historical_data)
    result = forecaster.predict(forecast_hours)
    
    return {
        'predictions': result.predictions.tolist(),
        'confidence_lower': result.confidence_lower.tolist() if result.confidence_lower is not None else None,
        'confidence_upper': result.confidence_upper.tolist() if result.confidence_upper is not None else None,
        'model_type': result.model_type,
        'metrics': result.metrics
    }


if __name__ == '__main__':
    np.random.seed(42)
    hours = 24 * 7
    t = np.arange(hours)
    
    base = 50 + 30 * np.sin(2 * np.pi * t / 24)
    noise = np.random.normal(0, 10, hours)
    data = np.maximum(0, base + noise)
    
    train_data = data[:-24]
    test_data = data[-24:]
    
    print("ARIMA Forecast:")
    arima = ARIMAForecaster(order=(2, 1, 1))
    arima.fit(train_data)
    arima_result = arima.predict(24)
    arima_metrics = evaluate_forecast(test_data, arima_result.predictions)
    print(f"  RMSE: {arima_metrics['rmse']}")
    
    print("\nLSTM Forecast:")
    lstm = SimpleLSTMForecaster(lookback=24)
    lstm.fit(train_data, epochs=30)
    lstm_result = lstm.predict(24)
    lstm_metrics = evaluate_forecast(test_data, lstm_result.predictions)
    print(f"  RMSE: {lstm_metrics['rmse']}")
    
    print("\nHybrid Forecast:")
    hybrid = HybridForecaster()
    hybrid.fit(train_data)
    hybrid_result = hybrid.predict(24)
    hybrid_metrics = evaluate_forecast(test_data, hybrid_result.predictions)
    print(f"  RMSE: {hybrid_metrics['rmse']}")
