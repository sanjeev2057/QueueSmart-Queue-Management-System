from flask import Flask, render_template, request, jsonify
import sys
sys.path.insert(0, '.')

from src.queue_simulator import QueueSimulator, run_multiple_simulations
from src.queueing_theory import (
    MM1Queue, MMcQueue, MM1KQueue, MG1Queue, 
    compare_queues, erlang_c, erlang_b
)
from src.cost_optimization import calculate_total_cost, find_optimal_servers, sensitivity_analysis

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/simulate', methods=['POST'])
def simulate():
    try:
        data = request.get_json()
        arrival_rate = float(data.get('arrival_rate', 5))
        service_rate = float(data.get('service_rate', 8))
        num_servers = int(data.get('num_servers', 1))
        simulation_time = float(data.get('simulation_time', 1000))
        num_runs = int(data.get('num_runs', 10))

        if arrival_rate >= service_rate * num_servers:
            return jsonify({
                'error': 'System is unstable: arrival rate must be less than total service capacity'
            }), 400

        results = run_multiple_simulations(
            arrival_rate, service_rate, num_servers, 
            simulation_time, num_runs
        )

        simulator = QueueSimulator(arrival_rate, service_rate, num_servers, seed=42)
        single_run = simulator.run(simulation_time)

        sample_size = min(500, len(single_run.queue_length_over_time))
        step = max(1, len(single_run.queue_length_over_time) // sample_size)
        sampled_data = single_run.queue_length_over_time[::step]

        results['queue_length_data'] = {
            'times': [round(t, 2) for t, _ in sampled_data],
            'lengths': [l for _, l in sampled_data]
        }

        return jsonify(results)

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Simulation failed: {str(e)}'}), 500

@app.route('/api/theory', methods=['POST'])
def theory():
    try:
        data = request.get_json()
        model = data.get('model', 'mm1')
        arrival_rate = float(data.get('arrival_rate', 5))
        service_rate = float(data.get('service_rate', 8))

        if model == 'mm1':
            queue = MM1Queue(arrival_rate, service_rate)
            metrics = queue.calculate_metrics()
            result = {
                'L': metrics.L,
                'Lq': metrics.Lq,
                'W': metrics.W,
                'Wq': metrics.Wq,
                'rho': metrics.rho,
                'P0': metrics.P0,
                'description': metrics.description
            }

        elif model == 'mmc':
            num_servers = int(data.get('num_servers', 2))
            queue = MMcQueue(arrival_rate, service_rate, num_servers)
            metrics = queue.calculate_metrics()
            result = {
                'L': metrics.L,
                'Lq': metrics.Lq,
                'W': metrics.W,
                'Wq': metrics.Wq,
                'rho': metrics.rho,
                'P0': metrics.P0,
                'description': metrics.description,
                'erlang_c': erlang_c(arrival_rate, service_rate, num_servers)
            }

        elif model == 'mm1k':
            max_capacity = int(data.get('max_capacity', 10))
            queue = MM1KQueue(arrival_rate, service_rate, max_capacity)
            metrics = queue.calculate_metrics()
            result = {
                'L': metrics.L,
                'Lq': metrics.Lq,
                'W': metrics.W,
                'Wq': metrics.Wq,
                'rho': metrics.rho,
                'P0': metrics.P0,
                'description': metrics.description,
                'blocking_probability': queue.blocking_probability()
            }

        elif model == 'mg1':
            service_variance = float(data.get('service_variance', 1 / (service_rate ** 2)))
            queue = MG1Queue(arrival_rate, service_rate, service_variance)
            metrics = queue.calculate_metrics()
            result = {
                'L': metrics.L,
                'Lq': metrics.Lq,
                'W': metrics.W,
                'Wq': metrics.Wq,
                'rho': metrics.rho,
                'P0': metrics.P0,
                'description': metrics.description
            }

        else:
            return jsonify({'error': 'Unknown queue model'}), 400

        return jsonify(result)

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Calculation failed: {str(e)}'}), 500

@app.route('/api/compare', methods=['POST'])
def compare():
    try:
        data = request.get_json()
        arrival_rate = float(data.get('arrival_rate', 5))
        service_rate = float(data.get('service_rate', 8))
        num_servers = int(data.get('num_servers', 2))
        max_capacity = int(data.get('max_capacity', 10))

        results = compare_queues(arrival_rate, service_rate, num_servers, max_capacity)

        formatted_results = {}
        for model, metrics in results.items():
            if isinstance(metrics, dict) and 'error' in metrics:
                formatted_results[model] = metrics
            else:
                formatted_results[model] = {
                    'L': metrics.L,
                    'Lq': metrics.Lq,
                    'W': metrics.W,
                    'Wq': metrics.Wq,
                    'rho': metrics.rho,
                    'P0': metrics.P0,
                    'description': metrics.description
                }

        return jsonify(formatted_results)

    except Exception as e:
        return jsonify({'error': f'Comparison failed: {str(e)}'}), 500

@app.route('/api/erlang', methods=['POST'])
def erlang():
    try:
        data = request.get_json()
        arrival_rate = float(data.get('arrival_rate', 5))
        service_rate = float(data.get('service_rate', 8))
        num_servers = int(data.get('num_servers', 2))

        return jsonify({
            'erlang_b': erlang_b(arrival_rate, service_rate, num_servers),
            'erlang_c': erlang_c(arrival_rate, service_rate, num_servers)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Cost Optimization Routes - OR Textbook Section 9.7

@app.route('/cost-optimizer')
def cost_optimizer():
    return render_template('cost_optimization.html')

@app.route('/api/cost-analysis', methods=['POST'])
def api_cost_analysis():
    data = request.get_json()
    try:
        analysis = calculate_total_cost(
            float(data['arrival_rate']),
            float(data['service_rate']),
            int(data['num_servers']),
            float(data['cost_per_server']),
            float(data['cost_per_customer'])
        )
        return jsonify({
            'success': True,
            'num_servers': analysis.num_servers,
            'server_cost': round(analysis.server_cost_total, 2),
            'waiting_cost': round(analysis.waiting_cost_total, 2),
            'total_cost': round(analysis.total_cost, 2),
            'utilization': round(analysis.utilization * 100, 2),
            'avg_wait_time': round(analysis.avg_wait_time, 2),
            'avg_customers': round(analysis.avg_customers_in_system, 2)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/optimal-servers', methods=['POST'])
def api_optimal_servers():
    data = request.get_json()
    try:
        optimal, analyses = find_optimal_servers(
            float(data['arrival_rate']),
            float(data['service_rate']),
            float(data['cost_per_server']),
            float(data['cost_per_customer']),
            int(data.get('max_servers', 50))
        )
        results = [{
            'servers': a.num_servers,
            'total_cost': round(a.total_cost, 2),
            'server_cost': round(a.server_cost_total, 2),
            'waiting_cost': round(a.waiting_cost_total, 2),
            'utilization': round(a.utilization * 100, 2)
        } for a in analyses]
        return jsonify({'success': True, 'optimal_servers': optimal, 'analyses': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/sensitivity', methods=['POST'])
def api_sensitivity():
    data = request.get_json()
    try:
        scenarios = sensitivity_analysis(
            float(data['arrival_rate']),
            float(data['service_rate']),
            int(data['num_servers']),
            float(data.get('variation_percent', 10))
        )
        results = [{
            'scenario': s.scenario_name,
            'arrival_rate': round(s.arrival_rate, 2),
            'percent_change': s.percent_change,
            'wait_time': round(s.avg_wait_time, 2) if s.avg_wait_time != float('inf') else 'Unstable',
            'utilization': round(s.utilization * 100, 2),
            'queue_length': round(s.avg_queue_length, 2) if s.avg_queue_length != float('inf') else 'Unstable'
        } for s in scenarios]
        return jsonify({'success': True, 'scenarios': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400



# Prediction Engine Routes - Reverse Queueing Theory
@app.route('/api/predict-rates', methods=['POST'])
def predict_system_rates():
    """Predict arrival and service rates from observed metrics"""
    data = request.get_json()
    try:
        from src.src.prediction_engine import PredictionInput, predict_rates, validate_prediction, get_recommendations

        # Create input
        pred_input = PredictionInput(
            utilization=float(data['utilization']),
            throughput=float(data['throughput']),
            avg_wait_time=float(data['avg_wait_time']),
            num_servers=int(data['num_servers'])
        )

        # Run prediction
        prediction = predict_rates(pred_input)

        # Validate
        validation = validate_prediction(prediction, pred_input)

        # Get recommendations
        recommendations = get_recommendations(prediction, pred_input)

        return jsonify({
            'success': True,
            'prediction': {
                'arrival_rate': round(prediction.arrival_rate, 2),
                'service_rate': round(prediction.service_rate, 2),
                'traffic_intensity': round(prediction.traffic_intensity, 2),
                'is_stable': prediction.is_stable,
                'confidence': prediction.confidence,
                'notes': prediction.notes
            },
            'validation': validation,
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
Create new file src/cost_optimization.py implementing cost analysis from OR textbook Section 9.7:

1. Add CostAnalysis dataclass
2. Add calculate_total_cost() function: Total Cost = Cs*c + Cw*L  
3. Add find_optimal_servers() to minimize total cost
4. Add sensitivity_analysis() for arrival rate variations

Then add these new API endpoints to app.py:
- /api/cost-analysis (POST) - calculate costs
- /api/optimal-servers (POST) - find optimal # servers  
- /api/sensitivity (POST) - sensitivity analysis

Create new dashboard page templates/cost_optimization.html with:
- Cost calculator form
- Optimal servers finder
- Sensitivity analysis charts

Add navigation link "Cost Optimizer" to index.html
