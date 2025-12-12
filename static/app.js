document.addEventListener('DOMContentLoaded', function() {
    initTabs();
    initSimulationForm();
    initTheoryForm();
    initComparisonForm();
});

function initTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            document.getElementById(btn.dataset.tab).classList.add('active');
        });
    });
}

function initSimulationForm() {
    const form = document.getElementById('simulation-form');
    
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const btn = form.querySelector('button[type="submit"]');
        btn.innerHTML = '<span class="loading"></span>Running...';
        btn.disabled = true;

        const data = {
            arrival_rate: parseFloat(document.getElementById('sim-arrival-rate').value),
            service_rate: parseFloat(document.getElementById('sim-service-rate').value),
            num_servers: parseInt(document.getElementById('sim-servers').value),
            simulation_time: parseInt(document.getElementById('sim-time').value),
            num_runs: parseInt(document.getElementById('sim-runs').value)
        };

        try {
            const response = await fetch('/api/simulate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            const result = await response.json();
            
            if (result.error) {
                showError('simulation-results', result.error);
            } else {
                displaySimulationResults(result);
            }
        } catch (error) {
            showError('simulation-results', 'Failed to run simulation: ' + error.message);
        }

        btn.innerHTML = 'Run Simulation';
        btn.disabled = false;
    });
}

function displaySimulationResults(data) {
    const resultsSection = document.getElementById('simulation-results');
    resultsSection.style.display = 'block';

    document.getElementById('sim-avg-wait').textContent = data.avg_wait_time.toFixed(4);
    document.getElementById('sim-avg-system').textContent = data.avg_system_time.toFixed(4);
    document.getElementById('sim-utilization').textContent = (data.avg_utilization * 100).toFixed(1) + '%';
    document.getElementById('sim-throughput').textContent = data.avg_throughput.toFixed(3);
    document.getElementById('sim-max-queue').textContent = data.avg_max_queue_length.toFixed(1);

    if (data.queue_length_data) {
        renderQueueLengthChart(data.queue_length_data);
    }
}

function renderQueueLengthChart(data) {
    const ctx = document.getElementById('queue-length-chart').getContext('2d');
    
    if (window.queueLengthChart) {
        window.queueLengthChart.destroy();
    }

    window.queueLengthChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: data.times,
            datasets: [{
                label: 'Queue Length',
                data: data.lengths,
                borderColor: '#10b981',
                backgroundColor: 'rgba(16, 185, 129, 0.1)',
                fill: true,
                tension: 0.1,
                pointRadius: 0
            }]
        },
        options: {
            responsive: true,
            plugins: {
                title: {
                    display: true,
                    text: 'Queue Length Over Time',
                    color: '#f1f5f9'
                },
                legend: {
                    labels: { color: '#94a3b8' }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Time', color: '#94a3b8' },
                    ticks: { color: '#94a3b8' },
                    grid: { color: '#334155' }
                },
                y: {
                    title: { display: true, text: 'Queue Length', color: '#94a3b8' },
                    ticks: { color: '#94a3b8' },
                    grid: { color: '#334155' }
                }
            }
        }
    });
}

function initTheoryForm() {
    const form = document.getElementById('theory-form');
    const modelSelect = document.getElementById('theory-model');

    modelSelect.addEventListener('change', () => {
        document.getElementById('servers-group').style.display = 
            modelSelect.value === 'mmc' ? 'flex' : 'none';
        document.getElementById('capacity-group').style.display = 
            modelSelect.value === 'mm1k' ? 'flex' : 'none';
        document.getElementById('variance-group').style.display = 
            modelSelect.value === 'mg1' ? 'flex' : 'none';
    });

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const btn = form.querySelector('button[type="submit"]');
        btn.innerHTML = '<span class="loading"></span>Calculating...';
        btn.disabled = true;

        const data = {
            model: modelSelect.value,
            arrival_rate: parseFloat(document.getElementById('theory-arrival-rate').value),
            service_rate: parseFloat(document.getElementById('theory-service-rate').value),
            num_servers: parseInt(document.getElementById('theory-servers').value),
            max_capacity: parseInt(document.getElementById('theory-capacity').value),
            service_variance: parseFloat(document.getElementById('theory-variance').value)
        };

        try {
            const response = await fetch('/api/theory', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            const result = await response.json();
            
            if (result.error) {
                showError('theory-results', result.error);
            } else {
                displayTheoryResults(result);
            }
        } catch (error) {
            showError('theory-results', 'Calculation failed: ' + error.message);
        }

        btn.innerHTML = 'Calculate';
        btn.disabled = false;
    });
}

function displayTheoryResults(data) {
    const resultsSection = document.getElementById('theory-results');
    resultsSection.style.display = 'block';

    document.getElementById('theory-model-name').textContent = data.description || 'Results';
    document.getElementById('theory-L').textContent = data.L.toFixed(4);
    document.getElementById('theory-Lq').textContent = data.Lq.toFixed(4);
    document.getElementById('theory-W').textContent = data.W.toFixed(4);
    document.getElementById('theory-Wq').textContent = data.Wq.toFixed(4);
    document.getElementById('theory-rho').textContent = (data.rho * 100).toFixed(1) + '%';
    document.getElementById('theory-P0').textContent = (data.P0 * 100).toFixed(2) + '%';

    const extraMetrics = document.getElementById('extra-metrics');
    extraMetrics.innerHTML = '';
    
    if (data.blocking_probability !== undefined) {
        extraMetrics.innerHTML = `
            <div class="metric-card" style="margin-top: 1rem;">
                <div class="metric-value">${(data.blocking_probability * 100).toFixed(2)}%</div>
                <div class="metric-label">Blocking Probability</div>
            </div>
        `;
    }
}

function initComparisonForm() {
    const form = document.getElementById('comparison-form');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const btn = form.querySelector('button[type="submit"]');
        btn.innerHTML = '<span class="loading"></span>Comparing...';
        btn.disabled = true;

        const data = {
            arrival_rate: parseFloat(document.getElementById('comp-arrival-rate').value),
            service_rate: parseFloat(document.getElementById('comp-service-rate').value),
            num_servers: parseInt(document.getElementById('comp-servers').value),
            max_capacity: parseInt(document.getElementById('comp-capacity').value)
        };

        try {
            const response = await fetch('/api/compare', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            const result = await response.json();
            displayComparisonResults(result);
        } catch (error) {
            showError('comparison-results', 'Comparison failed: ' + error.message);
        }

        btn.innerHTML = 'Compare All Models';
        btn.disabled = false;
    });
}

function displayComparisonResults(data) {
    const resultsSection = document.getElementById('comparison-results');
    resultsSection.style.display = 'block';

    const models = [];
    const waitTimes = [];
    const queueLengths = [];

    const tbody = document.querySelector('#comparison-table tbody');
    tbody.innerHTML = '';

    for (const [model, metrics] of Object.entries(data)) {
        if (metrics.error) {
            const row = document.createElement('tr');
            row.innerHTML = `<td>${model}</td><td colspan="5" style="color: var(--error);">${metrics.error}</td>`;
            tbody.appendChild(row);
        } else {
            models.push(model);
            waitTimes.push(metrics.Wq);
            queueLengths.push(metrics.Lq);

            const row = document.createElement('tr');
            row.innerHTML = `
                <td><strong>${model}</strong></td>
                <td>${metrics.L.toFixed(4)}</td>
                <td>${metrics.Lq.toFixed(4)}</td>
                <td>${metrics.W.toFixed(4)}</td>
                <td>${metrics.Wq.toFixed(4)}</td>
                <td>${(metrics.rho * 100).toFixed(1)}%</td>
            `;
            tbody.appendChild(row);
        }
    }

    renderComparisonChart(models, waitTimes, queueLengths);
}

function renderComparisonChart(models, waitTimes, queueLengths) {
    const ctx = document.getElementById('comparison-chart').getContext('2d');
    
    if (window.comparisonChart) {
        window.comparisonChart.destroy();
    }

    window.comparisonChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: models,
            datasets: [
                {
                    label: 'Avg Wait Time (Wq)',
                    data: waitTimes,
                    backgroundColor: '#4f46e5',
                    borderRadius: 4
                },
                {
                    label: 'Avg Queue Length (Lq)',
                    data: queueLengths,
                    backgroundColor: '#10b981',
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            plugins: {
                title: {
                    display: true,
                    text: 'Model Comparison',
                    color: '#f1f5f9'
                },
                legend: {
                    labels: { color: '#94a3b8' }
                }
            },
            scales: {
                x: {
                    ticks: { color: '#94a3b8' },
                    grid: { color: '#334155' }
                },
                y: {
                    ticks: { color: '#94a3b8' },
                    grid: { color: '#334155' }
                }
            }
        }
    });
}

function showError(containerId, message) {
    const container = document.getElementById(containerId);
    container.style.display = 'block';
    container.innerHTML = `<div class="error-message">${message}</div>`;
}
