// comparison.js
document.addEventListener('DOMContentLoaded', async () => {
  const colors = {
    'Linear Regression': '#38bdf8',
    'ANN':               '#a78bfa',
    'RNN/LSTM':          '#34d399',
    'Backpropagation':   '#f59e0b'
  };

  const supervised = Object.entries(METRICS_DATA).filter(([k]) => k !== 'K-Means');
  const labels     = supervised.map(([k]) => k);
  const shortLbls  = ['LR', 'ANN', 'RNN', 'BP'];
  const barColors  = supervised.map(([k]) => colors[k]);

  const chartDefaults = {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
      x: { ticks: { color: '#94a3b8' }, grid: { display: false } }
    }
  };

  // MAE Chart
  new Chart(document.getElementById('maeChart').getContext('2d'), {
    type: 'bar',
    data: {
      labels: shortLbls,
      datasets: [{ data: supervised.map(([,v]) => v.MAE), backgroundColor: barColors.map(c => c + 'bb'), borderColor: barColors, borderWidth: 2, borderRadius: 6 }]
    },
    options: { ...chartDefaults, plugins: { ...chartDefaults.plugins, tooltip: { callbacks: { label: c => ' MAE: ' + c.raw.toLocaleString() } } } }
  });

  // RMSE Chart
  new Chart(document.getElementById('rmseChart').getContext('2d'), {
    type: 'bar',
    data: {
      labels: shortLbls,
      datasets: [{ data: supervised.map(([,v]) => v.RMSE), backgroundColor: barColors.map(c => c + 'bb'), borderColor: barColors, borderWidth: 2, borderRadius: 6 }]
    },
    options: { ...chartDefaults, plugins: { ...chartDefaults.plugins, tooltip: { callbacks: { label: c => ' RMSE: ' + c.raw.toLocaleString() } } } }
  });

  // R2 Chart
  new Chart(document.getElementById('r2Chart').getContext('2d'), {
    type: 'bar',
    data: {
      labels: shortLbls,
      datasets: [{ data: supervised.map(([,v]) => v.R2), backgroundColor: barColors.map(c => c + 'bb'), borderColor: barColors, borderWidth: 2, borderRadius: 6 }]
    },
    options: { ...chartDefaults, scales: { ...chartDefaults.scales, y: { ...chartDefaults.scales.y, min: 0, max: 1 } }, plugins: { ...chartDefaults.plugins, tooltip: { callbacks: { label: c => ' R²: ' + c.raw } } } }
  });

  // Loss Curves
  let lossChart = null;
  let lossData = null;

  async function loadLoss() {
    if (!lossData) {
      const res = await fetch('/api/loss_curves');
      lossData = await res.json();
    }
  }

  function renderLoss(key) {
    const cfg = {
      ann: { color: '#a78bfa', label: 'ANN' },
      rnn: { color: '#34d399', label: 'RNN/LSTM' },
      bp:  { color: '#f59e0b', label: 'Backpropagation' }
    }[key];

    const d = lossData[key];
    const epochs = Array.from({ length: d.train.length }, (_, i) => i + 1);

    if (lossChart) lossChart.destroy();
    lossChart = new Chart(document.getElementById('lossChart').getContext('2d'), {
      type: 'line',
      data: {
        labels: epochs,
        datasets: [
          { label: 'Train Loss', data: d.train, borderColor: cfg.color, backgroundColor: 'transparent', borderWidth: 2, pointRadius: 0, tension: 0.3 },
          { label: 'Val Loss',   data: d.val,   borderColor: '#f87171', backgroundColor: 'transparent', borderWidth: 2, pointRadius: 0, tension: 0.3, borderDash: [5,3] }
        ]
      },
      options: {
        responsive: true,
        plugins: {
          legend: { labels: { color: '#94a3b8' } },
          title: { display: true, text: `${cfg.label} — Training Loss Curve`, color: '#f1f5f9', font: { size: 13 } }
        },
        scales: {
          y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
          x: { ticks: { color: '#94a3b8', maxTicksLimit: 20 }, grid: { display: false } }
        }
      }
    });
  }

  await loadLoss();
  renderLoss('ann');

  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      await loadLoss();
      renderLoss(btn.dataset.tab);
    });
  });
});
