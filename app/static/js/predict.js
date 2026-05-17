// predict.js
let predChart = null;

document.addEventListener('DOMContentLoaded', () => {
  // Slider sync
  syncSlider('age', 'age_slider');
  syncSlider('bmi', 'bmi_slider');

  // Toggle buttons
  document.querySelectorAll('.toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const field = btn.dataset.field;
      document.querySelectorAll(`.toggle-btn[data-field="${field}"]`).forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(field).value = btn.dataset.value;
    });
  });

  // Region buttons
  document.querySelectorAll('.region-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.region-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('region').value = btn.dataset.value;
    });
  });

  // Children counter
  let childCount = 0;
  document.getElementById('childMinus').addEventListener('click', () => {
    if (childCount > 0) { childCount--; updateChildren(childCount); }
  });
  document.getElementById('childPlus').addEventListener('click', () => {
    if (childCount < 5) { childCount++; updateChildren(childCount); }
  });

  // BMI indicator
  document.getElementById('bmi').addEventListener('input', updateBMIIndicator);
  document.getElementById('bmi_slider').addEventListener('input', updateBMIIndicator);
  updateBMIIndicator();

  // Predict
  document.getElementById('predictBtn').addEventListener('click', predict);
});

function syncSlider(inputId, sliderId) {
  const input = document.getElementById(inputId);
  const slider = document.getElementById(sliderId);
  if (!input || !slider) return;
  input.addEventListener('input', () => { slider.value = input.value; });
  slider.addEventListener('input', () => { input.value = slider.value; });
}

function updateChildren(count) {
  document.getElementById('childrenVal').textContent = count;
  document.getElementById('children').value = count;
}

function updateBMIIndicator() {
  const bmi = parseFloat(document.getElementById('bmi').value);
  const el = document.getElementById('bmiIndicator');
  if (!el) return;
  let label, color;
  if (bmi < 18.5) { label = 'Underweight'; color = '#38bdf8'; }
  else if (bmi < 25) { label = 'Normal ✔'; color = '#34d399'; }
  else if (bmi < 30) { label = 'Overweight'; color = '#f59e0b'; }
  else { label = 'Obese ⚠'; color = '#f87171'; }
  el.textContent = label;
  el.style.background = color + '25';
  el.style.color = color;
}

async function predict() {
  const btn = document.getElementById('predictBtn');
  const btnText = document.getElementById('btnText');
  const btnLoader = document.getElementById('btnLoader');

  btnText.style.display = 'none';
  btnLoader.style.display = 'inline-block';
  btn.disabled = true;

  const payload = {
    age: parseFloat(document.getElementById('age').value),
    sex: document.getElementById('sex').value,
    bmi: parseFloat(document.getElementById('bmi').value),
    children: parseInt(document.getElementById('children').value),
    smoker: document.getElementById('smoker').value,
    region: document.getElementById('region').value
  };

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();

    if (data.status === 'success') {
      showResults(data);
    } else {
      alert('Error: ' + data.message);
    }
  } catch (err) {
    alert('Terjadi kesalahan: ' + err.message);
  } finally {
    btnText.style.display = 'inline';
    btnLoader.style.display = 'none';
    btn.disabled = false;
  }
}

function fmt(n) {
  return '$' + n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function showResults(data) {
  document.getElementById('resultsPlaceholder').style.display = 'none';
  document.getElementById('resultsContent').style.display = 'block';
  document.getElementById('resultsPanel').style.justifyContent = 'flex-start';
  document.getElementById('resultsPanel').style.alignItems = 'flex-start';

  // Ensemble
  document.getElementById('ensembleVal').textContent = fmt(data.ensemble);

  // Model results
  const colors = {
    'Linear Regression': '#38bdf8',
    'ANN': '#a78bfa',
    'RNN/LSTM': '#34d399',
    'Backpropagation': '#f59e0b'
  };
  const container = document.getElementById('modelResults');
  container.innerHTML = '';
  for (const [name, val] of Object.entries(data.predictions)) {
    const isBest = name === data.best_model;
    const div = document.createElement('div');
    div.className = 'model-result-item';
    div.innerHTML = `
      <span class="mr-name" style="color:${colors[name]}">${name}</span>
      <div style="display:flex;align-items:center;gap:8px">
        ${isBest ? '<span class="mr-badge" style="background:rgba(52,211,153,0.15);color:#34d399">★ Terbaik</span>' : ''}
        <span class="mr-val">${fmt(val)}</span>
      </div>`;
    container.appendChild(div);
  }

  // Cluster
  const c = data.cluster;
  document.getElementById('clusterBody').innerHTML = `
    <div class="cb-stat"><span class="cb-val">${c.id}</span><span class="cb-key">Cluster ID</span></div>
    <div class="cb-stat"><span class="cb-val">$${c.avg_charges.toLocaleString()}</span><span class="cb-key">Avg Cluster</span></div>
    <div class="cb-stat"><span class="cb-val">${c.smoker_pct}%</span><span class="cb-key">Perokok</span></div>
    <div class="cb-stat"><span class="cb-val">${c.count}</span><span class="cb-key">Anggota</span></div>`;

  // Chart
  if (predChart) predChart.destroy();
  const ctx = document.getElementById('predictionChart').getContext('2d');
  const labels = Object.keys(data.predictions);
  const values = Object.values(data.predictions);
  predChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['LR', 'ANN', 'RNN', 'BP'],
      datasets: [{
        label: 'Prediksi (USD)',
        data: values,
        backgroundColor: ['rgba(56,189,248,0.7)', 'rgba(167,139,250,0.7)', 'rgba(52,211,153,0.7)', 'rgba(245,158,11,0.7)'],
        borderColor:     ['#38bdf8', '#a78bfa', '#34d399', '#f59e0b'],
        borderWidth: 2,
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (c) => ' $' + c.raw.toLocaleString('en-US', {minimumFractionDigits:2}) } }
      },
      scales: {
        y: {
          beginAtZero: false,
          ticks: { color: '#94a3b8', callback: (v) => '$' + v.toLocaleString() },
          grid: { color: 'rgba(148,163,184,0.1)' }
        },
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } }
      }
    }
  });
}
