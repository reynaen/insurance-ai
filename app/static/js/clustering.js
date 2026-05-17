// clustering.js
document.addEventListener('DOMContentLoaded', () => {
  const palette = ['#38bdf8', '#a78bfa', '#34d399', '#f59e0b', '#f87171'];

  // Donut chart — cluster size distribution
  const donutCtx = document.getElementById('clusterDonut').getContext('2d');
  new Chart(donutCtx, {
    type: 'doughnut',
    data: {
      labels: CLUSTER_DATA.map(c => `Cluster ${c.cluster}`),
      datasets: [{
        data: CLUSTER_DATA.map(c => c.count),
        backgroundColor: palette.map(c => c + 'cc'),
        borderColor: palette,
        borderWidth: 2,
        hoverOffset: 8
      }]
    },
    options: {
      responsive: true,
      cutout: '65%',
      plugins: {
        legend: {
          position: 'bottom',
          labels: { color: '#94a3b8', padding: 16, usePointStyle: true }
        },
        tooltip: {
          callbacks: {
            label: ctx => ` ${ctx.label}: ${ctx.raw} data (${((ctx.raw / CLUSTER_DATA.reduce((a,c)=>a+c.count,0))*100).toFixed(1)}%)`
          }
        }
      }
    }
  });

  // Bar chart — cluster avg charges comparison
  const barCtx = document.getElementById('clusterBarChart').getContext('2d');
  new Chart(barCtx, {
    type: 'bar',
    data: {
      labels: CLUSTER_DATA.map(c => `Cluster ${c.cluster}`),
      datasets: [
        {
          label: 'Avg Charges (USD)',
          data: CLUSTER_DATA.map(c => c.avg_charges),
          backgroundColor: palette.map(c => c + 'bb'),
          borderColor: palette,
          borderWidth: 2,
          borderRadius: 6,
          yAxisID: 'y'
        },
        {
          label: '% Perokok',
          data: CLUSTER_DATA.map(c => c.smoker_pct),
          backgroundColor: 'rgba(248,113,113,0.3)',
          borderColor: '#f87171',
          borderWidth: 2,
          borderRadius: 6,
          type: 'line',
          yAxisID: 'y2',
          tension: 0.4,
          pointRadius: 6,
          pointBackgroundColor: '#f87171'
        }
      ]
    },
    options: {
      responsive: true,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#94a3b8' } }
      },
      scales: {
        y: {
          type: 'linear',
          position: 'left',
          ticks: { color: '#94a3b8', callback: v => '$' + v.toLocaleString() },
          grid: { color: 'rgba(148,163,184,0.1)' },
          title: { display: true, text: 'Avg Charges (USD)', color: '#94a3b8' }
        },
        y2: {
          type: 'linear',
          position: 'right',
          min: 0, max: 100,
          ticks: { color: '#f87171', callback: v => v + '%' },
          grid: { display: false },
          title: { display: true, text: '% Perokok', color: '#f87171' }
        },
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } }
      }
    }
  });
});
