/**
 * Charts Module — Chart.js integration cho Safety Score Timeline
 * Dùng trong monitor.html
 */

// ── Timeline Chart Instance ─────────────────────
let timelineChart = null;
const MAX_TIMELINE_POINTS = 120; // ~2 phút ở 1 sample/s

const RISK_COLORS = {
    0: { border: '#22c55e', bg: 'rgba(34,197,94,0.15)' },
    1: { border: '#eab308', bg: 'rgba(234,179,8,0.15)' },
    2: { border: '#f59e0b', bg: 'rgba(245,158,11,0.15)' },
    3: { border: '#f97316', bg: 'rgba(249,115,22,0.15)' },
    4: { border: '#ef4444', bg: 'rgba(239,68,68,0.15)' },
};

/**
 * Initialize the timeline chart
 */
function initTimelineChart() {
    const ctx = document.getElementById('timelineChart');
    if (!ctx) return;

    // Gradient fill
    const gradient = ctx.getContext('2d').createLinearGradient(0, 0, 0, 180);
    gradient.addColorStop(0, 'rgba(59, 130, 246, 0.25)');
    gradient.addColorStop(1, 'rgba(59, 130, 246, 0.01)');

    timelineChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Risk Level',
                    data: [],
                    borderColor: '#3b82f6',
                    backgroundColor: gradient,
                    fill: true,
                    tension: 0.35,
                    pointRadius: 0,
                    pointHoverRadius: 4,
                    borderWidth: 2,
                    segment: {
                        borderColor: function(ctx) {
                            const val = ctx.p1.parsed.y;
                            return (RISK_COLORS[Math.round(val)] || RISK_COLORS[0]).border;
                        }
                    }
                },
                {
                    label: 'Severity',
                    data: [],
                    borderColor: 'rgba(139, 92, 246, 0.5)',
                    backgroundColor: 'transparent',
                    fill: false,
                    tension: 0.35,
                    pointRadius: 0,
                    borderWidth: 1,
                    borderDash: [4, 4],
                    yAxisID: 'y1',
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                mode: 'index',
                intersect: false,
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#f1f5f9',
                    bodyColor: '#94a3b8',
                    borderColor: 'rgba(59, 130, 246, 0.3)',
                    borderWidth: 1,
                    cornerRadius: 8,
                    padding: 10,
                    titleFont: { family: "'Inter', sans-serif", weight: '600' },
                    bodyFont: { family: "'JetBrains Mono', monospace", size: 12 },
                }
            },
            scales: {
                x: {
                    display: true,
                    grid: { display: false },
                    ticks: {
                        color: '#64748b',
                        font: { family: "'JetBrains Mono', monospace", size: 10 },
                        maxTicksLimit: 8,
                        maxRotation: 0,
                    }
                },
                y: {
                    min: 0,
                    max: 4,
                    grid: {
                        color: 'rgba(148, 163, 184, 0.06)',
                    },
                    ticks: {
                        color: '#64748b',
                        font: { size: 11 },
                        stepSize: 1,
                        callback: function(value) {
                            const labels = { 0: 'Safe', 1: 'Vis', 2: 'Hold', 3: 'Call', 4: 'Text' };
                            return labels[value] || value;
                        }
                    }
                },
                y1: {
                    display: false,
                    min: 0,
                    max: 1,
                    position: 'right',
                }
            },
            animation: {
                duration: 300,
            }
        }
    });
}

/**
 * Add a data point to the timeline chart
 */
function addTimelinePoint(riskLevel, severity, timestamp) {
    if (!timelineChart) return;

    // Format timestamp label
    let label = '';
    if (timestamp) {
        try {
            const t = new Date(timestamp);
            label = t.toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        } catch {
            label = timestamp;
        }
    } else {
        label = new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    }

    timelineChart.data.labels.push(label);
    timelineChart.data.datasets[0].data.push(riskLevel);
    timelineChart.data.datasets[1].data.push(severity);

    // Trim old data
    if (timelineChart.data.labels.length > MAX_TIMELINE_POINTS) {
        timelineChart.data.labels.shift();
        timelineChart.data.datasets[0].data.shift();
        timelineChart.data.datasets[1].data.shift();
    }

    timelineChart.update('none'); // no animation for real-time smoothness
}

/**
 * Reset the timeline chart
 */
function resetTimelineChart() {
    if (!timelineChart) return;
    timelineChart.data.labels = [];
    timelineChart.data.datasets[0].data = [];
    timelineChart.data.datasets[1].data = [];
    timelineChart.update();
}
