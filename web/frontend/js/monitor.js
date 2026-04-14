/**
 * Monitor Module — WebSocket connection + UI update logic
 * Main controller for the monitor page
 */

// ── State ────────────────────────────────────────
let ws = null;
let isMonitoring = false;
let sessionStartTime = null;
let durationTimer = null;
let frameCount = 0;
let violationCount = 0;
let riskSum = 0;
let maxRisk = 0;
let alertHistory = [];
const MAX_ALERT_HISTORY = 10;

// Gauge constants
const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 70; // r=70

// Risk color map
const RISK_STYLES = {
    0: { color: 'var(--risk-safe)',     label: 'SAFE',      badge: 'badge-safe',     dotClass: 'on' },
    1: { color: 'var(--risk-low)',      label: 'VISIBLE',   badge: 'badge-low',      dotClass: 'on' },
    2: { color: 'var(--risk-medium)',   label: 'HOLDING',   badge: 'badge-medium',   dotClass: 'warn' },
    3: { color: 'var(--risk-high)',     label: 'DANGER',    badge: 'badge-high',     dotClass: 'warn' },
    4: { color: 'var(--risk-critical)', label: 'CRITICAL',  badge: 'badge-critical', dotClass: 'warn' },
};

// ── Initialize ───────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initTimelineChart();
    checkActiveSession();
});

/**
 * Check if there's already an active session
 */
async function checkActiveSession() {
    try {
        const res = await fetch('/api/session/current');
        const data = await res.json();
        if (data.status === 'active') {
            // Reconnect to running session
            isMonitoring = true;
            showMonitoringUI();
            connectWebSocket();
        }
    } catch (e) {
        console.error('Failed to check session:', e);
    }
}

// ── Session Control ──────────────────────────────
async function startSession() {
    if (isMonitoring) return;

    const btn = document.getElementById('startBtnMain');
    if (btn) {
        btn.disabled = true;
        btn.textContent = '⏳ Đang khởi động AI...';
    }

    try {
        const res = await fetch('/api/session/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({})  // use backend settings
        });

        if (!res.ok) {
            const err = await res.json();
            alert(`Lỗi: ${err.detail || 'Không thể bắt đầu'}`);
            if (btn) {
                btn.disabled = false;
                btn.textContent = '▶ Bắt Đầu Giám Sát';
            }
            return;
        }

        const data = await res.json();
        console.log('[Monitor] Session started:', data);

        isMonitoring = true;
        frameCount = 0;
        violationCount = 0;
        riskSum = 0;
        maxRisk = 0;
        alertHistory = [];
        sessionStartTime = Date.now();

        showMonitoringUI();
        resetTimelineChart();
        connectWebSocket();
        startDurationTimer();

    } catch (err) {
        console.error('[Monitor] Start failed:', err);
        alert('Không thể kết nối đến server. Kiểm tra backend đang chạy.');
        if (btn) {
            btn.disabled = false;
            btn.textContent = '▶ Bắt Đầu Giám Sát';
        }
    }
}

async function stopSession() {
    if (!isMonitoring) return;

    try {
        const res = await fetch('/api/session/stop', { method: 'POST' });
        const data = await res.json();
        console.log('[Monitor] Session stopped:', data);
    } catch (err) {
        console.error('[Monitor] Stop failed:', err);
    }

    isMonitoring = false;
    disconnectWebSocket();
    stopDurationTimer();
    showIdleUI();
    clearAlerts();
}

// ── WebSocket ────────────────────────────────────
function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/monitor`;

    console.log('[WS] Connecting:', wsUrl);
    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        console.log('[WS] Connected');
        updateSystemStatus('active', 'Đang giám sát');
    };

    ws.onmessage = (event) => {
        try {
            const msg = JSON.parse(event.data);
            if (msg.type === 'frame_result') {
                handleFrameResult(msg.data);
            }
        } catch (e) {
            console.error('[WS] Parse error:', e);
        }
    };

    ws.onclose = () => {
        console.log('[WS] Disconnected');
        if (isMonitoring) {
            updateSystemStatus('', 'Mất kết nối — đang thử lại...');
            setTimeout(connectWebSocket, 2000);
        } else {
            updateSystemStatus('', 'Đã ngắt kết nối');
        }
    };

    ws.onerror = (e) => {
        console.error('[WS] Error:', e);
    };

    // Ping keepalive
    setInterval(() => {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'ping' }));
        }
    }, 30000);
}

function disconnectWebSocket() {
    if (ws) {
        ws.close();
        ws = null;
    }
}

// ── Handle Frame Result ──────────────────────────
function handleFrameResult(data) {
    frameCount++;

    // 1. Update video feed
    updateVideoFeed(data.frame_base64);

    // 2. Update risk gauge
    updateRiskGauge(data.risk_level, data.risk_label, data.severity);

    // 3. Update status table
    updateStatusTable(data);

    // 4. Update timeline chart (sample every ~1s = every ~30 frames)
    if (frameCount % 10 === 0) {
        addTimelinePoint(data.risk_level, data.severity, data.timestamp);
    }

    // 5. Update session stats
    riskSum += data.risk_level;
    if (data.risk_level > maxRisk) maxRisk = data.risk_level;
    updateSessionStats(data);

    // 6. Handle alerts
    if (data.should_alert) {
        triggerAlert(data.alert_message, data.risk_level);
        addAlertToHistory(data);
    }
}

// ── UI Updates ───────────────────────────────────
function updateVideoFeed(frameBase64) {
    const img = document.getElementById('videoFeed');
    if (img && frameBase64) {
        img.src = frameBase64;
        img.classList.remove('hidden');
    }
}

function updateRiskGauge(level, label, severity) {
    const style = RISK_STYLES[level] || RISK_STYLES[0];

    // Level number
    const levelNum = document.getElementById('riskLevelNum');
    if (levelNum) {
        levelNum.textContent = level;
        levelNum.style.color = style.color;
    }

    // Label
    const levelLabel = document.getElementById('riskLevelLabel');
    if (levelLabel) {
        levelLabel.textContent = label;
        levelLabel.style.color = style.color;
    }

    // Gauge circle fill
    const gaugeCircle = document.getElementById('gaugeCircle');
    if (gaugeCircle) {
        const percent = level / 4;
        const offset = GAUGE_CIRCUMFERENCE * (1 - percent);
        gaugeCircle.style.strokeDashoffset = offset;
        gaugeCircle.style.stroke = style.color;
    }

    // Badge
    const riskBadge = document.getElementById('riskBadge');
    if (riskBadge) {
        riskBadge.textContent = style.label;
        riskBadge.className = `badge ${style.badge}`;
    }

    // Severity bar
    const severityFill = document.getElementById('severityFill');
    const severityValue = document.getElementById('severityValue');
    if (severityFill) {
        severityFill.style.width = `${severity * 100}%`;
        severityFill.style.background = style.color;
    }
    if (severityValue) {
        severityValue.textContent = `${(severity * 100).toFixed(0)}%`;
    }
}

function updateStatusTable(data) {
    // Phone detected
    const phoneDetDot = document.getElementById('phoneDetectedDot');
    const phoneDetText = document.getElementById('phoneDetectedText');
    if (phoneDetDot && phoneDetText) {
        phoneDetDot.className = `status-indicator ${data.phone_detected ? 'warn' : 'off'}`;
        phoneDetText.textContent = data.phone_detected ? 'Yes' : 'No';
    }

    // Phone held
    const phoneHeldDot = document.getElementById('phoneHeldDot');
    const phoneHeldText = document.getElementById('phoneHeldText');
    if (phoneHeldDot && phoneHeldText) {
        phoneHeldDot.className = `status-indicator ${data.phone_held ? 'warn' : 'off'}`;
        phoneHeldText.textContent = data.phone_held ? 'Yes' : 'No';
    }

    // Duration
    const durText = document.getElementById('durationText');
    if (durText) {
        durText.textContent = `${data.duration_seconds.toFixed(1)}s`;
        if (data.duration_seconds > 5) {
            durText.style.color = 'var(--risk-critical)';
        } else if (data.duration_seconds > 3) {
            durText.style.color = 'var(--risk-high)';
        } else {
            durText.style.color = '';
        }
    }
}

function updateSessionStats(data) {
    const el = (id) => document.getElementById(id);

    if (el('totalFrames')) el('totalFrames').textContent = frameCount;
    if (el('totalViolations')) el('totalViolations').textContent = violationCount;
    if (el('avgRisk')) el('avgRisk').textContent = (riskSum / frameCount).toFixed(2);
    if (el('maxRisk')) el('maxRisk').textContent = maxRisk;
    if (el('currentFps')) el('currentFps').textContent = data.fps;
    if (el('overlayFps')) el('overlayFps').textContent = `${data.fps} FPS`;
}

function addAlertToHistory(data) {
    violationCount++;

    const time = data.timestamp
        ? new Date(data.timestamp).toLocaleTimeString('vi-VN', {hour:'2-digit',minute:'2-digit',second:'2-digit'})
        : new Date().toLocaleTimeString('vi-VN', {hour:'2-digit',minute:'2-digit',second:'2-digit'});

    const style = RISK_STYLES[data.risk_level] || RISK_STYLES[3];

    alertHistory.unshift({
        time,
        message: data.alert_message,
        riskLevel: data.risk_level,
        label: data.risk_label,
    });

    if (alertHistory.length > MAX_ALERT_HISTORY) {
        alertHistory.pop();
    }

    // Render alert list
    const list = document.getElementById('alertList');
    if (list) {
        list.innerHTML = alertHistory.map(a => `
            <li class="alert-item">
                <span class="alert-item__time">${a.time}</span>
                <span class="badge ${RISK_STYLES[a.riskLevel].badge}">${a.label}</span>
                <span class="alert-item__msg">${a.message}</span>
            </li>
        `).join('');
    }

    // Update badge count
    const badge = document.getElementById('alertCountBadge');
    if (badge) {
        badge.textContent = violationCount;
        badge.classList.remove('hidden');
    }

    // Update violations count
    const el = document.getElementById('totalViolations');
    if (el) el.textContent = violationCount;
}

// ── UI State Management ──────────────────────────
function showMonitoringUI() {
    const placeholder = document.getElementById('videoPlaceholder');
    const overlay = document.getElementById('videoOverlay');
    const controls = document.getElementById('videoControls');

    if (placeholder) placeholder.classList.add('hidden');
    if (overlay) overlay.classList.remove('hidden');
    if (controls) controls.classList.remove('hidden');
}

function showIdleUI() {
    const placeholder = document.getElementById('videoPlaceholder');
    const overlay = document.getElementById('videoOverlay');
    const controls = document.getElementById('videoControls');
    const img = document.getElementById('videoFeed');
    const btn = document.getElementById('startBtnMain');

    if (placeholder) placeholder.classList.remove('hidden');
    if (overlay) overlay.classList.add('hidden');
    if (controls) controls.classList.add('hidden');
    if (img) img.classList.add('hidden');
    if (btn) {
        btn.disabled = false;
        btn.textContent = '▶ Bắt Đầu Giám Sát';
    }

    // Reset gauge
    updateRiskGauge(0, 'safe', 0);
    updateSystemStatus('', 'Hệ thống sẵn sàng');
}

function updateSystemStatus(state, text) {
    const dot = document.getElementById('systemStatus');
    const label = document.getElementById('systemStatusText');

    if (dot) {
        dot.className = `status-dot ${state}`;
    }
    if (label) {
        label.textContent = text;
    }
}

// ── Duration Timer ───────────────────────────────
function startDurationTimer() {
    sessionStartTime = Date.now();
    durationTimer = setInterval(() => {
        const elapsed = Math.floor((Date.now() - sessionStartTime) / 1000);
        const h = String(Math.floor(elapsed / 3600)).padStart(2, '0');
        const m = String(Math.floor((elapsed % 3600) / 60)).padStart(2, '0');
        const s = String(elapsed % 60).padStart(2, '0');

        const el = document.getElementById('sessionDuration');
        if (el) el.textContent = `${h}:${m}:${s}`;
    }, 1000);
}

function stopDurationTimer() {
    if (durationTimer) {
        clearInterval(durationTimer);
        durationTimer = null;
    }
}
