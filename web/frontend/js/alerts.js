/**
 * Alerts Module — Animation cảnh báo, âm thanh, banner
 * Dùng trong monitor.html
 */

// ── State ────────────────────────────────────────
let alertBannerTimeout = null;
let isAlertActive = false;
let alertSoundEnabled = true;

// Alert sound using Web Audio API (no external files needed)
let audioCtx = null;

function getAudioContext() {
    if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    return audioCtx;
}

/**
 * Play alert beep sound using Web Audio API
 * @param {number} riskLevel - 0 to 4
 */
function playAlertSound(riskLevel) {
    if (!alertSoundEnabled) return;

    try {
        const ctx = getAudioContext();
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();

        // Different tones for different risk levels
        const tones = {
            2: { freq: 440, duration: 0.15, repeat: 2 },   // holding - soft beep
            3: { freq: 660, duration: 0.2, repeat: 3 },     // calling - medium beep
            4: { freq: 880, duration: 0.25, repeat: 4 },    // texting - urgent beep
        };

        const tone = tones[riskLevel] || tones[3];

        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.type = 'sine';
        osc.frequency.value = tone.freq;

        // Envelope
        const now = ctx.currentTime;
        gain.gain.setValueAtTime(0, now);

        for (let i = 0; i < tone.repeat; i++) {
            const t = now + i * (tone.duration + 0.08);
            gain.gain.linearRampToValueAtTime(0.15, t + 0.02);
            gain.gain.linearRampToValueAtTime(0, t + tone.duration);
        }

        osc.start(now);
        osc.stop(now + tone.repeat * (tone.duration + 0.08) + 0.1);
    } catch (e) {
        console.warn('[Alert] Sound failed:', e);
    }
}

/**
 * Show the alert banner with slide-down animation
 * @param {string} message
 * @param {number} riskLevel
 */
function showAlertBanner(message, riskLevel) {
    const banner = document.getElementById('alertBanner');
    const text = document.getElementById('alertBannerText');
    if (!banner || !text) return;

    text.textContent = message;

    // Color based on risk
    if (riskLevel >= 4) {
        banner.style.background = 'linear-gradient(135deg, rgba(239,68,68,0.95), rgba(185,28,28,0.95))';
    } else if (riskLevel >= 3) {
        banner.style.background = 'linear-gradient(135deg, rgba(249,115,22,0.95), rgba(234,88,12,0.95))';
    } else {
        banner.style.background = 'linear-gradient(135deg, rgba(245,158,11,0.95), rgba(217,119,6,0.95))';
    }

    // Show with animation
    banner.classList.add('show');
    isAlertActive = true;

    // Auto-hide after 4 seconds
    if (alertBannerTimeout) clearTimeout(alertBannerTimeout);
    alertBannerTimeout = setTimeout(() => {
        hideAlertBanner();
    }, 4000);
}

/**
 * Hide the alert banner
 */
function hideAlertBanner() {
    const banner = document.getElementById('alertBanner');
    if (banner) {
        banner.classList.remove('show');
    }
    isAlertActive = false;
}

/**
 * Flash the video container border red
 * @param {boolean} active
 */
function setVideoAlertFlash(active) {
    const container = document.getElementById('videoContainer');
    if (!container) return;

    if (active) {
        container.classList.add('alert-flash');
    } else {
        container.classList.remove('alert-flash');
    }
}

/**
 * Pulse the risk gauge
 * @param {boolean} active
 */
function setGaugePulse(active) {
    const gauge = document.getElementById('riskGauge');
    if (!gauge) return;

    if (active) {
        gauge.classList.add('pulse');
    } else {
        gauge.classList.remove('pulse');
    }
}

/**
 * Full alert effect: banner + sound + flash + pulse
 * @param {string} message
 * @param {number} riskLevel
 */
function triggerAlert(message, riskLevel) {
    showAlertBanner(message, riskLevel);
    playAlertSound(riskLevel);
    setVideoAlertFlash(true);
    setGaugePulse(true);

    // Stop effects after 3 seconds
    setTimeout(() => {
        setVideoAlertFlash(false);
        setGaugePulse(false);
    }, 3000);
}

/**
 * Clear all alert effects
 */
function clearAlerts() {
    hideAlertBanner();
    setVideoAlertFlash(false);
    setGaugePulse(false);
}

/**
 * Toggle alert sound
 */
function toggleAlertSound() {
    alertSoundEnabled = !alertSoundEnabled;
    return alertSoundEnabled;
}
