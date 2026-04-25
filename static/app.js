'use strict';

// ── Config ───────────────────────────────────────────────────
const POLL_MS         = 100;    // ms between detection requests
const BAD_THRESHOLD   = 30;      // consecutive bad frames before alarm fires (~3s)
const COOLDOWN_MS     = 2000;   // ms of cooldown after dismissing alarm

// ── DOM refs ─────────────────────────────────────────────────
const video         = document.getElementById('webcam');
const canvas        = document.getElementById('overlayCanvas');
const alarmOverlay  = document.getElementById('alarmOverlay');
const dismissBtn    = document.getElementById('dismissBtn');
const pauseBtn      = document.getElementById('pauseBtn');
const cameraBtn     = document.getElementById('cameraBtn');
const sirenAudio    = document.getElementById('sirenAudio');
const camDot        = document.getElementById('camDot');
const camStatusText = document.getElementById('camStatusText');
const statusCard    = document.getElementById('statusCard');
const statusIcon    = document.getElementById('statusIcon');
const statusTitle   = document.getElementById('statusTitle');
const statusDesc    = document.getElementById('statusDesc');
const alarmCount    = document.getElementById('alarmCount');

// ── State ────────────────────────────────────────────────────
let isPaused       = false;
let alarmActive    = false;
let isCooldown     = false;
let consecutiveBad = 0;
let totalAlarms    = 0;
let cameraSource   = 'internal';

// ── Camera init ──────────────────────────────────────────────
async function initCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    });
    video.srcObject = stream;
    await new Promise((resolve) => { video.onloadedmetadata = resolve; });
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;
    setCamStatus(true);
    setStatus('Focused', 'Monitoring your focus…', 'good', '👁️');
    startPolling();
  } catch (err) {
    setCamStatus(false);
    setStatus('Camera Error', err.message, '', '❌');
    console.error('Camera init error:', err);
  }
}

// ── Status helpers ───────────────────────────────────────────
function setCamStatus(connected) {
  camDot.className       = 'cam-dot ' + (connected ? 'on' : 'off');
  camStatusText.textContent = connected ? 'Connected' : 'Disconnected';
}

function setStatus(title, desc, cardClass, icon) {
  statusTitle.textContent = title;
  statusDesc.textContent  = desc;
  statusIcon.textContent  = icon;
  statusCard.className    = 'status-card ' + (cardClass || '');
}

// ── Detection polling loop ───────────────────────────────────
function startPolling() {
  setInterval(runDetection, POLL_MS);
}

async function runDetection() {
  if (isPaused || alarmActive || isCooldown || video.readyState < 2) return;

  // Capture current frame to an off-screen canvas
  const off = Object.assign(document.createElement('canvas'), {
    width: video.videoWidth, height: video.videoHeight,
  });
  off.getContext('2d').drawImage(video, 0, 0);
  const base64 = off.toDataURL('image/jpeg', 0.7);

  try {
    const res  = await fetch('/api/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: base64 }),
    });
    const data = await res.json();
    // Draw bounding boxes on the transparent canvas overlay (no background drawn,
    // so the live video feed always shows through underneath).
    if (data.draw_data) drawBoxes(data.draw_data);

    if (data.is_distracted) {
      consecutiveBad++;
      setStatus(
        `Distracted (${consecutiveBad}/${BAD_THRESHOLD})`,
        '',
        'bad',
        '⚠️',
      );
      if (consecutiveBad >= BAD_THRESHOLD) {
        showAlarm();
      }
    } else {
      consecutiveBad = 0;
      setStatus('Focused', 'Keep it up!', 'good', '✅');
      if (data.draw_data) drawBoxes(data.draw_data);
    }
  } catch (err) {
    console.error('Detection request failed:', err);
  }
}

// ── Alarm ────────────────────────────────────────────────────
function showAlarm() {
  alarmActive = true;
  alarmOverlay.classList.remove('hidden');
  sirenAudio.currentTime = 0;
  sirenAudio.play().catch(() => {
    // Browser may block autoplay until user interaction — that's fine;
    // the visual alarm still shows.
  });
  setStatus('Alarm!', 'Put your phone down.', 'bad', '🚨');
  totalAlarms++;
  alarmCount.textContent = totalAlarms;
}

function dismissAlarm() {
  alarmActive = false;
  alarmOverlay.classList.add('hidden');
  sirenAudio.pause();
  sirenAudio.currentTime = 0;
  consecutiveBad = 0;
  startCooldown();
}

function startCooldown() {
  isCooldown = true;
  let remaining = Math.ceil(COOLDOWN_MS / 1000);
  setStatus(`Cooldown (${remaining}s)`, '', 'paused', '⏳');

  const tick = setInterval(() => {
    remaining--;
    if (remaining <= 0) {
      clearInterval(tick);
      isCooldown = false;
      setStatus('Focused', 'Monitoring your focus…', 'good', '👁️');
    } else {
      setStatus(`Cooldown (${remaining}s)`, '', 'paused', '⏳');
    }
  }, 1000);
}

function drawArrow(ctx, fromX, fromY, toX, toY, colour) {
  const dx = toX - fromX;
  const dy = toY - fromY;
  const len = Math.hypot(dx, dy);
  if (len < 4) return;
  const angle   = Math.atan2(dy, dx);
  const headLen = Math.min(14, len * 0.45);

  ctx.strokeStyle = colour;
  ctx.fillStyle   = colour;
  ctx.lineWidth   = 2.5;
  ctx.beginPath();
  ctx.moveTo(fromX, fromY);
  ctx.lineTo(toX, toY);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(toX, toY);
  ctx.lineTo(toX - headLen * Math.cos(angle - Math.PI / 6), toY - headLen * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(toX - headLen * Math.cos(angle + Math.PI / 6), toY - headLen * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
}

function drawBoxes(dd) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!dd.boxes || dd.boxes.length === 0) return;

  const colour = dd.distracted ? '#dc0000' : '#00dc44';
  const scaleX = canvas.width  / dd.fw;
  const scaleY = canvas.height / dd.fh;
  // Mirror X to match the CSS-mirrored video (transform: scaleX(-1))
  const mx = (x) => (dd.fw - x) * scaleX;

  ctx.strokeStyle = colour;
  ctx.lineWidth   = 2;

  let faceBox = null;
  for (const b of dd.boxes) {
    if (b.t === 'face' || b.t === 'eye') {
      ctx.lineWidth = b.t === 'face' ? 2 : 1;
      const x = mx(b.x2);           // mirrored: x2 becomes left edge
      const y = b.y1 * scaleY;
      const w = (b.x2 - b.x1) * scaleX;
      const h = (b.y2 - b.y1) * scaleY;
      ctx.strokeRect(x, y, w, h);
      if (b.t === 'face') faceBox = { x, y, w, h };
    } else if (b.t === 'iris') {
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(mx(b.cx), b.cy * scaleY, b.r * scaleX, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // Gaze arrows above each eye — yellow when notable, red when alarming
  if (dd.gaze && dd.gaze.left_anchor && dd.gaze.right_anchor) {
    const { x: gx, y: gy, left_anchor: la, right_anchor: ra } = dd.gaze;
    const mag = Math.hypot(gx, gy);
    if (mag > 0.10) {
      const arrowLen    = Math.min(faceBox ? faceBox.w * 0.25 : 40, 40) * Math.min(mag / 0.28, 1.0);
      const arrowColour = mag > 0.28 ? '#dc0000' : '#ffcc00';
      const offset      = 10;   // px above the eye top
      for (const anchor of [la, ra]) {
        const originX = mx(anchor.x);
        const originY = anchor.y * scaleY - offset;
        // Mirror gaze X to match flipped video
        drawArrow(ctx, originX, originY,
          originX + (-gx / mag) * arrowLen,
          originY + (gy  / mag) * arrowLen,
          arrowColour);
      }
    }
  }
}

// ── Pause toggle ─────────────────────────────────────────────
async function togglePause() {
  try {
    const res  = await fetch('/api/pause', { method: 'POST' });
    const data = await res.json();
    isPaused = data.paused;

    if (isPaused) {
      pauseBtn.textContent = 'Resume Studying';
      pauseBtn.classList.add('is-paused');
      setStatus('Paused', 'Detection paused. Click Resume when ready.', 'paused', '⏸️');
    } else {
      pauseBtn.textContent = 'Pause Studying';
      pauseBtn.classList.remove('is-paused');
      consecutiveBad = 0;
      setStatus('Focused', 'Monitoring your focus…', 'good', '👁️');
    }
  } catch (err) {
    console.error('Pause toggle failed:', err);
  }
}

// ── Camera source toggle (RPi stubbed) ───────────────────────
function toggleCamera() {
  cameraSource = cameraSource === 'internal' ? 'rpi' : 'internal';
  cameraBtn.textContent = cameraSource === 'internal' ? 'Internal Camera' : 'Raspberry Pi Camera';
  // TODO: switch camera stream when RPi support is implemented
}

// ── Event listeners ──────────────────────────────────────────
dismissBtn.addEventListener('click', dismissAlarm);
pauseBtn.addEventListener('click', togglePause);
cameraBtn.addEventListener('click', toggleCamera);

// ── Boot ─────────────────────────────────────────────────────
initCamera();
