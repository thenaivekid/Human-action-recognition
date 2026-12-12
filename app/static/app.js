const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const resetBtn = document.getElementById('resetBtn');
const intervalSel = document.getElementById('interval');

const labelEl = document.getElementById('label');
const scoreEl = document.getElementById('score');
const topActionEl = document.getElementById('topAction');
const confidenceFill = document.getElementById('confidenceFill');
const confidencePct = document.getElementById('confidencePct');
const topList = document.getElementById('topList');

const statusPill = document.getElementById('statusPill');
const statusText = document.getElementById('statusText');
const metaModel = document.getElementById('metaModel');
const metaDevice = document.getElementById('metaDevice');
const metaBuffer = document.getElementById('metaBuffer');
const bufferFill = document.getElementById('bufferFill');
const hint = document.getElementById('hint');
const placeholder = document.getElementById('placeholder');
const liveBadge = document.getElementById('liveBadge');

let stream = null;
let timer = null;
let inFlight = false;

function setStatus(text, kind) {
  statusText.textContent = text;
  statusPill.className = 'status-pill' + (kind ? ' ' + kind : '');
}

function prettyLabel(label) {
  if (!label) return '—';
  return label.replace(/_/g, ' ').trim();
}

function renderTop(items) {
  topList.innerHTML = '';
  if (!items || items.length === 0) {
    const li = document.createElement('li');
    li.className = 'empty-state';
    li.innerHTML = '<span class="empty-dot"></span><span>No predictions yet. Start the camera to begin.</span>';
    topList.appendChild(li);
    return;
  }
  for (const item of items) {
    const li = document.createElement('li');
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = prettyLabel(item.label);

    const pct = document.createElement('span');
    pct.className = 'pct';
    const p = item.score * 100;
    pct.textContent = p.toFixed(1) + '%';

    const bar = document.createElement('div');
    bar.className = 'bar';
    const fill = document.createElement('span');
    fill.style.width = Math.max(p > 0 ? 2 : 0, p).toFixed(1) + '%';
    bar.appendChild(fill);

    li.appendChild(name);
    li.appendChild(pct);
    li.appendChild(bar);
    topList.appendChild(li);
  }
}

function updateBuffer(buffer, needed) {
  const b = Number(buffer || 0);
  const n = Number(needed || 16);
  metaBuffer.textContent = `${b} / ${n}`;
  const pct = Math.max(0, Math.min(100, (b / n) * 100));
  bufferFill.style.width = pct.toFixed(0) + '%';
}

async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error('health check failed');
    const data = await res.json();
    metaModel.textContent = data.model || metaModel.textContent;
    metaDevice.textContent = data.device || '—';
    setStatus('Ready', 'ok');
    hint.textContent = 'Camera is off. Click "Start camera" when you’re ready.';
    return true;
  } catch (e) {
    setStatus('Offline', 'err');
    hint.textContent = 'Can’t connect to the server. Start it with: uv run uvicorn app.main:app --reload';
    return false;
  }
}

async function sendFrame() {
  if (!stream || inFlight) return;
  if (video.readyState < 2) return;
  inFlight = true;
  try {
    const w = canvas.width;
    const h = canvas.height;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return;

    // Cover-fit crop to preserve aspect ratio.
    const scale = Math.max(w / vw, h / vh);
    const sw = w / scale;
    const sh = h / scale;
    const sx = (vw - sw) / 2;
    const sy = (vh - sh) / 2;
    ctx.drawImage(video, sx, sy, sw, sh, 0, 0, w, h);

    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.82));
    if (!blob) return;

    const form = new FormData();
    form.append('frame', blob, 'frame.jpg');
    const res = await fetch('/api/predict?top_k=5', { method: 'POST', body: form });
    if (!res.ok) {
      const t = await res.text();
      throw new Error(t || 'Prediction request failed');
    }
    const data = await res.json();

    updateBuffer(data.buffer, data.needed);
    if (data.device) metaDevice.textContent = data.device;

    if (data.top) renderTop(data.top);

    if (data.label) {
      const name = prettyLabel(data.label);
      const conf = (data.score || 0) * 100;
      labelEl.textContent = name;
      topActionEl.textContent = name;
      confidenceFill.style.width = conf.toFixed(1) + '%';
      confidencePct.textContent = conf.toFixed(1) + '%';
      scoreEl.textContent = conf.toFixed(1) + '% confidence' + (data.ready ? '' : ' · warming up');
    } else {
      scoreEl.textContent = data.reason || 'Waiting for frames…';
    }

    setStatus('Live', 'live');
  } catch (e) {
    console.error(e);
    setStatus('Connection issue', 'err');
    scoreEl.textContent = 'Could not get a prediction. Check the server.';
  } finally {
    inFlight = false;
  }
}

async function start() {
  try {
    setStatus('Starting camera…', '');
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false
    });
    video.srcObject = stream;
    await video.play().catch(() => {});

    placeholder.classList.add('hidden');
    liveBadge.classList.add('show');
    startBtn.disabled = true;
    stopBtn.disabled = false;
    labelEl.textContent = 'Detecting action…';
    scoreEl.textContent = 'Collecting frames';
    hint.textContent = 'Camera is on. Move naturally — predictions update in real time.';
    setStatus('Live', 'live');
    schedule();
  } catch (e) {
    console.error(e);
    setStatus('Camera unavailable', 'err');
    hint.textContent = 'Camera access was blocked or not available. Allow camera permission and try again.';
  }
}

function schedule() {
  clearInterval(timer);
  const ms = parseInt(intervalSel.value, 10) || 800;
  timer = setInterval(sendFrame, ms);
  // Send one frame quickly so the UI responds.
  sendFrame();
}

function stop() {
  clearInterval(timer);
  timer = null;
  inFlight = false;
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  video.srcObject = null;
  placeholder.classList.remove('hidden');
  liveBadge.classList.remove('show');
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatus('Ready', 'ok');
  labelEl.textContent = 'Camera is off';
  scoreEl.textContent = '—';
  hint.textContent = 'Camera is off. Click "Start camera" when you’re ready.';
}

async function resetBuffer() {
  try {
    await fetch('/api/reset', { method: 'POST' });
  } catch (e) {
    // ignore network blip; still reset UI
  }
  updateBuffer(0, 16);
  topActionEl.textContent = '—';
  confidenceFill.style.width = '0%';
  confidencePct.textContent = '0%';
  labelEl.textContent = stream ? 'Detecting action…' : 'Camera is off';
  scoreEl.textContent = stream ? 'Buffer cleared' : '—';
  renderTop([]);
}

startBtn.addEventListener('click', start);
stopBtn.addEventListener('click', stop);
resetBtn.addEventListener('click', resetBuffer);
intervalSel.addEventListener('change', () => { if (timer) schedule(); });
window.addEventListener('beforeunload', stop);

// Initial UI state
renderTop([]);
updateBuffer(0, 16);
checkHealth();
