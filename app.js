import FFT from 'fft.js';

// ─── DOM Elements ─────────────────────────────────────────────
const recordBtn         = document.getElementById('record-btn');
const playBtn           = document.getElementById('play-btn');
const statusText        = document.getElementById('status-text');
const timerText         = document.getElementById('timer-text');
const resultsPanel      = document.getElementById('results-panel');
const dominantFreqText  = document.getElementById('dominant-freq-text');
const liveVisualizerBox = document.getElementById('live-visualizer-box');
const spectrumBox       = document.getElementById('spectrum-box');
const liveCanvas        = document.getElementById('live-canvas');
const liveCtx           = liveCanvas.getContext('2d');
const spectrumCanvas    = document.getElementById('spectrum-canvas');
const spectrumCtx       = spectrumCanvas.getContext('2d');
const tooltip           = document.getElementById('tooltip');

// ─── Audio Variables ──────────────────────────────────────────
let audioContext  = null;
let stream        = null;
let mediaRecorder = null;
let audioChunks   = [];
let audioUrl      = null;
let audioElement  = new Audio();

// ─── Analyser & Data ──────────────────────────────────────────
let analyser   = null;
let sampleRate = 48000;
const FFT_SIZE = 8192; // Finer resolution for accurate spectrum up to 20 kHz
const TARGET_SAMPLE_RATE = 48000;
const maxRecordingDuration = 10000; // 10 seconds
const SPECTRUM_MAX_HZ = 20000;

// ─── App States ───────────────────────────────────────────────
let isRecording      = false;
let isPlaying        = false;
let recordingTimer   = null;
let animationFrameId = null;

// ─── Graph Configuration ──────────────────────────────────────
const margin      = { top: 20, right: 20, bottom: 40, left: 60 };
const graphWidth  = spectrumCanvas.width  - margin.left - margin.right;
const graphHeight = spectrumCanvas.height - margin.top  - margin.bottom;

const minDb   = -90;
const maxDb   = 0;
const minFreq = 20;
const maxFreq = SPECTRUM_MAX_HZ;
const logMin  = Math.log10(minFreq);
const logMax  = Math.log10(maxFreq);
const numBars = 200; // More bars for clearer high-frequency detail

let currentFFTBars = null;
let hoverX = null;

// ─── Hann Windowing ───────────────────────────────────────────
function createHannWindow(size) {
  const window = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    window[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (size - 1)));
  }
  return window;
}

// ─── Coordinate Conversion Helpers ─────────────────────────────
function dbToY(db) {
  const clampedDb = Math.max(minDb, Math.min(maxDb, db));
  const ratio = (clampedDb - minDb) / (maxDb - minDb);
  return margin.top + (1 - ratio) * graphHeight;
}

function freqToX(freq) {
  if (freq <= minFreq) return margin.left;
  if (freq >= maxFreq) return margin.left + graphWidth;
  const logF = Math.log10(freq);
  return margin.left + ((logF - logMin) / (logMax - logMin)) * graphWidth;
}

// ─── Map raw FFT Float32Array to Log-spaced bars ───────────────
function processToFFTBars(spectrum, analysisSampleRate) {
  const bars = [];
  const nyquist = analysisSampleRate / 2;
  const displayMax = Math.min(maxFreq, nyquist);

  for (let i = 0; i < numBars; i++) {
    const freqLow  = Math.pow(10, logMin + (i / numBars) * (logMax - logMin));
    const freqHigh = Math.pow(10, logMin + ((i + 1) / numBars) * (logMax - logMin));
    const freqMid  = Math.sqrt(freqLow * freqHigh);

    // Skip bars entirely above Nyquist
    if (freqLow >= displayMax) break;

    const binLow  = Math.max(0, Math.floor(freqLow  * spectrum.length / nyquist));
    const binHigh = Math.min(spectrum.length - 1, Math.ceil(Math.min(freqHigh, displayMax) * spectrum.length / nyquist));

    let sum = 0;
    let count = 0;
    for (let b = binLow; b <= binHigh; b++) {
      const val = spectrum[b];
      sum += Number.isFinite(val) ? val : minDb;
      count++;
    }
    const avgDb = count > 0 ? sum / count : minDb;

    bars.push({
      db:     Math.max(minDb, Math.min(maxDb, avgDb)),
      freq:   freqMid,
      xLeft:  freqToX(freqLow),
      xRight: freqToX(Math.min(freqHigh, displayMax))
    });
  }

  return bars;
}

// ─── Grid Drawing ──────────────────────────────────────────────
function drawGrid(ctx) {
  ctx.fillStyle = '#020617';
  ctx.fillRect(0, 0, spectrumCanvas.width, spectrumCanvas.height);

  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.strokeRect(margin.left, margin.top, graphWidth, graphHeight);

  const dbs = [0, -10, -20, -30, -40, -50, -60, -70, -80, -90];
  ctx.fillStyle = '#64748b';
  ctx.font = '10px monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  dbs.forEach(db => {
    const y = dbToY(db);
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.5)';
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(margin.left + graphWidth, y);
    ctx.stroke();
    ctx.fillText(db + ' dB', margin.left - 8, y);
  });

  const freqMarkers = [
    { f: 20,    label: '20' },
    { f: 50,    label: '50' },
    { f: 100,   label: '100' },
    { f: 200,   label: '200' },
    { f: 500,   label: '500' },
    { f: 1000,  label: '1k' },
    { f: 2000,  label: '2k' },
    { f: 5000,  label: '5k' },
    { f: 10000, label: '10k' },
    { f: 20000, label: '20k' }
  ];

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';

  freqMarkers.forEach(({ f, label }) => {
    const x = freqToX(f);
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.5)';
    ctx.beginPath();
    ctx.moveTo(x, margin.top);
    ctx.lineTo(x, margin.top + graphHeight);
    ctx.stroke();
    ctx.fillText(label, x, margin.top + graphHeight + 6);
  });
}

// ─── Draw Spectrum Bars ────────────────────────────────────────
function drawFFTHistogram(ctx, bars) {
  const yBaseline = margin.top + graphHeight;

  for (let i = 0; i < bars.length; i++) {
    const bar = bars[i];
    const xStart  = bar.xLeft;
    const barW    = Math.max(1.5, bar.xRight - bar.xLeft);
    const yStart  = dbToY(bar.db);
    const barH    = yBaseline - yStart;

    const grad = ctx.createLinearGradient(xStart, yStart, xStart, yBaseline);
    grad.addColorStop(0, '#06b6d4');
    grad.addColorStop(0.5, '#3b82f6');
    grad.addColorStop(1, '#8b5cf6');

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.rect(xStart, yStart, barW, barH);
    ctx.fill();
  }
}

// ─── Crosshair Highlight ───────────────────────────────────────
function drawCrosshair(x, bars) {
  if (x < margin.left || x > margin.left + graphWidth) return;

  let hitBar = null;
  for (let i = 0; i < bars.length; i++) {
    if (x >= bars[i].xLeft && x < bars[i].xRight) {
      hitBar = bars[i];
      break;
    }
  }
  if (!hitBar) return;

  const yStart = dbToY(hitBar.db);
  const barW = Math.max(1.5, hitBar.xRight - hitBar.xLeft);

  spectrumCtx.strokeStyle = '#ef4444';
  spectrumCtx.lineWidth = 2;
  spectrumCtx.beginPath();
  spectrumCtx.rect(hitBar.xLeft, yStart, barW, (margin.top + graphHeight) - yStart);
  spectrumCtx.stroke();

  spectrumCtx.strokeStyle = 'rgba(239, 68, 68, 0.3)';
  spectrumCtx.lineWidth = 1;
  spectrumCtx.setLineDash([4, 4]);
  spectrumCtx.beginPath();
  spectrumCtx.moveTo(margin.left, yStart);
  spectrumCtx.lineTo(margin.left + graphWidth, yStart);
  spectrumCtx.stroke();
  spectrumCtx.setLineDash([]);
}

function renderSpectrum() {
  drawGrid(spectrumCtx);
  if (currentFFTBars) {
    drawFFTHistogram(spectrumCtx, currentFFTBars);
  }
  if (hoverX !== null && currentFFTBars) {
    drawCrosshair(hoverX, currentFFTBars);
  }
}

// ─── Live Waveform loop during recording ──────────────────────
function drawLiveWave() {
  if (!isRecording) return;

  animationFrameId = requestAnimationFrame(drawLiveWave);

  const dataArray = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteTimeDomainData(dataArray);

  liveCtx.fillStyle = '#020617';
  liveCtx.fillRect(0, 0, liveCanvas.width, liveCanvas.height);

  liveCtx.strokeStyle = '#06b6d4';
  liveCtx.lineWidth = 2.5;
  liveCtx.beginPath();

  const sliceWidth = liveCanvas.width / dataArray.length;
  let x = 0;

  for (let i = 0; i < dataArray.length; i++) {
    const v = dataArray[i] / 128.0;
    const y = (v * liveCanvas.height) / 2;

    if (i === 0) {
      liveCtx.moveTo(x, y);
    } else {
      liveCtx.lineTo(x, y);
    }
    x += sliceWidth;
  }

  liveCtx.lineTo(liveCanvas.width, liveCanvas.height / 2);
  liveCtx.stroke();
}

// ─── Start Audio Recording ─────────────────────────────────────
async function startRecording() {
  if (isRecording) return;

  if (isPlaying) {
    stopPlayback();
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        sampleRate: { ideal: TARGET_SAMPLE_RATE },
        channelCount: 1
      }
    });
  } catch (err) {
    console.error('Microphone access error:', err);
    statusText.innerText = 'Error: Mic access denied';
    return;
  }

  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  audioContext = new AudioContextClass({ sampleRate: TARGET_SAMPLE_RATE });
  if (audioContext.state === 'suspended') {
    await audioContext.resume();
  }
  sampleRate = audioContext.sampleRate;

  // Analyser only for live waveform visualization
  analyser = audioContext.createAnalyser();
  analyser.fftSize = 2048;

  const sourceNode = audioContext.createMediaStreamSource(stream);
  sourceNode.connect(analyser);

  const mimeType = MediaRecorder.isTypeSupported('audio/webm')
    ? 'audio/webm'
    : (MediaRecorder.isTypeSupported('audio/mp4') ? 'audio/mp4' : '');

  mediaRecorder = mimeType
    ? new MediaRecorder(stream, { mimeType })
    : new MediaRecorder(stream);
  audioChunks = [];

  mediaRecorder.ondataavailable = event => {
    if (event.data.size > 0) {
      audioChunks.push(event.data);
    }
  };

  mediaRecorder.onstop = processRecording;

  isRecording = true;
  liveVisualizerBox.classList.remove('hidden');
  spectrumBox.classList.add('hidden');
  resultsPanel.classList.add('hidden');

  statusText.innerText = 'Recording...';
  statusText.style.color = '#ef4444';

  recordBtn.innerText = 'Stop Recording';
  recordBtn.classList.add('recording');
  playBtn.disabled = true;
  timerText.classList.remove('hidden');

  const startTime = Date.now();
  timerText.innerText = '10.0s';

  recordingTimer = setInterval(() => {
    const elapsed = Date.now() - startTime;
    const remaining = Math.max(0, (maxRecordingDuration - elapsed) / 1000);
    timerText.innerText = remaining.toFixed(1) + 's';

    if (elapsed >= maxRecordingDuration) {
      stopRecording();
    }
  }, 100);

  drawLiveWave();
  mediaRecorder.start();
}

// ─── Stop Audio Recording ──────────────────────────────────────
function stopRecording() {
  if (!isRecording) return;
  isRecording = false;

  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    mediaRecorder.stop();
  }

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }

  if (recordingTimer) {
    clearInterval(recordingTimer);
    recordingTimer = null;
  }

  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }

  timerText.classList.add('hidden');
  statusText.innerText = 'Analyzing Audio...';
  statusText.style.color = '#eab308';
}

/**
 * Finds the dominant frequency via peak bin + parabolic interpolation.
 * Searches from 30 Hz up to min(20 kHz, Nyquist).
 */
function findDominantFrequency(averageSpectrum, analysisSampleRate) {
  const binCount = averageSpectrum.length;
  const resolution = analysisSampleRate / (binCount * 2);
  const nyquist = analysisSampleRate / 2;
  const maxSearchHz = Math.min(SPECTRUM_MAX_HZ, nyquist);

  const minBin = Math.max(1, Math.floor(30 / resolution));
  const maxBin = Math.min(binCount - 1, Math.floor(maxSearchHz / resolution));

  let peakIndex = -1;
  let peakVal = -Infinity;

  for (let i = minBin; i <= maxBin; i++) {
    if (averageSpectrum[i] > peakVal) {
      peakVal = averageSpectrum[i];
      peakIndex = i;
    }
  }

  if (peakIndex === -1) return 0;

  let refinedIdx = peakIndex;
  if (peakIndex > 0 && peakIndex < binCount - 1) {
    const alpha = averageSpectrum[peakIndex - 1];
    const beta  = averageSpectrum[peakIndex];
    const gamma = averageSpectrum[peakIndex + 1];
    const denom = alpha - 2 * beta + gamma;
    if (denom !== 0) {
      refinedIdx = peakIndex + 0.5 * (alpha - gamma) / denom;
    }
  }

  return refinedIdx * resolution;
}

// ─── Process Captured Audio Buffer (Offline analysis) ──────────
async function processRecording() {
  if (audioChunks.length === 0) {
    statusText.innerText = 'Error: No audio captured';
    statusText.style.color = '#f59e0b';
    recordBtn.innerText = 'Start Recording';
    recordBtn.classList.remove('recording');
    return;
  }

  const mimeType = mediaRecorder?.mimeType || 'audio/webm';
  const audioBlob = new Blob(audioChunks, { type: mimeType });
  audioUrl = URL.createObjectURL(audioBlob);
  audioElement.src = audioUrl;

  try {
    const arrayBuffer = await audioBlob.arrayBuffer();
    const decodedBuffer = await audioContext.decodeAudioData(arrayBuffer);
    const channelData = decodedBuffer.getChannelData(0);
    const numSamples = channelData.length;
    const analysisSampleRate = decodedBuffer.sampleRate;
    sampleRate = analysisSampleRate;

    // Accurate FFT average with Hann window & 50% overlap
    const binCount = FFT_SIZE / 2;
    const accumulatedMagnitudes = new Float32Array(binCount);
    const window = createHannWindow(FFT_SIZE);
    const fft = new FFT(FFT_SIZE);
    const complexOut = fft.createComplexArray();
    const windowedSamples = new Float32Array(FFT_SIZE);
    const scale = 2.0 / FFT_SIZE;
    const stepSize = Math.round(FFT_SIZE / 2);
    let framesCount = 0;

    for (let offset = 0; offset + FFT_SIZE <= numSamples; offset += stepSize) {
      for (let i = 0; i < FFT_SIZE; i++) {
        windowedSamples[i] = channelData[offset + i] * window[i];
      }

      fft.realTransform(complexOut, windowedSamples);

      for (let i = 0; i < binCount; i++) {
        const real = complexOut[2 * i];
        const imag = complexOut[2 * i + 1];
        const linearMag = Math.sqrt(real * real + imag * imag) * scale;
        accumulatedMagnitudes[i] += linearMag;
      }
      framesCount++;
    }

    const averageSpectrum = new Float32Array(binCount);
    for (let i = 0; i < binCount; i++) {
      const avgLinear = accumulatedMagnitudes[i] / Math.max(1, framesCount);
      averageSpectrum[i] = 20 * Math.log10(Math.max(avgLinear, 1e-6));
    }

    const dominantFreq = findDominantFrequency(averageSpectrum, analysisSampleRate);

    dominantFreqText.innerText = dominantFreq > 0
      ? `${Math.round(dominantFreq * 10) / 10} Hz`
      : '-- Hz';

    currentFFTBars = processToFFTBars(averageSpectrum, analysisSampleRate);

    liveVisualizerBox.classList.add('hidden');
    spectrumBox.classList.remove('hidden');
    resultsPanel.classList.remove('hidden');

    statusText.innerText = 'Analysis Complete';
    statusText.style.color = '#38bdf8';

  } catch (error) {
    console.error('Analysis failed:', error);
    statusText.innerText = 'Error analyzing recording';
    statusText.style.color = '#ef4444';
  }

  recordBtn.innerText = 'Start Recording';
  recordBtn.classList.remove('recording');
  playBtn.disabled = false;

  renderSpectrum();
}

function stopPlayback() {
  isPlaying = false;
  playBtn.innerText = 'Play Recording';
  statusText.innerText = 'Analysis Complete';
  statusText.style.color = '#38bdf8';

  audioElement.pause();
  audioElement.currentTime = 0;
}

// ─── Button Click Event Listeners ──────────────────────────────
recordBtn.addEventListener('click', () => {
  if (isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
});

playBtn.addEventListener('click', () => {
  if (!audioUrl) return;

  if (isPlaying) {
    stopPlayback();
  } else {
    isPlaying = true;
    playBtn.innerText = 'Stop Playback';
    statusText.innerText = 'Playing back...';
    statusText.style.color = '#10b981';

    audioElement.play();
  }
});

audioElement.addEventListener('ended', stopPlayback);

// ─── Interactive Graph Tooltip hover listeners ────────────────
spectrumCanvas.addEventListener('mousemove', (e) => {
  if (!currentFFTBars) return;

  const rect = spectrumCanvas.getBoundingClientRect();
  const scaleX = spectrumCanvas.width  / rect.width;
  const scaleY = spectrumCanvas.height / rect.height;
  const x = (e.clientX - rect.left) * scaleX;
  const y = (e.clientY - rect.top)  * scaleY;

  if (
    x >= margin.left &&
    x <= margin.left + graphWidth &&
    y >= margin.top &&
    y <= margin.top + graphHeight
  ) {
    hoverX = x;

    let hitBar = null;
    for (let i = 0; i < currentFFTBars.length; i++) {
      if (x >= currentFFTBars[i].xLeft && x < currentFFTBars[i].xRight) {
        hitBar = currentFFTBars[i];
        break;
      }
    }

    if (hitBar) {
      tooltip.classList.remove('hidden');
      tooltip.innerHTML = `
        <strong>Frequency:</strong> ${Math.round(hitBar.freq)} Hz<br>
        <strong>Magnitude:</strong> ${hitBar.db.toFixed(1)} dB
      `;

      let leftPos = x / scaleX + 12;
      if (leftPos + 160 > rect.width) leftPos = x / scaleX - 170;
      let topPos = y / scaleY - 60;
      if (topPos < 0) topPos = y / scaleY + 15;

      tooltip.style.left = `${leftPos}px`;
      tooltip.style.top  = `${topPos}px`;
    } else {
      tooltip.classList.add('hidden');
    }
  } else {
    hoverX = null;
    tooltip.classList.add('hidden');
  }

  renderSpectrum();
});

spectrumCanvas.addEventListener('mouseleave', () => {
  hoverX = null;
  tooltip.classList.add('hidden');
  renderSpectrum();
});

// Draw initial empty grid on startup
drawGrid(spectrumCtx);
liveCtx.fillStyle = '#020617';
liveCtx.fillRect(0, 0, liveCanvas.width, liveCanvas.height);
liveCtx.strokeStyle = '#1e293b';
liveCtx.lineWidth = 1;
liveCtx.beginPath();
liveCtx.moveTo(0, liveCanvas.height / 2);
liveCtx.lineTo(liveCanvas.width, liveCanvas.height / 2);
liveCtx.stroke();
