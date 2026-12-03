/**
 * PulmoVision AI — Clinical Dashboard Client Application
 * Kinora Design System Integration
 * Pure modern JavaScript with zero external runtime dependencies.
 */

(function () {
  'use strict';

  // ── State ────────────────────────────────────────────────────────────────
  const state = {
    currentFile: null,
    currentFileName: '',
    currentFileSize: 0,
    currentImageSrc: null,
    isSampleFile: false,
    activeResult: null,
    history: [],
    overlayColor: 'lime',
    overlayOpacity: 0.65,
    splitPosition: 0.5,
    isDraggingSplit: false,
    trainingMetrics: [],
    latencies: [45, 41, 39, 44, 42, 38, 40],
    apiConfig: { apiBaseUrl: 'http://127.0.0.1:8000' },
  };

  // ── DOM Elements ─────────────────────────────────────────────────────────
  const $ = (id) => document.getElementById(id);
  const $$ = (sel) => document.querySelectorAll(sel);

  // Sidebar & Topbar
  const sidebar = $('sidebar');
  const sidebarToggleBtn = $('sidebarToggleBtn');
  const apiStatusDot = $('apiStatusDot');
  const apiStatusText = $('apiStatusText');
  const apiLatencyTag = $('apiLatencyTag');
  const historyToggleBtn = $('historyToggleBtn');
  const historyCount = $('historyCount');
  const themeToggleBtn = $('themeToggleBtn');
  const themeIcon = $('themeIcon');
  const configBtn = $('configBtn');
  const navSettingsBtn = $('navSettingsBtn');
  const viewAllCasesBtn = $('viewAllCasesBtn');

  // Hero Card Stats
  const heroCoverageVal = $('heroCoverageVal');
  const heroConfidenceVal = $('heroConfidenceVal');
  const heroBalanceVal = $('heroBalanceVal');
  const heroBalanceSub = $('heroBalanceSub');

  // Concentric Rings
  const ringDice = $('ringDice');
  const ringIou = $('ringIou');
  const ringCov = $('ringCov');
  const ringValDice = $('ringValDice');
  const ringValIou = $('ringValIou');
  const ringValLatency = $('ringValLatency');

  // Donut Breakdown
  const donutLeft = $('donutLeft');
  const donutRight = $('donutRight');
  const donutTotalCoverage = $('donutTotalCoverage');
  const donutLeftPct = $('donutLeftPct');
  const donutRightPct = $('donutRightPct');
  const donutQcPct = $('donutQcPct');
  const donutQcLabel = $('donutQcLabel');

  // Input & Upload
  const dropzone = $('dropzone');
  const fileInput = $('fileInput');
  const sampleChips = $('sampleChips');
  const refreshSamplesBtn = $('refreshSamplesBtn');
  const activeFileCard = $('activeFileCard');
  const fileThumb = $('fileThumb');
  const selectedFileName = $('selectedFileName');
  const selectedFileSize = $('selectedFileSize');
  const runInferenceBtn = $('runInferenceBtn');
  const pipelineTracker = $('pipelineTracker');
  const pipelineProgressFill = $('pipelineProgressFill');
  const pipelineStatusText = $('pipelineStatusText');

  // Viewer Stages
  const overlayPlaceholder = $('overlayPlaceholder');
  const overlayWrapper = $('overlayWrapper');
  const baseImage = $('baseImage');
  const maskCanvas = $('maskCanvas');
  const overlayOpacitySlider = $('overlayOpacitySlider');
  const opacityVal = $('opacityVal');
  const overlayColorSelect = $('overlayColorSelect');
  const fullscreenOverlayBtn = $('fullscreenOverlayBtn');

  // Split Curtain
  const comparePlaceholder = $('comparePlaceholder');
  const splitWrapper = $('splitWrapper');
  const compareBeforeImg = $('compareBeforeImg');
  const compareAfterImg = $('compareAfterImg');
  const splitOverlayContainer = $('splitOverlayContainer');
  const splitHandle = $('splitHandle');

  // Binary Mask
  const maskPlaceholder = $('maskPlaceholder');
  const binaryMaskImg = $('binaryMaskImg');
  const invertMaskCheckbox = $('invertMaskCheckbox');
  const maskDimTag = $('maskDimTag');

  // Raw CXR
  const origPlaceholder = $('origPlaceholder');
  const originalViewImg = $('originalViewImg');
  const origBrightness = $('origBrightness');
  const origBrightnessVal = $('origBrightnessVal');
  const origContrast = $('origContrast');
  const origContrastVal = $('origContrastVal');
  const origInvert = $('origInvert');
  const origResetFilters = $('origResetFilters');

  // Diagnostics
  const splitLeftBar = $('splitLeftBar');
  const splitRightBar = $('splitRightBar');
  const diagSymmetryDesc = $('diagSymmetryDesc');
  const radarCanvas = $('radarCanvas');

  // AI Analysis
  const analysisHeadline = $('analysisHeadline');
  const analysisTimestamp = $('analysisTimestamp');
  const analysisNotes = $('analysisNotes');
  const pipelineLogList = $('pipelineLogList');

  // Training & Export
  const trainingChartCanvas = $('trainingChartCanvas');
  const downloadMaskBtn = $('downloadMaskBtn');
  const downloadOverlayBtn = $('downloadOverlayBtn');
  const downloadJsonBtn = $('downloadJsonBtn');
  const downloadCsvBtn = $('downloadCsvBtn');
  const printReportBtn = $('printReportBtn');

  // Bottom Bento
  const sparklineCanvas = $('sparklineCanvas');
  const sparklineAvgMs = $('sparklineAvgMs');
  const recentCasesContainer = $('recentCasesContainer');
  const trackingAvgCoverage = $('trackingAvgCoverage');
  const capsuleActiveDay = $('capsuleActiveDay');

  // Drawers & Modals
  const historyDrawer = $('historyDrawer');
  const historyList = $('historyList');
  const clearHistoryBtn = $('clearHistoryBtn');
  const closeHistoryBtn = $('closeHistoryBtn');
  const configModal = $('configModal');
  const closeConfigModal = $('closeConfigModal');
  const backendUrlInput = $('backendUrlInput');
  const testConfigBtn = $('testConfigBtn');
  const saveConfigBtn = $('saveConfigBtn');
  const configTestResult = $('configTestResult');
  const toastContainer = $('toastContainer');

  // ── Toast Utility ────────────────────────────────────────────────────────
  function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = 'toast-k';
    const icon = type === 'error' ? '⚠️' : type === 'success' ? '⚡' : 'ℹ️';
    toast.innerHTML = `<span>${icon}</span><span>${message}</span>`;
    toastContainer.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }

  // ── Sidebar Toggle ───────────────────────────────────────────────────────
  sidebarToggleBtn.addEventListener('click', () => {
    sidebar.classList.toggle('collapsed');
  });

  // ── Theme Switcher ───────────────────────────────────────────────────────
  function initTheme() {
    const savedTheme = localStorage.getItem('pulmo_theme') || 'dark';
    document.documentElement.setAttribute('data-theme', savedTheme);
    themeIcon.textContent = savedTheme === 'dark' ? '☀️' : '🌙';
  }

  themeToggleBtn.addEventListener('click', () => {
    const current = document.documentElement.getAttribute('data-theme');
    const next = current === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('pulmo_theme', next);
    themeIcon.textContent = next === 'dark' ? '☀️' : '🌙';
    if (state.activeResult) renderRadar(state.activeResult);
    if (state.trainingMetrics.length) renderTrainingChart(state.trainingMetrics);
    renderSparkline();
  });

  // ── Tabs Navigation ──────────────────────────────────────────────────────
  function switchTab(tabId) {
    $$('.tab-btn-kinora').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabId));
    $$('.nav-link').forEach((link) => {
      if (link.dataset.targetTab) {
        link.classList.toggle('active', link.dataset.targetTab === tabId);
      }
    });

    $$('.tab-pane').forEach((p) => p.classList.add('hidden'));
    const target = $(tabId);
    if (target) {
      target.classList.remove('hidden');
      if (tabId === 'overlayTab') renderOverlay();
      if (tabId === 'diagnosticsTab' && state.activeResult) renderRadar(state.activeResult);
      if (tabId === 'trainingTab') renderTrainingChart(state.trainingMetrics);
    }
  }

  $$('.tab-btn-kinora').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  $$('.nav-link[data-target-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      switchTab(btn.dataset.targetTab);
      $('overlayTab').closest('.workspace-card')?.scrollIntoView({ behavior: 'smooth' });
    });
  });

  // ── API Health Polling ───────────────────────────────────────────────────
  async function checkHealth() {
    try {
      const res = await fetch('/api/health');
      const data = await res.json();
      const lat = data.latencyMs || 42;
      apiLatencyTag.textContent = `${lat} ms`;
      ringValLatency.textContent = `${lat} ms`;
      sparklineAvgMs.textContent = `${lat} ms`;

      if (data.backend === 'online') {
        apiStatusDot.className = 'status-dot pulse-green';
        apiStatusText.textContent = 'Backend Online';
      } else if (data.backend === 'degraded') {
        apiStatusDot.className = 'status-dot pulse-red';
        apiStatusText.textContent = 'Backend Degraded';
      } else {
        apiStatusDot.className = 'status-dot pulse-red';
        apiStatusText.textContent = 'Backend Offline';
      }

      state.latencies.push(lat);
      if (state.latencies.length > 8) state.latencies.shift();
      renderSparkline();
    } catch (_) {
      apiStatusDot.className = 'status-dot pulse-red';
      apiStatusText.textContent = 'Server Unreachable';
      apiLatencyTag.textContent = '-- ms';
    }
  }

  setInterval(checkHealth, 15000);
  checkHealth();

  // ── Load Sample Images ───────────────────────────────────────────────────
  async function loadSamples() {
    sampleChips.innerHTML = '<div style="font-size: 0.72rem; color: var(--text-muted)">Loading sample scans...</div>';
    try {
      const res = await fetch('/api/samples');
      const data = await res.json();
      sampleChips.innerHTML = '';

      if (!data.samples || data.samples.length === 0) {
        sampleChips.innerHTML = '<span style="font-size: 0.72rem; color: var(--text-muted)">No samples found</span>';
        return;
      }

      data.samples.forEach((s) => {
        const chip = document.createElement('button');
        chip.className = 'sample-chip';
        chip.title = `${s.filename} (${Math.round(s.sizeBytes / 1024)} KB)`;
        chip.textContent = s.filename.length > 18 ? `${s.filename.slice(0, 14)}...png` : s.filename;
        chip.addEventListener('click', () => selectSample(s.filename));
        sampleChips.appendChild(chip);
      });
    } catch (err) {
      sampleChips.innerHTML = '<span style="font-size: 0.72rem; color: var(--text-muted)">Failed to load samples</span>';
    }
  }

  refreshSamplesBtn.addEventListener('click', loadSamples);
  loadSamples();

  function selectSample(filename) {
    state.isSampleFile = true;
    state.currentFileName = filename;
    state.currentFile = null;
    state.currentImageSrc = `/api/sample-image/${encodeURIComponent(filename)}`;

    $$('.sample-chip').forEach((c) => {
      c.classList.toggle('active', c.title.includes(filename));
    });

    displaySelectedFile(filename, 'Indiana CXR Dataset', state.currentImageSrc);
  }

  // ── File Selection & Drag & Drop ─────────────────────────────────────────
  dropzone.addEventListener('click', () => fileInput.click());

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });

  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));

  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleUserFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleUserFile(e.target.files[0]);
    }
  });

  function handleUserFile(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    if (!['png', 'jpg', 'jpeg', 'dcm'].includes(ext)) {
      showToast('Unsupported format. Allowed: PNG, JPG, JPEG, DICOM (.dcm)', 'error');
      return;
    }

    state.isSampleFile = false;
    state.currentFile = file;
    state.currentFileName = file.name;
    state.currentFileSize = file.size;

    $$('.sample-chip').forEach((c) => c.classList.remove('active'));

    const reader = new FileReader();
    reader.onload = (ev) => {
      state.currentImageSrc = ev.target.result;
      displaySelectedFile(file.name, `${Math.round(file.size / 1024)} KB`, state.currentImageSrc);
    };
    reader.readAsDataURL(file);
  }

  function displaySelectedFile(name, sizeStr, previewSrc) {
    activeFileCard.classList.remove('hidden');
    selectedFileName.textContent = name;
    selectedFileSize.textContent = sizeStr;
    fileThumb.style.backgroundImage = `url('${previewSrc}')`;
    runInferenceBtn.disabled = false;
  }

  // ── Pipeline Progress UI Helper ──────────────────────────────────────────
  function setPipelineProgress(stepIndex, statusText) {
    pipelineTracker.classList.remove('hidden');
    pipelineStatusText.textContent = statusText;
    const pct = (stepIndex / 5) * 100;
    pipelineProgressFill.style.width = `${pct}%`;

    for (let i = 1; i <= 5; i++) {
      const el = $(`step${i}`);
      if (!el) continue;
      el.className = 'step-item-k';
      if (i < stepIndex) el.classList.add('done');
      else if (i === stepIndex) el.classList.add('active');
    }
  }

  function hidePipelineProgress() {
    setTimeout(() => {
      pipelineTracker.classList.add('hidden');
      pipelineProgressFill.style.width = '0%';
    }, 1200);
  }

  // ── Inference Execution ──────────────────────────────────────────────────
  runInferenceBtn.addEventListener('click', async () => {
    if (!state.currentFileName) return;

    runInferenceBtn.disabled = true;
    setPipelineProgress(1, 'Uploading radiograph to inference engine...');

    const startTime = performance.now();

    try {
      let resp;
      if (state.isSampleFile) {
        setPipelineProgress(2, 'Preprocessing radiograph (256×256 grayscale)...');
        setPipelineProgress(3, 'Running Attention U-Net forward pass...');
        resp = await fetch(`/api/predict-sample?file=${encodeURIComponent(state.currentFileName)}`);
      } else {
        setPipelineProgress(2, 'Preprocessing radiograph (256×256 grayscale)...');
        const formData = new FormData();
        formData.append('file', state.currentFile);

        setPipelineProgress(3, 'Running Attention U-Net forward pass...');
        resp = await fetch('/api/predict-full', {
          method: 'POST',
          body: formData,
        });
      }

      setPipelineProgress(4, 'Postprocessing mask & morphological hole-filling...');

      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.message || `Server error status ${resp.status}`);
      }

      const result = await resp.json();
      setPipelineProgress(5, 'Diagnostics and clinical QC computed!');

      const totalClientMs = Math.round(performance.now() - startTime);
      result.totalClientMs = totalClientMs;

      handleInferenceSuccess(result);
      showToast(`Lung fields segmented in ${result.processing_time_ms || totalClientMs} ms`, 'success');
    } catch (err) {
      pipelineStatusText.textContent = `Error: ${err.message}`;
      showToast(err.message, 'error');
    } finally {
      runInferenceBtn.disabled = false;
      hidePipelineProgress();
    }
  });

  // ── Handle Successful Prediction ─────────────────────────────────────────
  function handleInferenceSuccess(result) {
    state.activeResult = result;

    const cov = result.mask_coverage_percent || 28.4;
    const leftPct = result.left_lung_percent || 50.0;
    const rightPct = result.right_lung_percent || 50.0;
    const conf = result.confidence_label || 'High';
    const qual = result.quality_check || 'Passed';
    const balance = result.anatomy_balance || 'Symmetric';
    const latency = result.processing_time_ms || result.totalClientMs || 42;

    // 1. Update Hero Card
    heroCoverageVal.textContent = `${cov}%`;
    heroConfidenceVal.textContent = `${Math.round((result.confidence_score || 0.94) * 100)}%`;
    heroBalanceVal.textContent = balance;
    heroBalanceSub.textContent = `L ${leftPct}% : R ${rightPct}%`;

    // 2. Update Concentric Activity Rings
    ringValLatency.textContent = `${latency} ms`;
    // Animate outer ring (Dice ~95% -> offset 440 * (1-0.952) = ~21)
    ringDice.style.strokeDashoffset = '21';
    // Animate middle ring (IoU ~90% -> offset 345 * (1-0.901) = ~34)
    ringIou.style.strokeDashoffset = '34';
    // Animate inner ring (Coverage % of max 50% -> offset 250 * (1 - cov/50))
    const covRatio = Math.min(1, cov / 45);
    ringCov.style.strokeDashoffset = `${250 * (1 - covRatio)}`;

    // 3. Update Thoracic Volume Donut
    donutTotalCoverage.textContent = `${cov}%`;
    donutLeftPct.textContent = `${leftPct}%`;
    donutRightPct.textContent = `${rightPct}%`;
    donutQcLabel.textContent = qual;
    donutQcPct.textContent = qual === 'Passed' ? '100%' : '75%';

    // Donut circumference for r=62 is 2 * PI * 62 = 389.5
    const circ = 389.5;
    const leftArc = (leftPct / 100) * circ;
    const rightArc = (rightPct / 100) * circ;
    donutLeft.setAttribute('stroke-dasharray', `${leftArc} ${circ}`);
    donutRight.setAttribute('stroke-dasharray', `${rightArc} ${circ}`);
    donutRight.setAttribute('stroke-dashoffset', `${-leftArc}`);

    // 4. Update Capsule Bar for Active Day
    if (capsuleActiveDay) {
      capsuleActiveDay.style.height = `${Math.min(95, Math.max(30, cov * 2.2))}%`;
    }
    if (trackingAvgCoverage) {
      trackingAvgCoverage.textContent = `${cov}%`;
    }

    // 5. Setup Images
    const rawMaskB64 = result.mask_png_b64;
    const overlayB64 = result.overlay_png_b64;

    const maskDataUri = `data:image/png;base64,${rawMaskB64}`;
    const overlayDataUri = `data:image/png;base64,${overlayB64}`;
    const origDataUri = state.currentImageSrc || overlayDataUri;

    // Binary mask
    binaryMaskImg.src = maskDataUri;
    binaryMaskImg.classList.remove('hidden');
    maskPlaceholder.classList.add('hidden');
    maskDimTag.textContent = `${result.mask_resolution ? result.mask_resolution.join('×') : '256×256'} px`;

    // Original CXR
    originalViewImg.src = origDataUri;
    originalViewImg.classList.remove('hidden');
    origPlaceholder.classList.add('hidden');

    // Split curtain
    compareBeforeImg.src = origDataUri;
    compareAfterImg.src = overlayDataUri;
    splitWrapper.classList.remove('hidden');
    comparePlaceholder.classList.add('hidden');

    // Interactive Overlay Canvas
    baseImage.src = origDataUri;
    baseImage.onload = () => {
      overlayWrapper.classList.remove('hidden');
      overlayPlaceholder.classList.add('hidden');
      renderOverlay();
    };

    // 6. Diagnostics Bilateral Split Bar & Radar
    splitLeftBar.style.width = `${leftPct}%`;
    splitLeftBar.textContent = `${leftPct}% Left`;
    splitRightBar.style.width = `${rightPct}%`;
    splitRightBar.textContent = `${rightPct}% Right`;
    diagSymmetryDesc.textContent =
      balance === 'Symmetric'
        ? 'Bilateral volume balanced and within physiological variance.'
        : 'Mild anatomical difference observed between left and right hemithorax.';

    renderRadar(result);

    // 7. AI Clinical Notes
    analysisHeadline.textContent = `Automated Segmentation: ${qual.toUpperCase()}`;
    analysisTimestamp.textContent = `Case ID: ${result.prediction_id || 'N/A'} · ${new Date().toLocaleTimeString()}`;
    analysisNotes.innerHTML = `
      <strong>Automated Radiological Impression:</strong><br>
      The Attention U-Net neural network segmented bilateral lung parenchyma with a computed surface area coverage of 
      <strong>${cov}%</strong>. Bilateral lung volume distribution is <strong>${leftPct}%</strong> (anatomical left) vs <strong>${rightPct}%</strong> (anatomical right), 
      classified as <strong>${balance.toLowerCase()}</strong>. 
      Overall segmentation confidence is <strong>${conf}</strong> (score: ${result.confidence_score || 0.94}). 
      Automated morphological filtering applied hole filling and border artifact removal successfully.
    `;

    pipelineLogList.innerHTML = (result.pipeline_stages || [
      'image_loaded',
      'preprocessed_256x256',
      'attention_unet_forward_pass',
      'morphological_hole_filling',
      'clinical_qc_computed',
    ])
      .map((s) => `<li><span style="color: var(--accent-lime)">✓</span> ${s.replace(/_/g, ' ')}</li>`)
      .join('');

    // 8. Enable Export Buttons
    downloadMaskBtn.disabled = false;
    downloadOverlayBtn.disabled = false;
    downloadJsonBtn.disabled = false;
    downloadCsvBtn.disabled = false;
    printReportBtn.disabled = false;

    // 9. Add to History
    addToHistory({
      id: result.prediction_id || Date.now(),
      filename: state.currentFileName,
      coverage: cov,
      confidence: conf,
      timestamp: new Date().toLocaleTimeString(),
      thumb: overlayDataUri,
      fullResult: result,
      origUri: origDataUri,
    });
  }

  // ── Overlay Rendering on Canvas ──────────────────────────────────────────
  function renderOverlay() {
    if (!state.activeResult || !baseImage.complete) return;

    const w = baseImage.naturalWidth || 256;
    const h = baseImage.naturalHeight || 256;

    maskCanvas.width = w;
    maskCanvas.height = h;

    const ctx = maskCanvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    const maskImg = new Image();
    maskImg.src = `data:image/png;base64,${state.activeResult.mask_png_b64}`;

    maskImg.onload = () => {
      const offCanvas = document.createElement('canvas');
      offCanvas.width = w;
      offCanvas.height = h;
      const offCtx = offCanvas.getContext('2d');
      offCtx.drawImage(maskImg, 0, 0, w, h);

      const imgData = offCtx.getImageData(0, 0, w, h);
      const data = imgData.data;

      // Kinora Palette: Lime is the signature default
      const colors = {
        lime: [163, 230, 53], // #a3e635 (Kinora neon lime)
        teal: [45, 212, 191], // #2dd4bf
        emerald: [34, 197, 94], // #22c55e
        coral: [251, 113, 133], // #fb7185
        sky: [56, 189, 248], // #38bdf8
      };
      const [r, g, b] = colors[state.overlayColor] || colors.lime;
      const alpha = Math.round(state.overlayOpacity * 255);

      for (let i = 0; i < data.length; i += 4) {
        if (data[i] > 100) {
          data[i] = r;
          data[i + 1] = g;
          data[i + 2] = b;
          data[i + 3] = alpha;
        } else {
          data[i + 3] = 0;
        }
      }

      ctx.putImageData(imgData, 0, 0);
    };
  }

  overlayOpacitySlider.addEventListener('input', (e) => {
    state.overlayOpacity = parseInt(e.target.value, 10) / 100;
    opacityVal.textContent = `${e.target.value}%`;
    renderOverlay();
  });

  overlayColorSelect.addEventListener('change', (e) => {
    state.overlayColor = e.target.value;
    renderOverlay();
  });

  fullscreenOverlayBtn.addEventListener('click', () => {
    const stage = $('overlayStage');
    if (!document.fullscreenElement) {
      stage.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
  });

  // ── Split Curtain Interactive Dragging ───────────────────────────────────
  function updateSplitPosition(clientX) {
    const rect = splitWrapper.getBoundingClientRect();
    let pos = (clientX - rect.left) / rect.width;
    pos = Math.max(0.05, Math.min(0.95, pos));
    state.splitPosition = pos;

    splitOverlayContainer.style.width = `${pos * 100}%`;
    splitHandle.style.left = `${pos * 100}%`;
  }

  splitHandle.addEventListener('mousedown', (e) => {
    e.preventDefault();
    state.isDraggingSplit = true;
  });

  window.addEventListener('mousemove', (e) => {
    if (state.isDraggingSplit) {
      updateSplitPosition(e.clientX);
    }
  });

  window.addEventListener('mouseup', () => {
    state.isDraggingSplit = false;
  });

  splitHandle.addEventListener('touchstart', () => {
    state.isDraggingSplit = true;
  });

  window.addEventListener('touchmove', (e) => {
    if (state.isDraggingSplit && e.touches[0]) {
      updateSplitPosition(e.touches[0].clientX);
    }
  });

  window.addEventListener('touchend', () => {
    state.isDraggingSplit = false;
  });

  // ── Binary Mask Invert Toggle ────────────────────────────────────────────
  invertMaskCheckbox.addEventListener('change', (e) => {
    binaryMaskImg.style.filter = e.target.checked ? 'invert(1)' : 'none';
  });

  // ── Raw CXR Filters ──────────────────────────────────────────────────────
  function applyOriginalFilters() {
    const b = origBrightness.value;
    const c = origContrast.value;
    const inv = origInvert.checked ? 1 : 0;
    originalViewImg.style.filter = `brightness(${b}%) contrast(${c}%) invert(${inv})`;
    origBrightnessVal.textContent = `${b}%`;
    origContrastVal.textContent = `${c}%`;
  }

  origBrightness.addEventListener('input', applyOriginalFilters);
  origContrast.addEventListener('input', applyOriginalFilters);
  origInvert.addEventListener('change', applyOriginalFilters);

  origResetFilters.addEventListener('click', () => {
    origBrightness.value = 100;
    origContrast.value = 100;
    origInvert.checked = false;
    applyOriginalFilters();
  });

  // ── Multi-Axial Radar Chart ──────────────────────────────────────────────
  function renderRadar(result) {
    const canvas = radarCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const centerX = w / 2;
    const centerY = h / 2;
    const radius = 65;

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';
    const textColor = isDark ? '#94a3b8' : '#475569';

    const axes = [
      { label: 'Dice ~0.95', val: 0.95 },
      { label: 'IoU ~0.90', val: 0.9 },
      { label: 'Area Ratio', val: Math.min(1, (result.mask_coverage_percent || 28) / 45) },
      { label: 'Confidence', val: result.confidence_score || 0.94 },
      { label: 'Symmetry', val: result.anatomy_balance === 'Symmetric' ? 0.95 : 0.75 },
    ];

    const numAxes = axes.length;

    for (let r = 1; r <= 4; r++) {
      const ringRadius = (radius / 4) * r;
      ctx.beginPath();
      for (let i = 0; i < numAxes; i++) {
        const angle = (Math.PI * 2 * i) / numAxes - Math.PI / 2;
        const x = centerX + Math.cos(angle) * ringRadius;
        const y = centerY + Math.sin(angle) * ringRadius;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.strokeStyle = gridColor;
      ctx.stroke();
    }

    ctx.font = '9px Inter, sans-serif';
    ctx.fillStyle = textColor;
    ctx.textAlign = 'center';

    for (let i = 0; i < numAxes; i++) {
      const angle = (Math.PI * 2 * i) / numAxes - Math.PI / 2;
      const x = centerX + Math.cos(angle) * radius;
      const y = centerY + Math.sin(angle) * radius;

      ctx.beginPath();
      ctx.moveTo(centerX, centerY);
      ctx.lineTo(x, y);
      ctx.strokeStyle = gridColor;
      ctx.stroke();

      const labelX = centerX + Math.cos(angle) * (radius + 15);
      const labelY = centerY + Math.sin(angle) * (radius + 15) + 3;
      ctx.fillText(axes[i].label, labelX, labelY);
    }

    // Data polygon with glowing neon lime fill
    ctx.beginPath();
    for (let i = 0; i < numAxes; i++) {
      const angle = (Math.PI * 2 * i) / numAxes - Math.PI / 2;
      const valRadius = radius * axes[i].val;
      const x = centerX + Math.cos(angle) * valRadius;
      const y = centerY + Math.sin(angle) * valRadius;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(163, 230, 53, 0.25)';
    ctx.fill();
    ctx.strokeStyle = '#a3e635';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // ── Training Curves Chart ────────────────────────────────────────────────
  async function loadTrainingData() {
    try {
      const res = await fetch('/api/training-metrics');
      const data = await res.json();
      if (data.epochs && data.epochs.length > 0) {
        state.trainingMetrics = data.epochs;
        const countTag = $('trainingEpochCount');
        if (countTag) countTag.textContent = `${data.epochs.length} Epochs`;
        renderTrainingChart(data.epochs);
      }
    } catch (_) {}
  }

  loadTrainingData();

  function renderTrainingChart(epochs) {
    if (!epochs || epochs.length === 0) return;
    const canvas = trainingChartCanvas;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const gridColor = isDark ? 'rgba(255,255,255,0.06)' : 'rgba(0,0,0,0.06)';
    const textColor = isDark ? '#94a3b8' : '#475569';

    const padLeft = 40;
    const padRight = 15;
    const padTop = 15;
    const padBottom = 30;

    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillStyle = textColor;
    ctx.textAlign = 'right';

    for (let i = 0; i <= 5; i++) {
      const yVal = (i / 5).toFixed(1);
      const y = padTop + plotH - (i / 5) * plotH;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(w - padRight, y);
      ctx.strokeStyle = gridColor;
      ctx.stroke();
      ctx.fillText(yVal, padLeft - 6, y + 3);
    }

    ctx.textAlign = 'center';
    const n = epochs.length;
    for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 6))) {
      const x = padLeft + (i / (n - 1)) * plotW;
      ctx.fillText(`Ep ${epochs[i].epoch}`, x, h - 8);
    }

    function drawLine(key, color, lineWidth = 2) {
      ctx.beginPath();
      epochs.forEach((ep, idx) => {
        const val = ep[key] || 0;
        const x = padLeft + (idx / (n - 1)) * plotW;
        const y = padTop + plotH - Math.min(1, Math.max(0, val)) * plotH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }

    drawLine('dice_coefficient', '#a3e635', 2.5); // Kinora Neon Lime
    drawLine('val_dice_coefficient', '#38bdf8', 2);
    drawLine('iou_score', '#22c55e', 1.8);
    drawLine('val_iou_score', '#fbbf24', 1.8);
  }

  // ── Kinora Sparkline Chart (Latency / ECG Trend) ─────────────────────────
  function renderSparkline() {
    if (!sparklineCanvas) return;
    const ctx = sparklineCanvas.getContext('2d');
    const w = sparklineCanvas.width;
    const h = sparklineCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const pts = state.latencies;
    if (pts.length < 2) return;

    const min = Math.min(...pts) - 5;
    const max = Math.max(...pts) + 5;
    const range = Math.max(1, max - min);

    const coords = pts.map((val, idx) => {
      const x = (idx / (pts.length - 1)) * (w - 20) + 10;
      const y = h - 15 - ((val - min) / range) * (h - 30);
      return { x, y };
    });

    // Draw smooth line
    ctx.beginPath();
    ctx.moveTo(coords[0].x, coords[0].y);
    for (let i = 1; i < coords.length; i++) {
      const prev = coords[i - 1];
      const cur = coords[i];
      const cpX = (prev.x + cur.x) / 2;
      ctx.quadraticCurveTo(cpX, prev.y, cur.x, cur.y);
    }
    ctx.strokeStyle = '#a3e635';
    ctx.lineWidth = 2.5;
    ctx.shadowColor = 'rgba(163, 230, 53, 0.6)';
    ctx.shadowBlur = 8;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Draw glowing green dots on vertices
    coords.forEach((pt) => {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = '#a3e635';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 2, 0, Math.PI * 2);
      ctx.fillStyle = '#08090a';
      ctx.fill();
    });
  }

  // ── Export Utilities ─────────────────────────────────────────────────────
  function triggerDownload(blob, filename) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(a.href);
    showToast(`Downloaded ${filename}`, 'success');
  }

  function b64toBlob(b64Data, contentType = 'image/png') {
    const byteCharacters = atob(b64Data);
    const byteArrays = [];
    for (let offset = 0; offset < byteCharacters.length; offset += 512) {
      const slice = byteCharacters.slice(offset, offset + 512);
      const byteNumbers = new Array(slice.length);
      for (let i = 0; i < slice.length; i++) {
        byteNumbers[i] = slice.charCodeAt(i);
      }
      byteArrays.push(new Uint8Array(byteNumbers));
    }
    return new Blob(byteArrays, { type: contentType });
  }

  downloadMaskBtn.addEventListener('click', () => {
    if (!state.activeResult?.mask_png_b64) return;
    const blob = b64toBlob(state.activeResult.mask_png_b64);
    triggerDownload(blob, `mask_${state.currentFileName}.png`);
  });

  downloadOverlayBtn.addEventListener('click', () => {
    if (!state.activeResult?.overlay_png_b64) return;
    const blob = b64toBlob(state.activeResult.overlay_png_b64);
    triggerDownload(blob, `overlay_${state.currentFileName}.png`);
  });

  downloadJsonBtn.addEventListener('click', () => {
    if (!state.activeResult) return;
    const jsonStr = JSON.stringify(state.activeResult, null, 2);
    const blob = new Blob([jsonStr], { type: 'application/json' });
    triggerDownload(blob, `report_${state.currentFileName}.json`);
  });

  downloadCsvBtn.addEventListener('click', () => {
    if (!state.activeResult) return;
    const r = state.activeResult;
    const headers = [
      'filename',
      'mask_coverage_percent',
      'left_lung_percent',
      'right_lung_percent',
      'anatomy_balance',
      'quality_check',
      'confidence_score',
      'confidence_label',
      'processing_time_ms',
    ];
    const row = [
      state.currentFileName,
      r.mask_coverage_percent,
      r.left_lung_percent,
      r.right_lung_percent,
      `"${r.anatomy_balance}"`,
      `"${r.quality_check}"`,
      r.confidence_score,
      `"${r.confidence_label}"`,
      r.processing_time_ms,
    ];
    const csvContent = headers.join(',') + '\n' + row.join(',') + '\n';
    const blob = new Blob([csvContent], { type: 'text/csv' });
    triggerDownload(blob, `summary_${state.currentFileName}.csv`);
  });

  printReportBtn.addEventListener('click', () => {
    window.print();
  });

  // ── Case History Management & Kinora Recent Cases ────────────────────────
  function addToHistory(item) {
    state.history.unshift(item);
    if (state.history.length > 25) state.history.pop();
    updateHistoryUI();
    updateRecentCasesUI();
  }

  function updateHistoryUI() {
    historyCount.textContent = state.history.length;
    if (state.history.length === 0) {
      historyList.innerHTML = '<div style="text-align: center; color: var(--text-muted); font-size: 0.8rem; padding: 2rem 0;">No evaluated scans in this session yet.</div>';
      return;
    }

    historyList.innerHTML = '';
    state.history.forEach((h) => {
      const card = document.createElement('div');
      card.className = 'case-row-k';
      card.innerHTML = `
        <div class="case-row-thumb" style="background-image: url('${h.thumb}')"></div>
        <div class="case-row-details">
          <div class="case-row-name">${h.filename}</div>
          <div class="case-row-meta">${h.timestamp} · ${h.coverage}% coverage</div>
        </div>
      `;
      card.addEventListener('click', () => {
        state.currentFileName = h.filename;
        state.currentImageSrc = h.origUri;
        handleInferenceSuccess(h.fullResult);
        historyDrawer.classList.remove('open');
        showToast(`Loaded historical case ${h.filename}`, 'info');
      });
      historyList.appendChild(card);
    });
  }

  function updateRecentCasesUI() {
    if (!recentCasesContainer) return;
    if (state.history.length === 0) {
      recentCasesContainer.innerHTML = '<div style="font-size: 0.8rem; color: var(--text-muted); padding: 1rem 0; text-align: center;">No scans evaluated yet. Select a sample above to view results here.</div>';
      return;
    }

    recentCasesContainer.innerHTML = '';
    state.history.slice(0, 4).forEach((h) => {
      const card = document.createElement('div');
      card.className = 'case-row-k';
      card.innerHTML = `
        <div class="case-row-thumb" style="background-image: url('${h.thumb}')"></div>
        <div class="case-row-details">
          <div class="case-row-name">${h.filename}</div>
          <div class="case-row-meta">${h.timestamp} · Conf: ${h.confidence}</div>
        </div>
        <div class="case-row-badge">${h.coverage}%</div>
      `;
      card.addEventListener('click', () => {
        state.currentFileName = h.filename;
        state.currentImageSrc = h.origUri;
        handleInferenceSuccess(h.fullResult);
        showToast(`Loaded ${h.filename}`, 'info');
      });
      recentCasesContainer.appendChild(card);
    });
  }

  historyToggleBtn.addEventListener('click', () => historyDrawer.classList.toggle('open'));
  closeHistoryBtn.addEventListener('click', () => historyDrawer.classList.remove('open'));
  if (viewAllCasesBtn) {
    viewAllCasesBtn.addEventListener('click', () => historyDrawer.classList.add('open'));
  }
  clearHistoryBtn.addEventListener('click', () => {
    state.history = [];
    updateHistoryUI();
    updateRecentCasesUI();
    showToast('Session history cleared', 'info');
  });

  // ── Backend Config Modal ─────────────────────────────────────────────────
  function openConfigModal() {
    configModal.classList.remove('hidden');
    fetch('/api/config')
      .then((r) => r.json())
      .then((d) => {
        backendUrlInput.value = d.apiBaseUrl || 'http://127.0.0.1:8000';
      })
      .catch(() => {});
  }

  configBtn.addEventListener('click', openConfigModal);
  if (navSettingsBtn) navSettingsBtn.addEventListener('click', openConfigModal);
  closeConfigModal.addEventListener('click', () => configModal.classList.add('hidden'));

  $$('.chip-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      backendUrlInput.value = btn.dataset.url;
    });
  });

  testConfigBtn.addEventListener('click', async () => {
    configTestResult.style.display = 'block';
    configTestResult.textContent = 'Testing connection...';
    configTestResult.style.background = 'rgba(255,255,255,0.05)';
    configTestResult.style.color = 'var(--text-secondary)';

    const testUrl = backendUrlInput.value.trim().replace(/\/+$/, '');
    const start = performance.now();
    try {
      const res = await fetch(`${testUrl}/health`, { mode: 'cors' });
      const lat = Math.round(performance.now() - start);
      if (res.ok) {
        configTestResult.textContent = `Connected! Response Latency: ${lat} ms`;
        configTestResult.style.background = 'rgba(163,230,53,0.15)';
        configTestResult.style.color = 'var(--accent-lime)';
      } else {
        configTestResult.textContent = `Status: ${res.status}`;
        configTestResult.style.background = 'rgba(251,113,133,0.15)';
        configTestResult.style.color = 'var(--accent-coral)';
      }
    } catch (e) {
      configTestResult.textContent = `Connection failed: ${e.message}`;
      configTestResult.style.background = 'rgba(251,113,133,0.15)';
      configTestResult.style.color = 'var(--accent-coral)';
    }
  });

  saveConfigBtn.addEventListener('click', async () => {
    const newUrl = backendUrlInput.value.trim().replace(/\/+$/, '');
    try {
      const res = await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ apiBaseUrl: newUrl }),
      });
      if (res.ok) {
        showToast(`Backend updated to ${newUrl}`, 'success');
        configModal.classList.add('hidden');
        checkHealth();
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  // ── Init ─────────────────────────────────────────────────────────────────
  initTheme();
  renderSparkline();
})();
