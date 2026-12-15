'use strict';

(() => {
  const root = document.getElementById('baselineExplorer');
  if (!root) return;

  const CASES = [
    {
      id: 'tea-tin',
      num: '01',
      short: 'Tea Tin',
      title: 'Osmanthus Oolong Tea Tin',
      caption: 'Rotating product box with Chinese/English ingredients, net weight (24 g), and lot code (LOT G07 / 02), turning to side brewing instructions (200 mL, 90°C, 2 min).',
      cropNote: 'Native 2K crop at 1.00 s (F24): small Chinese/English ingredients, net weight & LOT G07 / 02.',
      highlightFrame: 24,
      highlightTime: '1.00 s',
      frames: 121,
      cropPosition: '50% 50%',
      video: './media/baselines/tea-tin/grid.mp4',
      poster: './media/baselines/tea-tin/poster.jpg',
      refs: [
        { src: './media/baselines/tea-tin/ref1.jpg', label: 'Ref 1 · Front & scene' },
        { src: './media/baselines/tea-tin/ref2.jpg', label: 'Ref 2 · Side brewing guide' },
      ],
      crops: {
        input: './media/baselines/tea-tin/crop-input.jpg',
        nvidia: './media/baselines/tea-tin/crop-nvidia.jpg',
        minimax: './media/baselines/tea-tin/crop-minimax.jpg',
        taomate: './media/baselines/tea-tin/crop-taomate.jpg',
      },
    },
    {
      id: 'egret-embroidery',
      num: '02',
      short: 'Egret Embroidery',
      title: 'Egret Silk Embroidery',
      caption: 'Model lifts and lowers collar over embroidered linen garment; highlights non-text recovery of layered egret feathers, silk thread direction, and cyan cuff waves.',
      cropNote: 'Native 2K crop at 1.00 s (F24): layered egret feathers, silk sun stitches & water ripples.',
      highlightFrame: 24,
      highlightTime: '1.00 s',
      frames: 121,
      cropPosition: '50% 50%',
      video: './media/baselines/egret-embroidery/grid.mp4',
      poster: './media/baselines/egret-embroidery/poster.jpg',
      refs: [
        { src: './media/baselines/egret-embroidery/ref1.jpg', label: 'Ref 1 · Full garment' },
        { src: './media/baselines/egret-embroidery/ref2.jpg', label: 'Ref 2 · Chest embroidery' },
        { src: './media/baselines/egret-embroidery/ref3.jpg', label: 'Ref 3 · Cuff detail' },
      ],
      crops: {
        input: './media/baselines/egret-embroidery/crop-input.jpg',
        nvidia: './media/baselines/egret-embroidery/crop-nvidia.jpg',
        minimax: './media/baselines/egret-embroidery/crop-minimax.jpg',
        taomate: './media/baselines/egret-embroidery/crop-taomate.jpg',
      },
    },
    {
      id: 'meadow-mail',
      num: '03',
      short: 'Meadow Mail',
      title: 'Meadow Mail (Felt Animation)',
      caption: 'Stop-motion felt bluebird courier handing a letter to a rabbit; recovers red perimeter stitching around the crescent satchel, wool-felt fibers, and rabbit-ear plaid.',
      cropNote: 'Native 2K crop at 2.50 s (F60): red dashed stitching around crescent satchel & felt texture.',
      highlightFrame: 60,
      highlightTime: '2.50 s',
      frames: 121,
      cropPosition: '50% 50%',
      video: './media/baselines/meadow-mail/grid.mp4',
      poster: './media/baselines/meadow-mail/poster.jpg',
      refs: [
        { src: './media/baselines/meadow-mail/ref1.jpg', label: 'Ref 1 · Meadow scene' },
        { src: './media/baselines/meadow-mail/ref2.jpg', label: 'Ref 2 · Bluebird courier' },
        { src: './media/baselines/meadow-mail/ref3.jpg', label: 'Ref 3 · Rabbit character' },
      ],
      crops: {
        input: './media/baselines/meadow-mail/crop-input.jpg',
        nvidia: './media/baselines/meadow-mail/crop-nvidia.jpg',
        minimax: './media/baselines/meadow-mail/crop-minimax.jpg',
        taomate: './media/baselines/meadow-mail/crop-taomate.jpg',
      },
    },
    {
      id: 'tidal-watch',
      num: '04',
      short: 'Tidal Watch',
      title: 'Tidal Mechanical Watch',
      caption: 'Camera pushes in from wrist to dial; tests guilloché wave engraving, AUTOMATIC / 21 JEWELS lettering, ruby balance wheel, and micro-engraved serial T-08 / 036.',
      cropNote: 'Native 2K crop at 4.50 s (F108): 21 JEWELS & micro-engraved T-08 / 036 (vs. hallucinated digits).',
      highlightFrame: 108,
      highlightTime: '4.50 s',
      frames: 121,
      cropPosition: '50% 52%',
      video: './media/baselines/tidal-watch/grid.mp4',
      poster: './media/baselines/tidal-watch/poster.jpg',
      refs: [
        { src: './media/baselines/tidal-watch/ref1.jpg', label: 'Ref 1 · Wearing scene' },
        { src: './media/baselines/tidal-watch/ref2.jpg', label: 'Ref 2 · Front dial' },
      ],
      crops: {
        input: './media/baselines/tidal-watch/crop-input.jpg',
        nvidia: './media/baselines/tidal-watch/crop-nvidia.jpg',
        minimax: './media/baselines/tidal-watch/crop-minimax.jpg',
        taomate: './media/baselines/tidal-watch/crop-taomate.jpg',
      },
    },
    {
      id: 'dual-ink-bottles',
      num: '05',
      short: 'Dual Ink Bottles',
      title: 'Dual Ink Bottles Swap',
      caption: 'Blue bottle passes in front of red bottle and swaps left-to-right; tests occlusion handling and faithful label binding (DRAWING INK 30 mL, LOT B09 / 26 & LOT A07 / 26).',
      cropNote: 'Native 2K crop at 4.00 s (F96): swallow artwork, 30 mL (vs. 10 mL error) & LOT B09 / 26.',
      highlightFrame: 96,
      highlightTime: '4.00 s',
      frames: 121,
      cropPosition: '50% 96%',
      video: './media/baselines/dual-ink-bottles/grid.mp4',
      poster: './media/baselines/dual-ink-bottles/poster.jpg',
      refs: [
        { src: './media/baselines/dual-ink-bottles/ref1.jpg', label: 'Ref 1 · Dual-bottle scene' },
        { src: './media/baselines/dual-ink-bottles/ref2.jpg', label: 'Ref 2 · Blue bottle' },
        { src: './media/baselines/dual-ink-bottles/ref3.jpg', label: 'Ref 3 · Red bottle' },
      ],
      crops: {
        input: './media/baselines/dual-ink-bottles/crop-input.jpg',
        nvidia: './media/baselines/dual-ink-bottles/crop-nvidia.jpg',
        minimax: './media/baselines/dual-ink-bottles/crop-minimax.jpg',
        taomate: './media/baselines/dual-ink-bottles/crop-taomate.jpg',
      },
    },
  ];

  // Quadrant coordinates inside 2x2 grid video (TL=input, TR=nvidia, BL=minimax, BR=taomate)
  const QUAD = {
    input:   { qx: 0, qy: 0, label: 'Input (480p)' },
    nvidia:  { qx: 1, qy: 0, label: 'NVlabs Open-H3 IC' },
    minimax: { qx: 0, qy: 1, label: 'MiniMax H3 Official' },
    taomate: { qx: 1, qy: 1, label: 'TaoMate-RefVSR (Ours)' },
  };

  const tabsEl = root.querySelector('#baselineTabs');
  const modesEl = root.querySelector('#baselineModes');
  const stage = root.querySelector('#baselineStage');
  const canvas = root.querySelector('#baselineCanvas');
  const ctx = canvas.getContext('2d', { alpha: false });
  const video = root.querySelector('#baselineVideo');
  const quadLabels = root.querySelector('#baselineQuadLabels');
  const wipeUi = root.querySelector('#baselineWipeUi');
  const wipeDivider = root.querySelector('#baselineDivider');
  const wipeSlider = root.querySelector('#baselineSlider');
  const wipeLeftLabel = root.querySelector('#baselineWipeLeft');
  const playBtn = root.querySelector('#baselinePlay');
  const scrub = root.querySelector('#baselineScrub');
  const clock = root.querySelector('#baselineClock');
  const prevBtn = root.querySelector('#baselinePrev');
  const nextBtn = root.querySelector('#baselineNext');
  const jumpBtn = root.querySelector('#baselineJump');
  const expandBtn = root.querySelector('#baselineExpand');
  const notice = root.querySelector('#baselineNotice');
  const titleEl = root.querySelector('#baselineTitle');
  const captionEl = root.querySelector('#baselineCaption');
  const refsEl = root.querySelector('#baselineRefs');
  const cropNoteEl = root.querySelector('#baselineCropNote');
  const cropGridEl = root.querySelector('#baselineCropGrid');

  const FPS = 24;
  let currentCase = CASES[0];
  let mode = 'grid'; // 'grid' | 'nvidia' | 'minimax' | 'input'
  let divider = 0.5;
  let poster = new Image();
  let videoLoadedId = null;
  let rafId = 0;

  function formatClock(frame, total) {
    const sec = (frame / FPS).toFixed(2);
    return `${sec}s · F${String(frame).padStart(3, '0')}/${total - 1}`;
  }

  function currentFrame() {
    if (videoLoadedId === currentCase.id && video.readyState >= 2) {
      return Math.max(0, Math.min(currentCase.frames - 1, Math.round(video.currentTime * FPS)));
    }
    return Number(scrub.value) || currentCase.highlightFrame;
  }

  function updateClock() {
    const fr = currentFrame();
    scrub.value = String(fr);
    clock.textContent = formatClock(fr, currentCase.frames);
  }

  function draw() {
    const box = stage.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(box.width * dpr);
    const h = Math.round(box.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.fillStyle = '#0f1715';
    ctx.fillRect(0, 0, w, h);

    const drawable =
      videoLoadedId === currentCase.id && video.readyState >= 2
        ? video
        : poster.complete && poster.naturalWidth
          ? poster
          : null;
    if (!drawable) return;

    const fullW = drawable.videoWidth || drawable.naturalWidth;
    const fullH = drawable.videoHeight || drawable.naturalHeight;
    const qw = fullW / 2;
    const qh = fullH / 2;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    if (mode === 'grid') {
      ctx.drawImage(drawable, 0, 0, fullW, fullH, 0, 0, w, h);
      // Subtle 2x2 hairline separators + emerald border around bottom-right (Ours)
      ctx.strokeStyle = 'rgba(255,255,255,0.28)';
      ctx.lineWidth = Math.max(1, Math.round(dpr));
      ctx.beginPath();
      ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
      ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
      ctx.stroke();

      ctx.strokeStyle = '#29a373';
      ctx.lineWidth = Math.max(2, Math.round(2.5 * dpr));
      ctx.strokeRect(w / 2 + ctx.lineWidth / 2, h / 2 + ctx.lineWidth / 2, w / 2 - ctx.lineWidth, h / 2 - ctx.lineWidth);
    } else {
      const leftQ = QUAD[mode];
      const rightQ = QUAD.taomate;
      const edge = Math.round(divider * w);
      // Draw baseline (left) across full canvas
      ctx.drawImage(drawable, leftQ.qx * qw, leftQ.qy * qh, qw, qh, 0, 0, w, h);
      // Clip and draw TaoMate-RefVSR (right)
      ctx.save();
      ctx.beginPath();
      ctx.rect(edge, 0, w - edge, h);
      ctx.clip();
      ctx.drawImage(drawable, rightQ.qx * qw, rightQ.qy * qh, qw, qh, 0, 0, w, h);
      ctx.restore();
      wipeDivider.style.left = (divider * 100) + '%';
    }
  }

  function tick() {
    draw();
    updateClock();
    if (!video.paused && !video.ended) {
      rafId = requestAnimationFrame(tick);
    } else {
      rafId = 0;
    }
  }

  function ensureVideoLoaded(autoPlay, targetFrame) {
    if (videoLoadedId === currentCase.id && video.readyState >= 2) {
      if (typeof targetFrame === 'number') {
        video.currentTime = targetFrame / FPS;
      }
      if (autoPlay) video.play().catch(() => {});
      return;
    }
    notice.hidden = false;
    notice.textContent = 'Loading synchronized 4-way video…';
    videoLoadedId = currentCase.id;
    video.src = currentCase.video;
    video.load();
    const onReady = () => {
      notice.hidden = true;
      if (typeof targetFrame === 'number') {
        video.currentTime = targetFrame / FPS;
      }
      if (autoPlay) {
        video.play().catch(() => {});
      } else {
        draw();
        updateClock();
      }
    };
    video.addEventListener('loadeddata', onReady, { once: true });
  }

  function syncPlayState() {
    const playing = !video.paused && !video.ended;
    playBtn.classList.toggle('playing', playing);
    playBtn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    if (playing && !rafId) {
      rafId = requestAnimationFrame(tick);
    }
  }

  function setMode(nextMode) {
    mode = nextMode;
    for (const btn of modesEl.querySelectorAll('.baseline-mode-btn')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.mode === mode));
    }
    const isGrid = mode === 'grid';
    quadLabels.hidden = !isGrid;
    wipeUi.hidden = isGrid;
    if (!isGrid) {
      wipeLeftLabel.textContent = QUAD[mode].label;
      wipeSlider.setAttribute('aria-label', `Drag to compare ${QUAD[mode].label} and TaoMate-RefVSR`);
    }
    draw();
  }

  function openLightbox(src, alt, title) {
    if (typeof window.openProjectLightbox === 'function') {
      window.openProjectLightbox(src, alt, title);
    } else {
      window.open(src, '_blank', 'noopener');
    }
  }

  function renderDetails(c) {
    titleEl.textContent = `${c.num} · ${c.title}`;
    captionEl.textContent = c.caption;
    jumpBtn.textContent = `Jump to key frame (${c.highlightTime})`;

    refsEl.replaceChildren();
    const label = document.createElement('span');
    label.className = 'baseline-refs-label';
    label.textContent = 'References';
    refsEl.append(label);
    for (const r of c.refs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'baseline-ref-btn';
      btn.innerHTML = `<img src="${r.src}" alt="${r.label}" loading="lazy"><span>${r.label}</span>`;
      btn.addEventListener('click', () => openLightbox(r.src, r.label, `${c.title} — ${r.label}`));
      refsEl.append(btn);
    }

    cropNoteEl.textContent = c.cropNote;
    cropGridEl.replaceChildren();
    const order = [
      { key: 'input', name: 'Input (480p)', tag: 'Source' },
      { key: 'nvidia', name: 'NVlabs Open-H3 IC', tag: '3 steps · no ref' },
      { key: 'minimax', name: 'MiniMax H3 Official', tag: 'Closed API' },
      { key: 'taomate', name: 'TaoMate-RefVSR', tag: 'Ours · 2 steps' },
    ];
    for (const item of order) {
      const fig = document.createElement('figure');
      fig.className = 'baseline-crop-card' + (item.key === 'taomate' ? ' is-ours' : '');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.setAttribute('aria-label', `Enlarge ${item.name} detail crop for ${c.title}`);
      const img = document.createElement('img');
      img.src = c.crops[item.key];
      img.alt = `${item.name} detail crop — ${c.title}`;
      img.loading = 'lazy';
      img.style.objectPosition = c.cropPosition;
      btn.append(img);
      btn.addEventListener('click', () => openLightbox(c.crops[item.key], img.alt, `${c.title} — ${item.name} (${c.highlightTime})`));
      const cap = document.createElement('figcaption');
      cap.innerHTML = `<span>${item.name}</span><small>${item.tag}</small>`;
      fig.append(btn, cap);
      cropGridEl.append(fig);
    }
  }

  function selectCase(c) {
    const wasPlaying = !video.paused && !video.ended;
    video.pause();
    videoLoadedId = null;
    video.removeAttribute('src');
    video.load();
    notice.hidden = true;
    currentCase = c;

    for (const tab of tabsEl.querySelectorAll('.baseline-tab')) {
      tab.setAttribute('aria-selected', String(tab.dataset.caseId === c.id));
    }

    scrub.max = String(c.frames - 1);
    scrub.value = String(c.highlightFrame);
    clock.textContent = formatClock(c.highlightFrame, c.frames);

    poster = new Image();
    poster.onload = () => draw();
    poster.src = c.poster;
    renderDetails(c);
    draw();

    if (wasPlaying) {
      ensureVideoLoaded(true, 0);
    }
  }

  // Build case tabs
  for (const c of CASES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.role = 'tab';
    btn.className = 'baseline-tab';
    btn.dataset.caseId = c.id;
    btn.setAttribute('aria-selected', String(c.id === currentCase.id));
    btn.innerHTML = `<span class="tab-num">${c.num}</span>${c.short}`;
    btn.addEventListener('click', () => selectCase(c));
    tabsEl.append(btn);
  }

  // Mode buttons
  for (const btn of modesEl.querySelectorAll('.baseline-mode-btn')) {
    btn.addEventListener('click', () => setMode(btn.dataset.mode));
  }

  // Wipe slider pointer & keyboard drag
  function setDividerFromClientX(clientX) {
    const box = stage.getBoundingClientRect();
    if (!box.width) return;
    divider = Math.max(0.02, Math.min(0.98, (clientX - box.left) / box.width));
    wipeSlider.setAttribute('aria-valuenow', String(Math.round(divider * 100)));
    draw();
  }
  wipeSlider.addEventListener('pointerdown', e => {
    if (!e.isPrimary || e.button !== 0) return;
    e.preventDefault();
    wipeSlider.focus({ preventScroll: true });
    wipeSlider.setPointerCapture(e.pointerId);
    stage.classList.add('dragging');
    setDividerFromClientX(e.clientX);
    const onMove = ev => { if (ev.pointerId === e.pointerId) setDividerFromClientX(ev.clientX); };
    const onEnd = ev => {
      if (ev.pointerId !== undefined && ev.pointerId !== e.pointerId) return;
      stage.classList.remove('dragging');
      window.removeEventListener('pointermove', onMove, true);
      window.removeEventListener('pointerup', onEnd, true);
      window.removeEventListener('pointercancel', onEnd, true);
    };
    window.addEventListener('pointermove', onMove, true);
    window.addEventListener('pointerup', onEnd, true);
    window.addEventListener('pointercancel', onEnd, true);
  });
  wipeSlider.addEventListener('keydown', e => {
    const step = e.shiftKey ? 0.1 : 0.02;
    if (e.key === 'ArrowLeft') { e.preventDefault(); divider = Math.max(0.02, divider - step); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); divider = Math.min(0.98, divider + step); }
    else return;
    wipeSlider.setAttribute('aria-valuenow', String(Math.round(divider * 100)));
    draw();
  });

  // Video transport
  playBtn.addEventListener('click', () => {
    if (videoLoadedId !== currentCase.id || video.readyState < 2) {
      ensureVideoLoaded(true, 0);
      return;
    }
    if (video.paused) video.play().catch(() => {});
    else video.pause();
  });
  scrub.addEventListener('input', () => {
    const fr = Number(scrub.value);
    if (videoLoadedId !== currentCase.id || video.readyState < 2) {
      ensureVideoLoaded(false, fr);
    } else {
      video.pause();
      video.currentTime = fr / FPS;
    }
    clock.textContent = formatClock(fr, currentCase.frames);
  });
  prevBtn.addEventListener('click', () => {
    const fr = Math.max(0, currentFrame() - 1);
    video.pause();
    ensureVideoLoaded(false, fr);
    scrub.value = String(fr);
    clock.textContent = formatClock(fr, currentCase.frames);
  });
  nextBtn.addEventListener('click', () => {
    const fr = Math.min(currentCase.frames - 1, currentFrame() + 1);
    video.pause();
    ensureVideoLoaded(false, fr);
    scrub.value = String(fr);
    clock.textContent = formatClock(fr, currentCase.frames);
  });
  jumpBtn.addEventListener('click', () => {
    video.pause();
    const fr = currentCase.highlightFrame;
    ensureVideoLoaded(false, fr);
    scrub.value = String(fr);
    clock.textContent = formatClock(fr, currentCase.frames);
  });
  expandBtn.addEventListener('click', () => {
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else if (root.requestFullscreen) {
      root.requestFullscreen().catch(() => {});
    }
  });

  video.addEventListener('play', syncPlayState);
  video.addEventListener('pause', syncPlayState);
  video.addEventListener('seeked', () => { draw(); updateClock(); });
  video.addEventListener('timeupdate', () => { if (video.paused) { draw(); updateClock(); } });
  video.addEventListener('error', () => {
    notice.hidden = false;
    notice.textContent = 'Video unavailable. Inspect the native 2K crops below.';
  });

  // Matrix overview lightbox binding
  const matrixLink = document.getElementById('baselineMatrixOverview');
  if (matrixLink) {
    matrixLink.addEventListener('click', e => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      const img = matrixLink.querySelector('img');
      openLightbox(matrixLink.href, img ? img.alt : 'Baseline comparison matrix', 'TaoMate-RefVSR — Baseline Comparison Matrix (5 Cases)');
    });
  }

  new ResizeObserver(() => draw()).observe(stage);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && !video.paused) video.pause();
  });

  // Initialize
  setMode('grid');
  selectCase(CASES[0]);
})();
