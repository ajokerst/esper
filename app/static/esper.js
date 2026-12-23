/* Esper — Blade Runner style photo enhancer. */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const el = {
    screen: $('screen'), view: $('view'), grid: $('grid'), scan: $('scan'),
    empty: $('empty'), drop: $('drop'), banner: $('banner'), photoName: $('photoName'),
    roZoom: $('roZoom'), roX: $('roX'), roY: $('roY'), roStatus: $('roStatus'),
    talk: $('talk'), listen: $('listen'), meterBar: $('meterBar'), heard: $('heard'),
    cmdForm: $('cmdForm'), cmd: $('cmd'), log: $('log'), tray: $('tray'),
    strip: $('strip'), file: $('file'), sys: $('sys'),
    swAi: $('swAi'), swTint: $('swTint'), swGrid: $('swGrid'), swSound: $('swSound'),
    compare: $('compare'), model: $('model'), modelDesc: $('modelDesc'), strengthRow: $('strengthRow'),
    strength: $('strength'), strengthOut: $('strengthOut'), swDouble: $('swDouble'), exEst: $('exEst'),
    doubleHint: $('doubleHint'), exScale: $('exScale'), exFormat: $('exFormat'), exGo: $('exGo'),
    exProg: $('exProg'), exBar: $('exBar'), exText: $('exText'), findFace: $('findFace'),
    mirrorGo: $('mirrorGo'), mirrorFov: $('mirrorFov'), mirrorFovOut: $('mirrorFovOut'), swFlip: $('swFlip'),
    mirrorHint: $('mirrorHint'),
  };
  const vctx = el.view.getContext('2d');
  const gctx = el.grid.getContext('2d');

  const UNITS_W = 1000;      // grid units across the photo
  const MAX_ZOOM = 64;
  const TICK = 55;           // ms per motion step
  const AI_MIN_SCALE = 1.3;  // below this the screen shows fewer pixels than the photo has
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------ prefs
  const prefs = {
    ai: true, tint: true, grid: true, sound: true, lastPhoto: null,
    model: null, strength: 0.5, double: false, mirrorFov: 70, mirrorFlip: false,
  };
  try { Object.assign(prefs, JSON.parse(localStorage.getItem('esper.prefs') || '{}')); } catch (_) { /* storage blocked */ }
  const savePrefs = () => { try { localStorage.setItem('esper.prefs', JSON.stringify(prefs)); } catch (_) { /* ignore */ } };

  // ------------------------------------------------------------ state
  const state = {
    photo: null,          // {id, name, width, height}
    img: null,            // decoded HTMLImageElement
    view: { cx: 500, cy: 375, z: 1 },
    history: [],
    overlay: null,        // AI-enhanced region {bmp, ux, uy, uw, uh, key, reveal}
    photos: [],
    compare: false,       // showing the original instead of the AI version
    models: [],
  };

  // ------------------------------------------------------------ geometry
  const imgUnitsH = () => (state.photo ? UNITS_W * state.photo.height / state.photo.width : 750);
  const cssSize = () => ({ w: el.screen.clientWidth || 1, h: el.screen.clientHeight || 1 });
  const baseScale = () => { const { w, h } = cssSize(); return Math.min(w / UNITS_W, h / imgUnitsH()); };
  function visible(v = state.view) {
    const { w, h } = cssSize();
    const s = baseScale() * v.z;
    return { vw: w / s, vh: h / s, s };
  }
  function clampView(v) {
    const z = Math.min(MAX_ZOOM, Math.max(1, v.z));
    const H = imgUnitsH();
    // At full frame the photo is always centred. Zoomed in, any point on the
    // photo can sit under the crosshair (like the film), even near an edge.
    if (z <= 1.0001) return { cx: UNITS_W / 2, cy: H / 2, z: 1 };
    return { cx: Math.min(UNITS_W, Math.max(0, v.cx)), cy: Math.min(H, Math.max(0, v.cy)), z };
  }
  function screenToUnits(px, py, v = state.view) {
    const { w, h } = cssSize();
    const { s } = visible(v);
    return { x: v.cx + (px - w / 2) / s, y: v.cy + (py - h / 2) / s };
  }
  /** Visible part of the photo, in grid units. */
  function visibleImageRect(v = state.view) {
    const { vw, vh } = visible(v);
    const x0 = Math.max(0, v.cx - vw / 2), y0 = Math.max(0, v.cy - vh / 2);
    const x1 = Math.min(UNITS_W, v.cx + vw / 2), y1 = Math.min(imgUnitsH(), v.cy + vh / 2);
    return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  }

  // ------------------------------------------------------------ drawing
  let dirty = false;
  const markDirty = () => { if (!dirty) { dirty = true; requestAnimationFrame(draw); } };

  function fitCanvas(c) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { w, h } = cssSize();
    const W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    return dpr;
  }

  function draw() {
    dirty = false;
    const dpr = fitCanvas(el.view);
    fitCanvas(el.grid);
    const { w, h } = cssSize();
    vctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    vctx.fillStyle = '#000';
    vctx.fillRect(0, 0, w, h);
    gctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    gctx.clearRect(0, 0, w, h);
    updateReadout();
    if (!state.img) return;

    const v = state.view;
    const { s } = visible();
    const toX = (u) => (u - v.cx) * s + w / 2;
    const toY = (u) => (u - v.cy) * s + h / 2;
    const k = state.photo.width / UNITS_W;    // source pixels per unit
    const r = visibleImageRect();
    if (r.w > 0 && r.h > 0) {
      // Blocky pixels when zoomed past the photo's real resolution, like the film.
      vctx.imageSmoothingEnabled = (s / k) * dpr < 2.5;
      vctx.imageSmoothingQuality = 'high';
      vctx.drawImage(state.img, r.x * k, r.y * k, r.w * k, r.h * k,
        toX(r.x), toY(r.y), r.w * s, r.h * s);
    }

    const o = state.overlay;
    if (o && o.photoId === state.photo.id && !state.compare) {
      const dx = toX(o.ux), dy = toY(o.uy), dw = o.uw * s, dh = o.uh * s;
      vctx.imageSmoothingEnabled = true;
      if (o.reveal >= 1) {
        vctx.drawImage(o.bmp, dx, dy, dw, dh);
      } else {
        const frac = Math.max(0, o.reveal);
        const sh = o.bmp.height * frac;
        if (sh > 0) vctx.drawImage(o.bmp, 0, 0, o.bmp.width, sh, dx, dy, dw, dh * frac);
        const ly = dy + dh * frac;
        vctx.fillStyle = 'rgba(190,235,255,0.9)';
        vctx.fillRect(dx, ly - 1, dw, 2);
        vctx.fillStyle = 'rgba(127,214,255,0.18)';
        vctx.fillRect(dx, ly - 14, dw, 14);
      }
    }
    if (prefs.grid) drawGrid(w, h, s, toX, toY);
    if (flash) {
      gctx.strokeStyle = 'rgba(255,179,71,0.95)';
      gctx.lineWidth = 2;
      for (const [a, b, c, d] of flash.boxes || []) gctx.strokeRect(toX(a), toY(b), (c - a) * s, (d - b) * s);
      for (const [cx, cy, r] of flash.circles || []) {
        gctx.beginPath(); gctx.arc(toX(cx), toY(cy), r * s, 0, Math.PI * 2); gctx.stroke();
      }
    }
  }

  function niceStep(minUnits) {
    const steps = [0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500];
    return steps.find((st) => st >= minUnits) || 500;
  }

  function drawGrid(w, h, s, toX, toY) {
    const step = niceStep(90 / s);
    const H = imgUnitsH();
    const r = visibleImageRect();
    gctx.lineWidth = 1;
    gctx.font = '11px "Share Tech Mono", monospace';
    gctx.textBaseline = 'top';
    const xa = Math.ceil(r.x / step) * step, ya = Math.ceil(r.y / step) * step;
    const top = Math.max(0, toY(0)), bottom = Math.min(h, toY(H));
    const left = Math.max(0, toX(0)), right = Math.min(w, toX(UNITS_W));
    const label = (text, x, y) => {
      const tw = gctx.measureText(text).width;
      gctx.fillStyle = 'rgba(2,8,12,0.72)';
      gctx.fillRect(x - 2, y - 1, tw + 5, 14);
      gctx.fillStyle = 'rgba(160,225,255,0.95)';
      gctx.fillText(text, x, y);
    };
    gctx.strokeStyle = 'rgba(127,214,255,0.22)';
    gctx.beginPath();
    for (let u = xa; u <= r.x + r.w + 1e-6; u += step) {
      const x = Math.round(toX(u)) + 0.5;
      gctx.moveTo(x, top); gctx.lineTo(x, bottom);
    }
    for (let u = ya; u <= r.y + r.h + 1e-6; u += step) {
      const y = Math.round(toY(u)) + 0.5;
      gctx.moveTo(left, y); gctx.lineTo(right, y);
    }
    gctx.stroke();
    for (let u = xa; u <= r.x + r.w + 1e-6; u += step) {
      const x = Math.round(toX(u)) + 0.5;
      if (x > left + 30 && x < right - 24) label(fmtGrid(u, step), x + 3, top + 4);
    }
    for (let u = ya; u <= r.y + r.h + 1e-6; u += step) {
      const y = Math.round(toY(u)) + 0.5;
      if (y > top + 20 && y < bottom - 16) label(fmtGrid(u, step), left + 4, y + 3);
    }
    // Crosshair with brackets at screen centre.
    const cx = Math.round(w / 2) + 0.5, cy = Math.round(h / 2) + 0.5;
    gctx.strokeStyle = 'rgba(255,179,71,0.9)';
    gctx.lineWidth = 1.5;
    gctx.beginPath();
    gctx.moveTo(cx - 22, cy); gctx.lineTo(cx - 7, cy); gctx.moveTo(cx + 7, cy); gctx.lineTo(cx + 22, cy);
    gctx.moveTo(cx, cy - 22); gctx.lineTo(cx, cy - 7); gctx.moveTo(cx, cy + 7); gctx.lineTo(cx, cy + 22);
    const b = 36, l = 9;
    for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      gctx.moveTo(cx + sx * b, cy + sy * (b - l)); gctx.lineTo(cx + sx * b, cy + sy * b); gctx.lineTo(cx + sx * (b - l), cy + sy * b);
    }
    gctx.stroke();
  }
  const fmtGrid = (u, step) => (step < 1 ? u.toFixed(1) : String(Math.round(u)));

  function updateReadout() {
    const v = state.view;
    el.roZoom.textContent = v.z.toFixed(1).padStart(5, '0');
    el.roX.textContent = v.cx.toFixed(1).padStart(6, '0');
    el.roY.textContent = v.cy.toFixed(1).padStart(6, '0');
  }

  // ------------------------------------------------------------ status, log, banner
  let bannerTimer;
  function banner(text, ms = 1800, err = false) {
    el.banner.textContent = text;
    el.banner.classList.toggle('err', err);
    el.banner.classList.add('show');
    clearTimeout(bannerTimer);
    bannerTimer = setTimeout(() => el.banner.classList.remove('show'), ms);
  }
  function setStatus(text) { el.roStatus.textContent = text; }
  function log(text, cls = 'sys') {
    const p = document.createElement('p');
    p.className = cls;
    p.textContent = text;
    el.log.appendChild(p);
    while (el.log.childElementCount > 120) el.log.firstChild.remove();
    el.log.scrollTop = el.log.scrollHeight;
  }

  // ------------------------------------------------------------ sound
  const sound = {
    ctx: null,
    ensure() {
      if (!prefs.sound) return null;
      try {
        if (!this.ctx) this.ctx = new (window.AudioContext || window.webkitAudioContext)();
        if (this.ctx.state === 'suspended') this.ctx.resume();
      } catch (_) { return null; }
      return this.ctx;
    },
    blip(freq, dur, vol = 0.03, type = 'square', when = 0) {
      const ctx = this.ensure(); if (!ctx) return;
      const t = ctx.currentTime + when;
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = type; o.frequency.value = freq;
      g.gain.setValueAtTime(vol, t);
      g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
      o.connect(g).connect(ctx.destination);
      o.start(t); o.stop(t + dur + 0.02);
    },
    tick() { this.blip(2400, 0.012, 0.018); },
    ok() { this.blip(990, 0.05, 0.03); this.blip(1480, 0.07, 0.03, 'square', 0.06); },
    err() { this.blip(180, 0.18, 0.05, 'sawtooth'); },
    whir() {
      const ctx = this.ensure(); if (!ctx) return () => {};
      const o = ctx.createOscillator(), lfo = ctx.createOscillator(), lg = ctx.createGain();
      const f = ctx.createBiquadFilter(), g = ctx.createGain();
      o.type = 'sawtooth'; o.frequency.value = 95;
      lfo.frequency.value = 7; lg.gain.value = 18;
      f.type = 'lowpass'; f.frequency.value = 700;
      g.gain.value = 0.0001; g.gain.exponentialRampToValueAtTime(0.02, ctx.currentTime + 0.15);
      lfo.connect(lg).connect(o.frequency);
      o.connect(f).connect(g).connect(ctx.destination);
      o.start(); lfo.start();
      return () => {
        const t = ctx.currentTime;
        g.gain.cancelScheduledValues(t); g.gain.setValueAtTime(g.gain.value, t);
        g.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
        o.stop(t + 0.25); lfo.stop(t + 0.25);
      };
    },
    print() {
      const ctx = this.ensure(); if (!ctx) return;
      const len = Math.floor(ctx.sampleRate * 0.04);
      const buf = ctx.createBuffer(1, len, ctx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / len);
      for (let i = 0; i < 12; i++) {
        const src = ctx.createBufferSource(), g = ctx.createGain(), f = ctx.createBiquadFilter();
        f.type = 'bandpass'; f.frequency.value = 2200; g.gain.value = 0.06;
        src.buffer = buf; src.connect(f).connect(g).connect(ctx.destination);
        src.start(ctx.currentTime + i * 0.12);
      }
    },
  };

  // ------------------------------------------------------------ motion
  let motionToken = 0;
  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

  function animateTo(target, ms) {
    const from = { ...state.view };
    const to = clampView(target);
    const token = motionToken;
    cancelEnhanceTimer();
    if (reducedMotion || ms <= 0) { state.view = to; markDirty(); return Promise.resolve(true); }
    const n = Math.max(2, Math.round(ms / TICK));
    return new Promise((resolve) => {
      let i = 0;
      const step = () => {
        if (token !== motionToken) return resolve(false);
        i += 1;
        const e = ease(i / n);
        const z = from.z * Math.pow(to.z / from.z, e);
        state.view = clampView({ cx: from.cx + (to.cx - from.cx) * e, cy: from.cy + (to.cy - from.cy) * e, z });
        markDirty();
        if (i % 2 === 0) sound.tick();
        if (i >= n) { state.view = to; markDirty(); return resolve(true); }
        setTimeout(step, TICK);
      };
      step();
    });
  }

  function pushHistory() {
    const last = state.history[state.history.length - 1];
    const v = state.view;
    if (last && last.cx === v.cx && last.cy === v.cy && last.z === v.z) return;
    state.history.push({ ...v });
    if (state.history.length > 60) state.history.shift();
  }

  // ------------------------------------------------------------ command queue
  let queueGen = 0;
  let chain = Promise.resolve();

  function stopAll(quiet = false) {
    queueGen += 1;
    motionToken += 1;
    chain = Promise.resolve();
    if (!quiet) { setStatus('HOLD'); sound.ok(); }
    scheduleEnhance(150);
  }

  function enqueue(action) {
    const gen = queueGen;
    chain = chain.then(() => (gen === queueGen ? exec(action) : null)).catch((e) => {
      log(String(e && e.message || e), 'err');
    });
  }

  function runActions(actions) {
    if (!actions || !actions.length) return;
    actions.forEach((a, i) => {
      if (a.action === 'stop') { if (i === 0) stopAll(); return; }
      if (a.action === 'mirror') { lookThroughMirror(); return; }
      if (a.action === 'compare') { setCompare(a.on == null ? !state.compare : a.on, true); return; }
      enqueue(a);
    });
  }

  const DIR_NAME = (a) => (a.dx > 0 ? 'RIGHT' : a.dx < 0 ? 'LEFT' : a.dy < 0 ? 'UP' : 'DOWN');
  const n1 = (x) => (Math.round(x * 10) / 10).toString();

  async function exec(a) {
    if (a.action === 'unknown') {
      banner('COMMAND NOT RECOGNIZED', 1800, true);
      log(`Not recognized: “${a.text}”`, 'err');
      sound.err();
      return;
    }
    if (!state.img) { banner('NO PHOTO LOADED', 1600, true); sound.err(); return; }
    const v = state.view;
    const { vw, s } = visible();
    switch (a.action) {
      case 'enhance': {
        pushHistory();
        const z = Math.min(MAX_ZOOM, v.z * 2);
        const tx = a.x ?? v.cx, ty = a.y ?? v.cy;
        if (z === v.z && a.x == null) { banner('MAXIMUM MAGNIFICATION'); return; }
        setStatus(a.x != null ? `ENHANCE ${n1(tx)} TO ${n1(ty)}` : 'ENHANCE');
        const ok = await animateTo({ cx: tx, cy: ty, z }, 1100);
        if (ok) scheduleEnhance(0);
        return;
      }
      case 'center': {
        pushHistory();
        setStatus(a.x != null ? `CENTER ${n1(a.x)} ${n1(a.y)}` : 'CENTER');
        if (a.x == null) return;
        const dist = Math.hypot(a.x - v.cx, a.y - v.cy) * s;
        const ok = await animateTo({ cx: a.x, cy: a.y, z: v.z }, clamp(dist * 4, 500, 2600));
        if (ok) scheduleEnhance(0);
        return;
      }
      case 'track': {
        pushHistory();
        const amt = a.amount ?? vw * 0.25;
        setStatus(`TRACK ${n1(amt)} ${DIR_NAME(a)}`);
        const target = clampView({ cx: v.cx + a.dx * amt, cy: v.cy + a.dy * amt, z: v.z });
        if (Math.abs(target.cx - v.cx) < 0.01 && Math.abs(target.cy - v.cy) < 0.01) {
          banner('EDGE OF FRAME'); sound.err(); return;
        }
        const dist = Math.hypot(target.cx - v.cx, target.cy - v.cy) * s;
        const ok = await animateTo(target, clamp(dist * 6, 700, 3400));
        if (ok) scheduleEnhance(0);
        return;
      }
      case 'pull_back': {
        pushHistory();
        setStatus('PULL BACK');
        const ok = await animateTo({ cx: v.cx, cy: v.cy, z: v.z / Math.pow(2, a.steps || 1) }, 900);
        if (ok) scheduleEnhance(0);
        return;
      }
      case 'back': {
        const prev = state.history.pop();
        if (!prev) { banner('NOTHING TO GO BACK TO'); return; }
        setStatus('GO BACK');
        const ok = await animateTo(prev, 900);
        if (ok) scheduleEnhance(0);
        return;
      }
      case 'reset': {
        pushHistory();
        setStatus('FULL FRAME');
        const ok = await animateTo({ cx: UNITS_W / 2, cy: imgUnitsH() / 2, z: 1 }, 1000);
        if (ok) scheduleEnhance(0);
        return;
      }
      case 'find_face':
        await findFace();
        return;
      case 'hardcopy':
        await hardcopy();
        return;
      default:
        log(`Unhandled action ${a.action}`, 'err');
    }
  }
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

  // ------------------------------------------------------------ AI enhancement
  // The server enhances the photo in fixed, cached tiles; the screen asks for
  // whatever part is visible. Same spot + same settings = same pixels.
  let enhanceTimer = null, enhanceAbort = null, enhanceSeq = 0, stopWhir = null;
  const CLIENT_ID = Math.random().toString(36).slice(2, 12);

  function cancelEnhanceTimer() { clearTimeout(enhanceTimer); enhanceTimer = null; }
  function scheduleEnhance(delay = 350) {
    cancelEnhanceTimer();
    enhanceTimer = setTimeout(requestEnhance, delay);
  }
  function setSearching(on) {
    el.scan.classList.toggle('searching', on);
    if (on && !stopWhir) stopWhir = sound.whir();
    if (!on && stopWhir) { stopWhir(); stopWhir = null; }
  }

  const settings = () => ({
    model: prefs.model, strength: prefs.strength, double: prefs.double,
  });
  const settingsKey = () => JSON.stringify(settings());
  function currentRequest() {
    if (!state.photo) return null;
    const r = visibleImageRect();
    if (r.w <= 0 || r.h <= 0) return null;
    const k = state.photo.width / UNITS_W;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { s } = visible();
    const drawnPx = r.w * s * dpr;
    const srcW = r.w * k;
    return {
      rect: r,
      need: drawnPx / srcW,
      body: { photo_id: state.photo.id, x: r.x * k, y: r.y * k, w: r.w * k, h: r.h * k,
        target_w: Math.round(clamp(drawnPx, 16, 2400)), ...settings() },
      key: [state.photo.id, r.x, r.y, r.w, r.h].map((n) => (typeof n === 'number' ? n.toFixed(2) : n)).join('|')
        + settingsKey(),
    };
  }

  function fmtDur(sec) {
    if (sec == null || !isFinite(sec)) return '';
    if (sec < 1) return 'under a second';
    if (sec < 60) return `~${Math.max(1, Math.round(sec))} s`;
    if (sec < 3600) {
      const m = Math.floor(sec / 60), r = Math.round((sec % 60) / 5) * 5;
      return r ? `~${m} min ${r} s` : `~${m} min`;
    }
    return `~${Math.floor(sec / 3600)} h ${Math.round((sec % 3600) / 60)} min`;
  }

  async function estimate(kind, body) {
    try {
      return await api('api/estimate', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ kind, [kind]: body }) });
    } catch (_) { return null; }
  }

  // Shows "LABEL · ~N s" in the status readout, counting down until stopped.
  let countdownTimer = null;
  function startCountdown(label, seconds) {
    clearInterval(countdownTimer);
    if (!seconds || seconds < 1.5) { setStatus(label); return; }
    const end = performance.now() + seconds * 1000;
    const tick = () => {
      const left = (end - performance.now()) / 1000;
      setStatus(left > 1 ? `${label} · ${fmtDur(left)}` : `${label} · ALMOST`);
    };
    tick();
    countdownTimer = setInterval(tick, 500);
  }
  function stopCountdown() { clearInterval(countdownTimer); countdownTimer = null; }

  async function postView(body, signal) {
    const res = await fetch('api/view', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
    });
    if (res.status === 409) return { stale: true };
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `Enhance failed (${res.status})`);
    let info = {};
    try { info = JSON.parse(res.headers.get('X-Esper') || '{}'); } catch (_) { /* ignore */ }
    return { info, blob: await res.blob() };
  }

  async function requestEnhance() {
    enhanceTimer = null;
    const req = currentRequest();
    if (!req || !prefs.ai || !prefs.model) return;
    if (req.need < AI_MIN_SCALE) {
      if (state.overlay) { state.overlay = null; markDirty(); }
      setStatus('READY');
      return;
    }
    if (state.overlay && state.overlay.key === req.key) return;
    if (enhanceAbort) enhanceAbort.abort();
    const ctrl = new AbortController();
    enhanceAbort = ctrl;
    const seq = ++enhanceSeq;
    setSearching(true);
    setStatus('ENHANCING');
    estimate('view', req.body).then((e) => {
      if (e && seq === enhanceSeq && enhanceAbort === ctrl && e.tiles) startCountdown('ENHANCING', e.seconds);
    });
    try {
      const r = await postView({ ...req.body, client: CLIENT_ID, seq }, ctrl.signal);
      if (seq === enhanceSeq) stopCountdown();
      if (r.stale || seq !== enhanceSeq) return;
      const bmp = await decodeBlob(r.blob);
      if (seq !== enhanceSeq) return;
      const i = r.info;
      state.overlay = { photoId: state.photo.id, key: req.key, bmp, ux: req.rect.x, uy: req.rect.y,
        uw: req.rect.w, uh: req.rect.h, reveal: reducedMotion || !i.tiles ? 1 : 0, info: i };
      setSearching(false);
      const passes = i.level === 2 ? '2 AI PASSES' : 'AI';
      if (i.level === 0) setStatus(state.photo.mirror ? 'MIRROR VIEW' : 'READY');
      else setStatus(i.native > 1.05 ? `×${req.need.toFixed(1)} · ${passes} + RESIZE` : `ENHANCED ×${req.need.toFixed(1)}`);
      if (i.tiles) log(`Enhanced ×${req.need.toFixed(1)} · ${i.tiles} new tile${i.tiles > 1 ? 's' : ''} in ${(i.ms / 1000).toFixed(1)}s`);
      revealOverlay(state.overlay);
      refreshExportEstimate();
    } catch (e) {
      if (e.name === 'AbortError') return;
      if (seq === enhanceSeq) {
        setSearching(false);
        setStatus('ENHANCE FAILED');
        log(String(e.message || e), 'err');
      }
    } finally {
      if (seq === enhanceSeq) { setSearching(false); enhanceAbort = null; }
    }
  }

  function invalidateEnhance() {
    state.overlay = null;
    if (enhanceAbort) enhanceAbort.abort();
    setSearching(false);
    markDirty();
    scheduleEnhance(150);
  }

  async function decodeBlob(blob) {
    if (window.createImageBitmap) return createImageBitmap(blob);
    const img = new Image();
    img.src = URL.createObjectURL(blob);
    await img.decode();
    return img;
  }

  function revealOverlay(o) {
    if (o.reveal >= 1) { markDirty(); sound.ok(); return; }
    const start = performance.now(), dur = 900;
    let lastTick = 0;
    const frame = (now) => {
      if (state.overlay !== o) return;
      o.reveal = Math.min(1, (now - start) / dur);
      markDirty();
      if (now - lastTick > 70) { sound.tick(); lastTick = now; }
      if (o.reveal < 1) requestAnimationFrame(frame); else sound.ok();
    };
    requestAnimationFrame(frame);
  }

  // ------------------------------------------------------------ before / after
  function setCompare(on, announce = false) {
    if (state.compare === on) return;
    state.compare = on;
    el.compare.setAttribute('aria-pressed', String(on));
    el.screen.classList.toggle('comparing', on);
    if (on) { banner('ORIGINAL', 60000); setStatus('ORIGINAL'); }
    else { el.banner.classList.remove('show'); setStatus(state.overlay ? 'ENHANCED' : 'READY'); }
    if (announce) log(on ? 'Showing the original' : 'Showing the enhanced version');
    markDirty();
  }

  // ------------------------------------------------------------ find face
  // Ask where the faces are around what's on screen, box them, and go to the
  // one nearest the crosshair. ENHANCE then upscales it like anything else.
  async function findFace() {
    const req = currentRequest();
    if (!req) { banner('NO PHOTO LOADED', 1600, true); return; }
    const gen = queueGen, photo = state.photo;
    setStatus('SEARCHING');
    setSearching(true);
    try {
      const d = await api('api/faces/find', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req.body) });
      if (gen !== queueGen || photo !== state.photo) return;   // stopped, or another photo opened
      if (!d.found) { banner('NO FACE FOUND', 2000, true); log('No face found in this view. Faces need to look roughly at the camera.'); setStatus('READY'); return; }
      flashBoxes(d.faces);
      banner('FACE FOUND', 2000);
      log(`Found ${d.found} face${d.found > 1 ? 's' : ''}; going to the one nearest the crosshair`);
      const k = state.photo.width / UNITS_W;
      const [x0, y0, x1, y1] = d.faces[0].box.map((v) => v / k);
      // Zoom so the face fills about 60% of the screen's height.
      const zoom = (cssSize().h * 0.6) / (baseScale() * (y1 - y0));
      pushHistory();
      setSearching(false);
      setStatus('FACE FOUND');
      const ok = await animateTo({ cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, z: zoom }, 1100);
      if (ok) scheduleEnhance(0);
    } catch (e) {
      setStatus('SEARCH FAILED');
      log(e.message, 'err');
    } finally { setSearching(false); }
  }

  let flash = null;
  function flashBoxes(list) {
    const k = state.photo.width / UNITS_W;
    flash = { boxes: list.map((f) => f.box.map((v) => v / k)), until: performance.now() + 2500 };
    markDirty();
    setTimeout(() => { flash = null; markDirty(); }, 2600);
  }

  // ------------------------------------------------------------ mirror mode
  // Find a round convex mirror near the crosshair, AI-enhance it, and trace
  // the reflection flat into a new photo. On a mirror view, re-running (new
  // angle or orientation) replaces it.
  let mirrorBusy = false;
  async function lookThroughMirror() {
    const req = currentRequest();
    if (!req) { banner('NO PHOTO LOADED', 1600, true); return; }
    if (mirrorBusy) return;
    mirrorBusy = true;
    el.mirrorGo.disabled = true;
    const onMirrorView = !!state.photo.mirror;
    const body = { ...req.body, double: false, fov: prefs.mirrorFov, flip: prefs.mirrorFlip,
      replace: onMirrorView ? state.photo.id : null };
    setSearching(true);
    setStatus('UNWARPING');
    if (!onMirrorView) {
      estimate('view', { ...req.body, double: false, native: true }).then((e) => {
        if (e && e.tiles && mirrorBusy) startCountdown('UNWARPING', e.seconds);
      });
    }
    try {
      const d = await api('api/mirror', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      stopCountdown();
      if (!onMirrorView) {
        const k = state.photo.width / UNITS_W;
        const [cx, cy, r] = d.circle;
        flash = { circles: [[(cx + 0.5) / k, (cy + 0.5) / k, r / k]], until: performance.now() + 1500 };
        markDirty();
        await new Promise((res) => setTimeout(res, 1200));
        flash = null;
      }
      if (d.guessed) banner('NO MIRROR EDGE FOUND · USED THE SCREEN', 2600, true);
      else banner('MIRROR VIEW', 1600);
      log(`Mirror ${d.guessed ? 'assumed' : 'found'} (radius ${d.circle[2].toFixed(1)} px); flattened at ${prefs.mirrorFov}°${prefs.mirrorFlip ? ', true orientation' : ''}`);
      await refreshPhotos();
      await openPhoto(d.photo.id);
    } catch (e) {
      stopCountdown();
      setStatus('UNWARP FAILED');
      log(e.message, 'err');
      banner('UNWARP FAILED', 2000, true);
    } finally {
      mirrorBusy = false;
      el.mirrorGo.disabled = false;
      setSearching(false);
    }
  }

  function applyMirrorUI() {
    el.mirrorFov.value = String(prefs.mirrorFov);
    el.mirrorFovOut.textContent = `${prefs.mirrorFov}°`;
    el.swFlip.setAttribute('aria-pressed', String(prefs.mirrorFlip));
    const mv = state.photo && state.photo.mirror;
    el.mirrorGo.textContent = mv ? 'RE-TRACE MIRROR VIEW' : 'LOOK THROUGH MIRROR';
    el.mirrorHint.classList.toggle('mirrornote', !!mv);
    el.mirrorHint.textContent = mv
      ? `Mirror view: already AI-enhanced (${(state.photo.ai_baked || {}).model || 'AI'}). AI ENHANCE adds nothing here; 2ND PASS runs the AI again. Change the angle or orientation to re-trace it.`
      : 'Put the crosshair on a round mirror. Esper finds its edge, AI-enhances it, then traces the reflection flat into a new photo.';
  }

  // ------------------------------------------------------------ hard copy
  // The real enhanced pixels for what's on screen, at full resolution.
  async function hardcopy() {
    const req = currentRequest();
    if (!req) return;
    setStatus('PRINTING');
    setSearching(true);
    const ai = prefs.ai && prefs.model;
    const body = { ...req.body, format: 'png', native: !!ai };
    if (!ai) body.target_w = Math.max(16, Math.round(req.body.w));   // original pixels, 1:1
    estimate('view', body).then((e) => { if (e && e.tiles) startCountdown('PRINTING', e.seconds); });
    try {
      const r = await postView(body);
      stopCountdown();
      const url = URL.createObjectURL(r.blob);
      const v = state.view;
      const stamp = `X ${v.cx.toFixed(1)}  Y ${v.cy.toFixed(1)}  ZM ${v.z.toFixed(1)}`;
      const name = `esper-hardcopy-x${Math.round(v.cx)}-y${Math.round(v.cy)}-zm${v.z.toFixed(1)}.png`;
      el.tray.innerHTML = '';
      const a = document.createElement('a');
      a.href = url; a.download = name; a.title = 'Save the hard copy';
      const img = document.createElement('img');
      img.src = url; img.alt = 'Hard copy';
      const cap = document.createElement('span');
      const what = ai ? (r.info.level === 2 ? '2 AI passes' : 'AI') : 'original pixels';
      cap.textContent = `${stamp}\n${r.info.width}×${r.info.height} · ${what} — tap to save`;
      a.append(img, cap);
      el.tray.append(a);
      el.tray.classList.add('has');
      sound.print();
      const dl = document.createElement('a');
      dl.href = url; dl.download = name; document.body.append(dl); dl.click(); dl.remove();
      setStatus('HARD COPY');
      log(`Hard copy: ${r.info.width}×${r.info.height} (${what})`);
    } catch (e) {
      stopCountdown();
      setStatus('PRINT FAILED');
      log(String(e.message || e), 'err');
    } finally {
      setSearching(false);
    }
  }

  // ------------------------------------------------------------ whole-photo export
  const SCALES = [[1, '1× · clean up only'], [2, '2×'], [3, '3×'], [4, '4×'], [8, '8× · 2 passes'], [16, '16× · 2 passes']];
  function fillScales() {
    const keep = Number(el.exScale.value) || 4;
    el.exScale.innerHTML = '';
    for (const [v, label] of SCALES) {
      if (v > 4 && !prefs.double) continue;
      const o = document.createElement('option');
      o.value = String(v); o.textContent = label;
      el.exScale.append(o);
    }
    el.exScale.value = SCALES.some(([v]) => v === keep) && (keep <= 4 || prefs.double) ? String(keep) : '4';
  }

  let exportTimer = null, exportRunning = false, estTimer = null;
  function exportBody() {
    return { photo_id: state.photo.id, scale: Number(el.exScale.value), format: el.exFormat.value, ...settings() };
  }
  // Estimate shown before saving; refreshed whenever a setting changes.
  let estSeq = 0;
  function refreshExportEstimate() {
    clearTimeout(estTimer);
    const mySeq = ++estSeq;
    if (state.photo && !exportRunning) { el.exEst.classList.remove('warn'); el.exEst.textContent = 'Estimating…'; }
    estTimer = setTimeout(async () => {
      if (!state.photo || !prefs.model || exportRunning) return;
      try {
        const e = await api('api/estimate', { method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ kind: 'export', export: exportBody() }) });
        if (mySeq !== estSeq) return;          // settings changed again meanwhile
        el.exEst.classList.remove('warn');
        el.exGo.disabled = false;
        const when = e.tiles ? fmtDur(e.seconds) : (e.seconds >= 1 ? fmtDur(e.seconds) : 'ready now');
        el.exEst.textContent = `${when} · ${e.width.toLocaleString()} × ${e.height.toLocaleString()} · about ${e.megabytes} MB`
          + (e.measured ? '' : ' · rough until first run');
      } catch (err) {
        if (mySeq !== estSeq) return;
        el.exEst.classList.add('warn');
        el.exEst.textContent = err.message;
        el.exGo.disabled = true;
      }
    }, 300);
  }

  async function startExport() {
    if (!state.photo) { banner('NO PHOTO LOADED', 1600, true); return; }
    clearTimeout(exportTimer);
    el.exGo.disabled = true;
    el.exProg.hidden = false;
    el.exBar.style.width = '0%';
    el.exText.textContent = 'Starting…';
    exportRunning = true;
    try {
      const job = await api('api/export', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ photo_id: state.photo.id, scale: Number(el.exScale.value), format: el.exFormat.value, ...settings() }) });
      log(`Saving whole photo at ${el.exScale.value}× (${job.name})`);
      pollExport(job.id);
    } catch (e) {
      exportRunning = false;
      el.exText.textContent = e.message;
      el.exGo.disabled = false;
      log(e.message, 'err');
    }
  }

  async function pollExport(id) {
    let j;
    try { j = await api(`api/export/${id}`); } catch (e) { el.exText.textContent = e.message; el.exGo.disabled = false; return; }
    const pct = j.total ? Math.round((100 * j.done) / j.total) : 0;
    el.exBar.style.width = `${j.status === 'done' ? 100 : pct}%`;
    if (j.status === 'done' || j.status === 'error') { exportRunning = false; refreshExportEstimate(); }
    if (j.status === 'done') {
      el.exGo.disabled = false;
      el.exText.innerHTML = '';
      const a = document.createElement('a');
      a.href = `api/export/${id}/file`; a.download = j.name;
      a.textContent = `${j.width}×${j.height} · ${(j.bytes / 1e6).toFixed(1)} MB in ${fmtDur(j.elapsed).replace('~', '')} — download again`;
      el.exText.append(a);
      a.click();
      sound.print();
      log(`Saved ${j.name}`);
      return;
    }
    if (j.status === 'error') {
      el.exGo.disabled = false;
      el.exText.textContent = j.error;
      log(j.error, 'err');
      return;
    }
    const left = j.eta != null ? ` · ${fmtDur(j.eta)} left` : '';
    const spent = j.elapsed ? ` · ${fmtDur(j.elapsed).replace('~', '')} so far` : '';
    el.exText.textContent = j.status === 'running' ? `Enhancing tiles ${j.done} / ${j.total}${left}${spent}` :
      j.status === 'finishing' ? `Resizing and saving${left}` : 'Queued…';
    exportTimer = setTimeout(() => pollExport(id), 700);
  }

  // ------------------------------------------------------------ photos
  async function api(path, opts) {
    const res = await fetch(path, opts);
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error(d.detail || d.error || `${res.status} ${res.statusText}`);
    }
    return res.json();
  }

  async function refreshPhotos() {
    try { state.photos = await api('api/photos'); } catch (e) { log(`Couldn't list photos: ${e.message}`, 'err'); return; }
    renderStrip();
  }

  function renderStrip() {
    el.strip.innerHTML = '';
    for (const p of state.photos) {
      const b = document.createElement('div');
      b.className = 'thumb' + (state.photo && state.photo.id === p.id ? ' on' : '');
      b.tabIndex = 0;
      b.setAttribute('role', 'button');
      b.setAttribute('aria-label', `Open ${p.name}`);
      b.title = p.name;
      const img = document.createElement('img');
      img.src = `api/photos/${p.id}/thumb`; img.alt = ''; img.loading = 'lazy';
      const x = document.createElement('button');
      x.className = 'x'; x.textContent = '✕'; x.setAttribute('aria-label', `Delete ${p.name}`);
      x.addEventListener('click', (e) => { e.stopPropagation(); deletePhoto(p); });
      b.append(img, x);
      b.addEventListener('click', () => openPhoto(p.id));
      b.addEventListener('keydown', (e) => { if (e.key === 'Enter') openPhoto(p.id); });
      el.strip.append(b);
    }
  }

  async function deletePhoto(p) {
    if (!confirm(`Delete “${p.name}” from Esper?`)) return;
    try {
      await api(`api/photos/${p.id}`, { method: 'DELETE' });
      if (state.photo && state.photo.id === p.id) clearPhoto();
      await refreshPhotos();
    } catch (e) { log(e.message, 'err'); }
  }

  function clearPhoto() {
    state.photo = null; state.img = null; state.overlay = null; state.history = [];
    el.empty.classList.remove('hidden');
    el.photoName.textContent = 'NO PHOTO LOADED';
    prefs.lastPhoto = null; savePrefs();
    markDirty();
  }

  async function openPhoto(id) {
    const meta = state.photos.find((p) => p.id === id);
    if (!meta) return;
    stopAll(true);
    setStatus('LOADING');
    setSearching(true);
    try {
      const img = new Image();
      img.decoding = 'async';
      img.src = `api/photos/${id}/image`;
      await img.decode();
      setCompare(false);
      state.photo = meta; state.img = img; state.overlay = null; state.history = [];
      state.view = clampView({ cx: UNITS_W / 2, cy: imgUnitsH() / 2, z: 1 });
      el.empty.classList.add('hidden');
      el.photoName.textContent = `${meta.name.toUpperCase()}  ·  ${meta.width}×${meta.height}`;
      prefs.lastPhoto = id; savePrefs();
      renderStrip();
      applyMirrorUI();
      refreshExportEstimate();
      setStatus('READY');
      log(`Loaded ${meta.name}`);
      markDirty();
    } catch (e) {
      setStatus('LOAD FAILED');
      log(`Couldn't open that photo: ${e.message || e}`, 'err');
    } finally { setSearching(false); }
  }

  async function uploadFile(file) {
    if (!file || !file.type.startsWith('image/')) { banner('NOT AN IMAGE', 1600, true); return; }
    setStatus('UPLOADING');
    setSearching(true);
    try {
      const fd = new FormData();
      fd.append('file', file, file.name || 'pasted.png');
      const meta = await api('api/photos', { method: 'POST', body: fd });
      await refreshPhotos();
      await openPhoto(meta.id);
    } catch (e) {
      setStatus('UPLOAD FAILED');
      log(e.message, 'err');
    } finally { setSearching(false); }
  }

  el.file.addEventListener('change', () => { if (el.file.files[0]) uploadFile(el.file.files[0]); el.file.value = ''; });
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => { if (hasFiles(e)) { dragDepth++; el.drop.classList.add('show'); } });
  window.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) el.drop.classList.remove('show'); });
  window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault(); dragDepth = 0; el.drop.classList.remove('show');
    uploadFile(e.dataTransfer.files[0]);
  });
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
  window.addEventListener('paste', (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((i) => i.type.startsWith('image/'));
    if (item) { e.preventDefault(); uploadFile(item.getAsFile()); }
  });

  // ------------------------------------------------------------ commands from text
  async function runText(text, fromVoice = false) {
    text = (text || '').trim();
    if (!text) return;
    if (!fromVoice) log(text.toUpperCase(), 'you');
    try {
      const d = await api('api/command', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) });
      runActions(d.actions);
    } catch (e) { log(e.message, 'err'); }
  }

  el.cmdForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const t = el.cmd.value;
    el.cmd.value = '';
    runText(t);
  });

  const LOCAL = {
    'enhance': [{ action: 'enhance' }],
    'pull back': [{ action: 'pull_back', steps: 1 }],
    'stop': [{ action: 'stop' }],
    'go back': [{ action: 'back' }],
    'full frame': [{ action: 'reset' }],
    'hard copy': [{ action: 'hardcopy' }],
    'track up': [{ action: 'track', dx: 0, dy: -1, amount: null }],
    'track down': [{ action: 'track', dx: 0, dy: 1, amount: null }],
    'track left': [{ action: 'track', dx: -1, dy: 0, amount: null }],
    'track right': [{ action: 'track', dx: 1, dy: 0, amount: null }],
  };
  function quick(cmd, btn) {
    log(cmd.toUpperCase(), 'you');
    runActions(LOCAL[cmd]);
    if (btn) { btn.classList.add('flash'); setTimeout(() => btn.classList.remove('flash'), 140); }
  }
  document.querySelectorAll('[data-cmd]').forEach((b) => b.addEventListener('click', () => quick(b.dataset.cmd, b)));

  // ------------------------------------------------------------ pointer on screen
  const pointers = new Map();
  let drag = null, pinch = null, clickTimer = null, lastClick = 0, wheelIdle = 0;

  el.screen.addEventListener('pointerdown', (e) => {
    if (!state.img) return;
    el.screen.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    if (pointers.size === 1) {
      drag = { x0: e.offsetX, y0: e.offsetY, view: { ...state.view }, moved: false };
    } else if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = { d0: Math.hypot(a.x - b.x, a.y - b.y), view: { ...state.view }, mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 } };
      drag = null;
    }
  });
  el.screen.addEventListener('pointermove', (e) => {
    if (!pointers.has(e.pointerId)) return;
    pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    if (pinch && pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      zoomAround(pinch.mid.x, pinch.mid.y, pinch.view.z * d / pinch.d0, pinch.view);
      return;
    }
    if (!drag) return;
    const dx = e.offsetX - drag.x0, dy = e.offsetY - drag.y0;
    if (!drag.moved && Math.hypot(dx, dy) < 5) return;
    if (!drag.moved) { drag.moved = true; stopAll(true); pushHistory(); }
    const { s } = visible(drag.view);
    state.view = clampView({ cx: drag.view.cx - dx / s, cy: drag.view.cy - dy / s, z: drag.view.z });
    markDirty();
    scheduleEnhance(400);
  });
  const endPointer = (e) => {
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId);
    if (pinch) { if (pointers.size < 2) { pinch = null; scheduleEnhance(250); } return; }
    if (drag && !drag.moved && e.type === 'pointerup') handleClick(e.offsetX, e.offsetY);
    drag = null;
  };
  el.screen.addEventListener('pointerup', endPointer);
  el.screen.addEventListener('pointercancel', endPointer);

  function handleClick(px, py) {
    const now = performance.now();
    const p = screenToUnits(px, py);
    if (now - lastClick < 300) {
      clearTimeout(clickTimer); lastClick = 0;
      log(`ENHANCE ${n1(p.x)} TO ${n1(p.y)}`, 'you');
      stopAll(true);
      runActions([{ action: 'enhance', x: p.x, y: p.y }]);
      return;
    }
    lastClick = now;
    clickTimer = setTimeout(() => {
      log(`CENTER ${n1(p.x)} ${n1(p.y)}`, 'you');
      stopAll(true);
      runActions([{ action: 'center', x: p.x, y: p.y }]);
    }, 280);
  }

  function zoomAround(px, py, z, base = state.view) {
    const p = screenToUnits(px, py, base);
    const nz = clamp(z, 1, MAX_ZOOM);
    const { w, h } = cssSize();
    const s = baseScale() * nz;
    state.view = clampView({ cx: p.x - (px - w / 2) / s, cy: p.y - (py - h / 2) / s, z: nz });
    markDirty();
    scheduleEnhance(400);
  }
  el.screen.addEventListener('wheel', (e) => {
    if (!state.img) return;
    e.preventDefault();
    const now = performance.now();
    if (now - wheelIdle > 600) { stopAll(true); pushHistory(); }
    wheelIdle = now;
    const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    zoomAround(e.offsetX, e.offsetY, state.view.z * Math.exp(-dy * 0.0016));
  }, { passive: false });

  new ResizeObserver(() => { state.view = clampView(state.view); markDirty(); scheduleEnhance(300); }).observe(el.screen);

  // ------------------------------------------------------------ voice capture
  const mic = {
    ctx: null, stream: null, rate: 48000,
    mode: null,            // 'ptt' | 'vad' while recording
    chunks: [], preroll: [], prerollLen: 0,
    win: [], winLen: 0, floor: 0.006, above: 0, silentMs: 0, voicedMs: 0, startedAt: 0,
    listening: false,
  };
  const WIN = 1024;

  async function ensureMic() {
    if (mic.stream) return true;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      banner('VOICE NEEDS HTTPS', 2600, true);
      log('Voice needs a secure page: open Esper through your Cloudflare address (https) or http://localhost.', 'err');
      return false;
    }
    try {
      mic.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
    } catch (e) {
      banner('MICROPHONE BLOCKED', 2600, true);
      log(`Microphone unavailable: ${e.message || e.name}`, 'err');
      return false;
    }
    mic.ctx = new (window.AudioContext || window.webkitAudioContext)();
    mic.rate = mic.ctx.sampleRate;
    const src = mic.ctx.createMediaStreamSource(mic.stream);
    const sink = mic.ctx.createGain(); sink.gain.value = 0; sink.connect(mic.ctx.destination);
    try {
      const code = `class Tap extends AudioWorkletProcessor { process(i) { const c = i[0] && i[0][0]; if (c) this.port.postMessage(c.slice(0)); return true; } } registerProcessor('esper-tap', Tap);`;
      const url = URL.createObjectURL(new Blob([code], { type: 'application/javascript' }));
      await mic.ctx.audioWorklet.addModule(url);
      const node = new AudioWorkletNode(mic.ctx, 'esper-tap');
      node.port.onmessage = (e) => onSamples(e.data);
      src.connect(node); node.connect(sink);
    } catch (_) {
      const node = mic.ctx.createScriptProcessor(2048, 1, 1);
      node.onaudioprocess = (e) => onSamples(new Float32Array(e.inputBuffer.getChannelData(0)));
      src.connect(node); node.connect(sink);
    }
    return true;
  }

  function onSamples(f32) {
    // Keep ~350 ms of pre-roll so the first syllable isn't clipped.
    mic.preroll.push(f32); mic.prerollLen += f32.length;
    while (mic.prerollLen - mic.preroll[0].length > mic.rate * 0.35) mic.prerollLen -= mic.preroll.shift().length;
    if (mic.mode) mic.chunks.push(f32);

    mic.win.push(f32); mic.winLen += f32.length;
    if (mic.winLen < WIN) return;
    let sum = 0, n = 0;
    for (const c of mic.win) for (let i = 0; i < c.length; i++) { sum += c[i] * c[i]; n++; }
    mic.win = []; mic.winLen = 0;
    const rms = Math.sqrt(sum / n);
    const winMs = (n / mic.rate) * 1000;
    el.meterBar.style.width = `${Math.min(100, Math.sqrt(rms) * 260)}%`;

    if (!mic.listening || mic.mode === 'ptt') return;
    const thr = Math.max(0.012, mic.floor * 3.5);
    if (!mic.mode) {
      if (rms < thr) { mic.floor = mic.floor * 0.99 + rms * 0.01; mic.above = 0; return; }
      mic.above += 1;
      if (mic.above >= 3) {
        mic.mode = 'vad'; mic.chunks = mic.preroll.slice(); mic.silentMs = 0; mic.voicedMs = 0;
        mic.startedAt = performance.now();
        el.talk.classList.add('rec');
      }
      return;
    }
    if (rms < thr * 0.7) mic.silentMs += winMs; else { mic.silentMs = 0; mic.voicedMs += winMs; }
    if (mic.silentMs > 650 || performance.now() - mic.startedAt > 7000) {
      const voiced = mic.voicedMs;
      finishRecording(voiced < 180);
    }
  }

  async function startPtt() {
    if (mic.mode === 'ptt') return;
    if (!(await ensureMic())) return;
    if (mic.ctx.state === 'suspended') await mic.ctx.resume();
    mic.mode = 'ptt'; mic.chunks = mic.preroll.slice(); mic.startedAt = performance.now();
    el.talk.classList.add('rec');
    el.heard.textContent = 'Listening…'; el.heard.classList.add('live');
  }
  function stopPtt() {
    if (mic.mode !== 'ptt') return;
    finishRecording(performance.now() - mic.startedAt < 250);
  }

  function finishRecording(discard) {
    const chunks = mic.chunks;
    mic.mode = null; mic.chunks = []; mic.above = 0;
    el.talk.classList.remove('rec');
    if (discard) { if (!mic.listening) { el.heard.textContent = 'Hold the button while you speak.'; el.heard.classList.remove('live'); } return; }
    sendVoice(encodeWav(chunks, mic.rate, 16000));
  }

  let voiceInFlight = 0;
  async function sendVoice(wav) {
    voiceInFlight++;
    el.talk.classList.add('busy');
    try {
      const fd = new FormData();
      fd.append('audio', wav, 'clip.wav');
      const res = await fetch('api/voice', { method: 'POST', body: fd });
      const d = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(d.error || d.detail || `Voice failed (${res.status})`);
      if (!d.text) { el.heard.textContent = 'Didn’t catch that.'; return; }
      el.heard.textContent = `“${d.text}”`; el.heard.classList.add('live');
      log(d.text.toUpperCase(), 'you');
      runActions(d.actions);
    } catch (e) {
      el.heard.textContent = 'Voice error — see log.';
      log(e.message, 'err');
    } finally {
      voiceInFlight--;
      if (!voiceInFlight) el.talk.classList.remove('busy');
    }
  }

  function encodeWav(chunks, rateIn, rateOut) {
    let len = 0;
    for (const c of chunks) len += c.length;
    const all = new Float32Array(len);
    let off = 0;
    for (const c of chunks) { all.set(c, off); off += c.length; }
    const ratio = rateIn / rateOut;
    const outLen = Math.floor(len / ratio);
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      // Average over the source window: cheap low-pass before decimating.
      const a = Math.floor(i * ratio), b = Math.min(len, Math.floor((i + 1) * ratio));
      let s = 0;
      for (let j = a; j < b; j++) s += all[j];
      const v = Math.max(-1, Math.min(1, s / Math.max(1, b - a)));
      pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    const buf = new ArrayBuffer(44 + pcm.length * 2);
    const dv = new DataView(buf);
    const w = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
    w(0, 'RIFF'); dv.setUint32(4, 36 + pcm.length * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
    dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, rateOut, true); dv.setUint32(28, rateOut * 2, true);
    dv.setUint16(32, 2, true); dv.setUint16(34, 16, true); w(36, 'data');
    dv.setUint32(40, pcm.length * 2, true);
    new Int16Array(buf, 44).set(pcm);
    return new Blob([buf], { type: 'audio/wav' });
  }

  el.talk.addEventListener('pointerdown', (e) => { e.preventDefault(); el.talk.setPointerCapture(e.pointerId); startPtt(); });
  el.talk.addEventListener('pointerup', stopPtt);
  el.talk.addEventListener('pointercancel', stopPtt);
  el.talk.addEventListener('contextmenu', (e) => e.preventDefault());

  el.listen.addEventListener('click', async () => {
    if (!mic.listening) {
      if (!(await ensureMic())) return;
      if (mic.ctx.state === 'suspended') await mic.ctx.resume();
      mic.listening = true;
      el.listen.setAttribute('aria-pressed', 'true');
      el.heard.textContent = 'Hands-free: just talk.'; el.heard.classList.add('live');
      log('Hands-free listening on');
    } else {
      mic.listening = false;
      if (mic.mode === 'vad') finishRecording(true);
      el.listen.setAttribute('aria-pressed', 'false');
      el.heard.textContent = 'Hands-free off.'; el.heard.classList.remove('live');
      log('Hands-free listening off');
    }
  });

  // ------------------------------------------------------------ keyboard
  const typing = () => document.activeElement && ['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName);
  window.addEventListener('keydown', (e) => {
    if (typing()) { if (e.key === 'Escape') document.activeElement.blur(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    if (k === ' ') { e.preventDefault(); if (!e.repeat) startPtt(); return; }
    if (e.repeat && !k.startsWith('Arrow')) return;
    const map = {
      ArrowUp: 'track up', ArrowDown: 'track down', ArrowLeft: 'track left', ArrowRight: 'track right',
      '+': 'enhance', '=': 'enhance', '-': 'pull back', _: 'pull back', Escape: 'stop',
      b: 'go back', B: 'go back', f: 'full frame', F: 'full frame', p: 'hard copy', P: 'hard copy',
    };
    if (k === 'g' || k === 'G') { toggle(el.swGrid, 'grid'); return; }
    if (k === 'c' || k === 'C') { if (!e.repeat) setCompare(true); return; }
    if (k === '/') { e.preventDefault(); el.cmd.focus(); return; }
    if (map[k]) {
      e.preventDefault();
      if (e.repeat) return;
      const btn = document.querySelector(`[data-cmd="${map[k]}"]`);
      quick(map[k], btn);
    }
  });
  window.addEventListener('keyup', (e) => {
    if (e.key === ' ') stopPtt();
    if (e.key === 'c' || e.key === 'C') setCompare(false);
  });
  window.addEventListener('blur', stopPtt);

  // ------------------------------------------------------------ switches
  function toggle(btn, key) {
    prefs[key] = !prefs[key];
    savePrefs();
    applySwitches();
    if (key === 'ai') {
      if (prefs.ai) scheduleEnhance(0);
      else { state.overlay = null; if (enhanceAbort) enhanceAbort.abort(); setSearching(false); markDirty(); }
    }
  }
  function applySwitches() {
    el.swAi.setAttribute('aria-pressed', String(prefs.ai));
    el.swTint.setAttribute('aria-pressed', String(prefs.tint));
    el.swGrid.setAttribute('aria-pressed', String(prefs.grid));
    el.swSound.setAttribute('aria-pressed', String(prefs.sound));
    el.screen.classList.toggle('tinted', prefs.tint);
    markDirty();
  }
  el.swAi.addEventListener('click', () => toggle(el.swAi, 'ai'));
  el.swTint.addEventListener('click', () => toggle(el.swTint, 'tint'));
  el.swGrid.addEventListener('click', () => toggle(el.swGrid, 'grid'));
  el.swSound.addEventListener('click', () => toggle(el.swSound, 'sound'));

  // ------------------------------------------------------------ enhancer settings
  function applyEnhancerUI() {
    const m = state.models.find((x) => x.id === prefs.model);
    el.model.value = prefs.model || '';
    el.modelDesc.textContent = m ? m.desc : '';
    el.strengthRow.hidden = !(m && m.strength);
    el.strength.value = String(prefs.strength);
    el.strengthOut.textContent = Number(prefs.strength).toFixed(2);
    el.swDouble.setAttribute('aria-pressed', String(prefs.double));
    el.doubleHint.hidden = !prefs.double;
    fillScales();
    refreshExportEstimate();
  }

  function changeSetting(key, value, immediate = true) {
    if (prefs[key] === value) return;
    prefs[key] = value;
    savePrefs();
    applyEnhancerUI();
    if (immediate) invalidateEnhance();
  }

  async function loadModels() {
    try {
      const d = await api('api/models');
      state.models = d.models;
      el.model.innerHTML = '';
      for (const m of d.models) {
        const o = document.createElement('option');
        o.value = m.id;
        o.textContent = m.available ? m.name : `${m.name} (file missing)`;
        o.disabled = !m.available;
        el.model.append(o);
      }
      const ok = (id) => d.models.some((m) => m.id === id && m.available);
      if (!ok(prefs.model)) prefs.model = ok(d.default.model) ? d.default.model : (d.models.find((m) => m.available)?.id || null);
      savePrefs();
      applyEnhancerUI();
      scheduleEnhance(0);
    } catch (e) {
      log(`Couldn't load the model list: ${e.message}`, 'err');
    }
  }

  el.model.addEventListener('change', () => changeSetting('model', el.model.value));
  // Sliders: update the label while dragging, re-enhance when let go.
  el.strength.addEventListener('input', () => { el.strengthOut.textContent = Number(el.strength.value).toFixed(2); });
  el.strength.addEventListener('change', () => changeSetting('strength', Number(el.strength.value)));
  el.swDouble.addEventListener('click', () => changeSetting('double', !prefs.double));
  el.exGo.addEventListener('click', startExport);
  el.findFace.addEventListener('click', () => enqueue({ action: 'find_face' }));
  el.mirrorGo.addEventListener('click', lookThroughMirror);
  el.mirrorFov.addEventListener('input', () => { el.mirrorFovOut.textContent = `${el.mirrorFov.value}°`; });
  el.mirrorFov.addEventListener('change', () => {
    prefs.mirrorFov = Number(el.mirrorFov.value); savePrefs(); applyMirrorUI();
    if (state.photo && state.photo.mirror) lookThroughMirror();
  });
  el.swFlip.addEventListener('click', () => {
    prefs.mirrorFlip = !prefs.mirrorFlip; savePrefs(); applyMirrorUI();
    if (state.photo && state.photo.mirror) lookThroughMirror();
  });
  el.exScale.addEventListener('change', refreshExportEstimate);
  el.exFormat.addEventListener('change', refreshExportEstimate);
  // Before/after: hold the button (or C), or say "compare".
  el.compare.addEventListener('pointerdown', (e) => { e.preventDefault(); el.compare.setPointerCapture(e.pointerId); setCompare(true); });
  el.compare.addEventListener('pointerup', () => setCompare(false));
  el.compare.addEventListener('pointercancel', () => setCompare(false));
  el.compare.addEventListener('keydown', (e) => { if (e.key === 'Enter') setCompare(!state.compare, true); });

  // ------------------------------------------------------------ system status
  async function pollStatus() {
    let next = 30000;
    try {
      const s = await api('api/status');
      const en = s.enhancer, vo = s.voice;
      const parts = [];
      if (en.error) { parts.push(`<span class="warn">AI ERROR: ${esc(en.error)}</span>`); }
      else if (!en.loaded) { parts.push('<span class="warn">AI LOADING…</span>'); next = 3000; }
      else parts.push(`<span class="ok">AI READY</span> · ${en.gpu ? esc(en.gpu) : '<span class="warn">CPU ONLY (slow)</span>'}`);
      if (vo.error) parts.push(`<span class="warn">VOICE ERROR: ${esc(vo.error)}</span>`);
      else if (vo.loading) { parts.push('<span class="warn">VOICE LOADING…</span>'); next = 3000; }
      else if (!vo.loaded) parts.push('VOICE STANDBY · loads on first use');
      else parts.push(`<span class="ok">VOICE READY</span> · ${esc(vo.model)} on ${esc(vo.device || '')}`);
      el.sys.innerHTML = parts.join('<br>');
    } catch (_) {
      el.sys.innerHTML = '<span class="warn">SERVER UNREACHABLE</span>';
      next = 5000;
    }
    setTimeout(pollStatus, next);
  }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // ------------------------------------------------------------ start
  applySwitches();
  applyEnhancerUI();
  applyMirrorUI();
  loadModels();
  log('ESPER READY. Try: “Enhance 224 to 176”, “Track 45 right”, “Stop”, “Compare”, “Pull back”, “Give me a hard copy.”');
  pollStatus();
  refreshPhotos().then(() => {
    const id = prefs.lastPhoto && state.photos.some((p) => p.id === prefs.lastPhoto) ? prefs.lastPhoto : state.photos[0]?.id;
    if (id) openPhoto(id);
  });
  markDirty();
})();
