/* Интерфейс карты PM2.5 Ташкента и размещения новых датчиков. */
(() => {
  'use strict';

  const FIELD_STOPS = [
    '#3b4cc0', '#5f8fd6', '#8fc9d8', '#cfe8b8',
    '#f7e58b', '#f7b267', '#e95f46', '#b40426'
  ];
  const VAR_STOPS = [
    '#0d0887', '#46039f', '#7201a8', '#9c179e', '#bd3786',
    '#d8576b', '#ed7953', '#fb9f3a', '#fdca26', '#f0f921'
  ];

  function hexToRgb(hex) {
    const h = hex.replace('#', '');
    return [
      parseInt(h.slice(0, 2), 16),
      parseInt(h.slice(2, 4), 16),
      parseInt(h.slice(4, 6), 16)
    ];
  }
  const FIELD_RGB = FIELD_STOPS.map(hexToRgb);
  const VAR_RGB = VAR_STOPS.map(hexToRgb);

  function sampleColor(t, palette) {
    const u = Math.max(0, Math.min(1, t));
    const pos = u * (palette.length - 1);
    const i = Math.min(palette.length - 2, Math.floor(pos));
    const f = pos - i;
    const a = palette[i], b = palette[i + 1];
    return [
      Math.round(a[0] + (b[0] - a[0]) * f),
      Math.round(a[1] + (b[1] - a[1]) * f),
      Math.round(a[2] + (b[2] - a[2]) * f)
    ];
  }

  function cssColorFor(value, min, max, palette) {
    const span = Math.abs(max - min) < 1e-12 ? 1 : max - min;
    const rgb = sampleColor((value - min) / span, palette);
    return `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
  }

  function paletteCss(stops) {
    return 'linear-gradient(90deg, ' + stops.map((c, i) => {
      const p = Math.round((i / (stops.length - 1)) * 100);
      return `${c} ${p}%`;
    }).join(', ') + ')';
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[ch]));
  }

  const $ = id => document.getElementById(id);

  const state = {
    meta: null,
    data: null,
    params: { k: 5, s: 5.75, lam: 0.001, refine: true },
    layer: 'field',
    showGreedy: false,
    stationMin: 0,
    stationMax: 1,
    map: null,
    overlay: null,
    overlayKey: null,
    stationLayer: null,
    newLayer: null,
    greedyLayer: null,
    stationMarkers: [],
    pointMarkers: [],
    token: 0,
    timer: null,
    refineTimer: null,
    greedyAbort: null,
    refineAbort: null
  };

  const SUP = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
  function superscript(s) {
    return String(s).split('').map(ch => SUP[ch] || ch).join('');
  }
  function fmtLam(v) {
    if (v >= 1e-3) return String(Number(v.toPrecision(4)));
    const [m, e] = v.toExponential(2).split('e');
    return `${m}×10${superscript(String(Number(e)))}`;
  }
  function fmtCompact(v) {
    if (v === 0) return '0';
    const av = Math.abs(v);
    if (av < 1e-3 || av >= 1e4) {
      const [m, e] = v.toExponential(2).split('e');
      return `${m}×10${superscript(String(Number(e)))}`;
    }
    return String(Number(v.toPrecision(3)));
  }
  function fmtSnapshot(snapshot) {
    const m = /daily_(\d{4})-(\d{2})-(\d{2})_(\d{4})-(\d{2})-(\d{2})/.exec(snapshot || '');
    if (!m) return snapshot || '';
    const d1 = Number(m[3]), m1 = Number(m[2]);
    const d2 = Number(m[6]), m2 = Number(m[5]);
    if (m1 === m2 && m[1] === m[4]) return `${d1}–${d2}.${String(m1).padStart(2, '0')}.${m[4]}`;
    return `${d1}.${m1}.${m[1]}–${d2}.${m2}.${m[4]}`;
  }
  function fmt2(v) { return Number.isFinite(v) ? v.toFixed(2) : '—'; }

  async function fetchJson(url, signal) {
    const r = await fetch(url, { signal, headers: { 'Accept': 'application/json' } });
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try {
        const j = await r.json();
        if (j && j.error) msg = j.error;
      } catch (_) { /* ignore */ }
      throw new Error(msg);
    }
    return r.json();
  }

  function setStatus(text, mode) {
    const box = $('map-status');
    const spinner = $('status-spinner');
    const label = $('status-text');
    if (!text) { box.classList.add('hidden'); return; }
    box.classList.remove('hidden', 'error', 'ok');
    if (mode === 'ok') box.classList.add('ok');
    else if (mode === 'error') box.classList.add('error');
    spinner.classList.toggle('on', mode === 'busy');
    label.textContent = text;
  }

  function setStatusError(err) {
    setStatus(err && err.message ? err.message : 'Ошибка расчёта', 'error');
  }

  // ------------------------------------------------------------ карта
  function initMap() {
    const map = L.map('map', {
      zoomControl: true,
      attributionControl: true,
      preferCanvas: true
    }).setView([41.3, 69.28], 12);

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);

    state.map = map;
    state.boundaryLayer = L.layerGroup().addTo(map);
    state.stationLayer = L.layerGroup().addTo(map);
    state.greedyLayer = L.layerGroup().addTo(map);
    state.newLayer = L.layerGroup().addTo(map);
    state.stationMarkers = [];
    renderBoundary();
    renderStations();
  }

  function renderBoundary() {
    if (!state.meta || !state.map || !state.boundaryLayer) return;
    state.boundaryLayer.clearLayers();
    const b = state.meta.boundary;
    if (!b || !b.coordinates) return;
    const polys = b.type === 'Polygon' ? [b.coordinates] : b.coordinates;
    for (const poly of polys) {
      const rings = poly.map(ring => ring.map(c => [c[1], c[0]]));
      L.polygon(rings, {
        color: '#38bdf8',
        weight: 1.4,
        opacity: 0.9,
        fill: false,
        dashArray: '4 4',
        interactive: false
      }).addTo(state.boundaryLayer);
    }
    state.boundaryLayer.eachLayer(l => { if (l.bringToFront) l.bringToFront(); });
  }

  function currentFieldDomain() {
    const d = state.data;
    if (!d || !d.field) {
      return { min: state.stationMin, max: state.stationMax };
    }
    return {
      min: Math.min(d.field.min, state.stationMin),
      max: Math.max(d.field.max, state.stationMax)
    };
  }

  function renderStations() {
    if (!state.meta || !state.map) return;
    const domain = currentFieldDomain();
    for (const st of state.meta.stations) {
      const color = cssColorFor(st.pm25, domain.min, domain.max, FIELD_RGB);
      const marker = L.circleMarker([st.lat, st.lon], {
        radius: 5,
        weight: 1.2,
        color: '#0f172a',
        fillColor: color,
        fillOpacity: 0.96
      });
      marker.bindTooltip(`${esc(st.name)}: ${st.pm25.toFixed(1)} мкг/м³`, {
        direction: 'top', sticky: true, opacity: 0.96
      });
      marker.bindPopup(
        `<b>${esc(st.name)}</b><br>` +
        `PM2.5: <b>${st.pm25.toFixed(2)}</b> мкг/м³<br>` +
        `${st.lat.toFixed(5)}, ${st.lon.toFixed(5)}`
      );
      marker.addTo(state.stationLayer);
      state.stationMarkers.push({ marker, station: st });
    }
  }

  function updateStationColors() {
    const domain = currentFieldDomain();
    for (const item of state.stationMarkers) {
      const color = cssColorFor(item.station.pm25, domain.min, domain.max, FIELD_RGB);
      item.marker.setStyle({ fillColor: color });
    }
  }

  function layerDomain(layer, type) {
    if (type === 'field') {
      return { min: Math.min(layer.min, state.stationMin), max: Math.max(layer.max, state.stationMax) };
    }
    const lo = Math.min(layer.min, 0);
    let hi = layer.max;
    if (!(hi > lo)) hi = lo + 1e-12;
    return { min: lo, max: hi };
  }

  function updateLegend() {
    const legend = $('legend');
    if (!state.data || state.layer === 'none') {
      legend.classList.add('hidden');
      return;
    }
    legend.classList.remove('hidden');
    const type = state.layer;
    const layer = state.data[type];
    const domain = layerDomain(layer, type);
    $('legend-title').textContent = type === 'field'
      ? 'PM2.5, мкг/м³'
      : 'Апостериорная дисперсия σ²(x)';
    $('legend-bar').style.background = paletteCss(type === 'field' ? FIELD_STOPS : VAR_STOPS);
    if (type === 'field') {
      $('legend-min').textContent = domain.min.toFixed(1);
      $('legend-max').textContent = domain.max.toFixed(1);
    } else {
      $('legend-min').textContent = fmtCompact(domain.min);
      $('legend-max').textContent = fmtCompact(domain.max);
    }
  }

  function renderOverlay() {
    if (!state.map) return;
    if (!state.data || state.layer === 'none') {
      if (state.overlay) {
        state.map.removeLayer(state.overlay);
        state.overlay = null;
      }
      state.overlayKey = null;
      updateLegend();
      return;
    }
    const type = state.layer;
    const layer = state.data[type];
    const key = type === 'field'
      ? `field|${state.data.s_km}|${state.data.lambda}`
      : `var|${state.data.s_km}|${state.data.lambda}|${state.data.k}|${state.data.refine.enabled}|${state.data.total_variance}`;

    updateLegend();
    if (state.overlay && state.overlayKey === key) return;

    if (state.overlay) {
      state.map.removeLayer(state.overlay);
      state.overlay = null;
    }

    const w = layer.width, h = layer.height;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(w, h);
    const data = img.data;
    const vals = layer.values;
    const palette = type === 'field' ? FIELD_RGB : VAR_RGB;
    const domain = layerDomain(layer, type);
    const span = Math.abs(domain.max - domain.min) < 1e-12 ? 1 : domain.max - domain.min;

    for (let row = 0; row < h; row++) {
      // значения приходят рядами с юга на север; строка 0 изображения — север
      const srcRow = h - 1 - row;
      const base = srcRow * w;
      for (let col = 0; col < w; col++) {
        const v = vals[base + col];
        const rgb = sampleColor((v - domain.min) / span, palette);
        const idx = (row * w + col) * 4;
        data[idx] = rgb[0];
        data[idx + 1] = rgb[1];
        data[idx + 2] = rgb[2];
        data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    clipCanvasToBoundary(ctx, layer, w, h);

    state.overlay = L.imageOverlay(
      canvas.toDataURL('image/png'),
      [[layer.lat_min, layer.lon_min], [layer.lat_max, layer.lon_max]],
      { opacity: type === 'field' ? 0.82 : 0.86, interactive: false }
    ).addTo(state.map);
    state.overlayKey = key;
    if (state.boundaryLayer) {
      state.boundaryLayer.eachLayer(l => { if (l.bringToFront) l.bringToFront(); });
    }
    if (state.stationLayer) {
      state.stationLayer.eachLayer(l => { if (l.bringToFront) l.bringToFront(); });
    }
  }

  function clipCanvasToBoundary(ctx, layer, w, h) {
    const b = state.meta && state.meta.boundary;
    if (!b || !b.coordinates) return;
    const polys = b.type === 'Polygon' ? [b.coordinates] : b.coordinates;
    const lonSpan = Math.abs(layer.lon_max - layer.lon_min) || 1;
    const latSpan = Math.abs(layer.lat_max - layer.lat_min) || 1;
    const px = lon => ((lon - layer.lon_min) / lonSpan) * w;
    const py = lat => ((layer.lat_max - lat) / latSpan) * h;
    ctx.save();
    ctx.beginPath();
    for (const poly of polys) {
      for (const ring of poly) {
        for (let i = 0; i < ring.length; i++) {
          const x = px(ring[i][0]), y = py(ring[i][1]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.closePath();
      }
    }
    ctx.globalCompositeOperation = 'destination-in';
    ctx.fillStyle = '#fff';
    ctx.fill('evenodd');
    ctx.restore();
  }

  function renderNewPoints() {
    if (!state.map) return;
    state.newLayer.clearLayers();
    state.greedyLayer.clearLayers();
    state.pointMarkers = [];
    if (!state.data) return;

    const refined = state.data.refine.enabled;
    state.data.points.forEach((p, i) => {
      const icon = L.divIcon({
        className: 'sensor-marker',
        html: `<div class="sensor-pin ${refined ? 'refined' : ''}">${p.index}</div>`,
        iconSize: [28, 28],
        iconAnchor: [14, 14],
        popupAnchor: [0, -14]
      });
      const marker = L.marker([p.lat, p.lon], { icon, zIndexOffset: 1000 }).addTo(state.newLayer);
      marker.bindPopup(
        `<b>Новый датчик №${p.index}</b><br>` +
        `${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}<br>` +
        `Ближайшая станция: ${esc(p.nearest_name)} (${p.nearest_km.toFixed(2)} км)` +
        (refined && state.data.greedy_points[i]
          ? `<br><span style="color:#94a3b8">жадно: ${state.data.greedy_points[i].lat.toFixed(4)}, ${state.data.greedy_points[i].lon.toFixed(4)}</span>`
          : '')
      );
      state.pointMarkers[i] = marker;
    });

    if (refined && state.showGreedy) {
      for (const p of state.data.greedy_points) {
        L.circleMarker([p.lat, p.lon], {
          radius: 5,
          color: '#67e8f9',
          weight: 1.7,
          fill: false,
          dashArray: '3 3',
          opacity: 0.9
        }).addTo(state.greedyLayer);
      }
    }
  }

  // ------------------------------------------------------------ UI
  function updateStats() {
    const d = state.data;
    if (!d) return;
    $('stat-rmse').textContent = fmt2(d.loo_rmse);
    $('stat-rmse').title = String(d.loo_rmse);
    $('stat-before').textContent = fmt2(d.total_variance_base);
    $('stat-after').textContent = fmt2(d.total_variance);
    $('stat-reduction').textContent = `${d.reduction_pct.toFixed(1)}%`;
    $('stat-after-sub').textContent = d.refine.enabled
      ? `k=${d.k}, L-BFGS-B`
      : `k=${d.k}, жадный выбор`;

    const dot = $('mode-dot');
    const text = $('mode-text');
    if (d.refine.enabled) {
      dot.className = 'mode-dot refined';
      const r = d.refine;
      const okNote = r.success ? '' : ' (лимит итераций)';
      text.textContent = `Точки уточнены L-BFGS-B${okNote}: Σσ² ${fmt2(r.obj_before)} → ${fmt2(r.obj_after)} (−${r.delta_pct.toFixed(2)}%)`;
      $('refined-legend').classList.remove('hidden');
    } else {
      dot.className = 'mode-dot greedy';
      text.textContent = `Жадный выбор: Σσ² = ${fmt2(d.greedy_total)} (${d.reduction_pct.toFixed(1)}% снижения)` +
        (state.params.refine ? ' · уточнение L-BFGS-B…' : '');
      $('refined-legend').classList.add('hidden');
    }
  }

  function drawCurve() {
    const d = state.data;
    const canvas = $('curve-canvas');
    if (!d) {
      const ctx0 = canvas.getContext('2d');
      ctx0.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    const W = Math.max(240, Math.floor(canvas.clientWidth || 330));
    const H = 132;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.height = H + 'px';
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const hist = d.history;
    const maxK = hist.length - 1;
    const ml = 34, mr = 10, mt = 10, mb = 20;
    const pw = W - ml - mr, ph = H - mt - mb;
    const yMax = Math.max(...hist) * 1.08 || 1;
    const yMin = 0;
    const xOf = i => ml + (i / maxK) * pw;
    const yOf = v => mt + (1 - (v - yMin) / (yMax - yMin)) * ph;

    // сетка и подписи
    ctx.font = '10px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    ctx.textBaseline = 'middle';
    for (let j = 0; j <= 3; j++) {
      const val = yMax * (1 - j / 3);
      const y = mt + (j / 3) * ph;
      ctx.strokeStyle = 'rgba(148,163,184,0.12)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ml, y);
      ctx.lineTo(W - mr, y);
      ctx.stroke();
      ctx.fillStyle = '#6f86a3';
      ctx.textAlign = 'right';
      ctx.fillText(fmtCompact(val), ml - 6, y);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const rawStep = Math.max(1, maxK / 5);
    const pow10 = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const tickStep = [1, 2, 5, 10].map(m => m * pow10).find(v => v >= rawStep) || pow10 * 10;
    const ticks = [];
    for (let t = 0; t <= maxK; t += tickStep) ticks.push(t);
    if (ticks[ticks.length - 1] !== maxK) {
      if (maxK - ticks[ticks.length - 1] < tickStep * 0.35) ticks.pop();
      ticks.push(maxK);
    }
    for (const tick of ticks) {
      ctx.fillStyle = '#6f86a3';
      ctx.fillText(String(tick), xOf(tick), H - mb + 6);
    }

    // область под кривой
    const grad = ctx.createLinearGradient(0, mt, 0, mt + ph);
    grad.addColorStop(0, 'rgba(56,189,248,0.22)');
    grad.addColorStop(1, 'rgba(56,189,248,0.01)');
    ctx.beginPath();
    ctx.moveTo(xOf(0), mt + ph);
    for (let i = 0; i <= maxK; i++) ctx.lineTo(xOf(i), yOf(hist[i]));
    ctx.lineTo(xOf(maxK), mt + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    // кривая
    ctx.beginPath();
    for (let i = 0; i <= maxK; i++) {
      const x = xOf(i), y = yOf(hist[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();

    // точки
    for (let i = 0; i <= maxK; i++) {
      ctx.beginPath();
      ctx.arc(xOf(i), yOf(hist[i]), i === d.k ? 4.3 : 2.2, 0, Math.PI * 2);
      ctx.fillStyle = i === d.k ? '#7dd3fc' : '#0ea5e9';
      ctx.fill();
      if (i === d.k) {
        ctx.strokeStyle = '#e0f2fe';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }

    // вертикаль текущего k
    ctx.strokeStyle = 'rgba(125,211,252,0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(xOf(d.k), mt);
    ctx.lineTo(xOf(d.k), mt + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    // уточнённая точка
    if (d.refine.enabled) {
      const x = xOf(d.k), y = yOf(d.total_variance);
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#fbbf24';
      ctx.fill();
      ctx.strokeStyle = '#fff7ed';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // подпись значения
    const yCur = yOf(d.refine.enabled ? d.total_variance : hist[d.k]);
    const xCur = xOf(d.k);
    const label = fmt2(d.refine.enabled ? d.total_variance : hist[d.k]);
    ctx.font = '700 10.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    const tw = ctx.measureText(label).width;
    let lx = xCur;
    if (lx + tw / 2 > W - mr) lx = W - mr - tw / 2;
    if (lx - tw / 2 < ml) lx = ml + tw / 2;
    let ly = yCur - 11;
    if (ly < mt + 7) ly = yCur + 13;
    ctx.fillStyle = 'rgba(8,15,30,0.85)';
    ctx.fillRect(lx - tw / 2 - 4, ly - 7, tw + 8, 14);
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, lx, ly);

    $('curve-caption').textContent =
      `Σσ²(0) = ${fmt2(d.total_variance_base)} → Σσ²(k=${d.k}) = ${fmt2(d.total_variance)} · снижение ${d.reduction_pct.toFixed(1)}%`;
  }

  function renderPoints() {
    const list = $('points-list');
    list.innerHTML = '';
    if (!state.data || !state.data.points.length) {
      const li = document.createElement('li');
      li.className = 'points-empty';
      li.textContent = state.data ? 'Нет точек' : 'Загрузка…';
      list.appendChild(li);
      return;
    }
    const refined = state.data.refine.enabled;
    for (const p of state.data.points) {
      const li = document.createElement('li');
      li.className = 'point-item';
      li.tabIndex = 0;
      const greedy = refined ? state.data.greedy_points[p.index - 1] : null;
      li.innerHTML =
        `<span class="point-num">${p.index}</span>` +
        `<span class="point-main">` +
          `<div class="point-coords">${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}</div>` +
          `<div class="point-near">${esc(p.nearest_name)} · <span class="point-dist">${p.nearest_km.toFixed(2)} км</span></div>` +
          (greedy
            ? `<div class="point-greedy">жадно: ${greedy.lat.toFixed(4)}, ${greedy.lon.toFixed(4)}</div>`
            : '') +
        `</span>`;
      const focus = () => {
        if (!state.map) return;
        state.map.setView([p.lat, p.lon], Math.max(state.map.getZoom(), 14), { animate: true });
        const marker = state.pointMarkers[p.index - 1];
        if (marker) marker.openPopup();
      };
      li.addEventListener('click', focus);
      li.addEventListener('keydown', ev => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          focus();
        }
      });
      list.appendChild(li);
    }
  }

  function applyState(data) {
    state.data = data;
    updateStats();
    drawCurve();
    updateStationColors();
    renderOverlay();
    renderNewPoints();
    renderPoints();
  }

  // ------------------------------------------------------------ запросы
  function abortPending() {
    if (state.greedyAbort) {
      state.greedyAbort.abort();
      state.greedyAbort = null;
    }
    if (state.refineAbort) {
      state.refineAbort.abort();
      state.refineAbort = null;
    }
    clearTimeout(state.timer);
    clearTimeout(state.refineTimer);
  }

  function triggerUpdate(delay) {
    abortPending();
    const myToken = ++state.token;
    const wait = delay || 0;
    if (wait > 0) {
      state.timer = setTimeout(() => runGreedy(myToken), wait);
    } else {
      runGreedy(myToken);
    }
  }

  async function runGreedy(myToken) {
    if (myToken !== state.token) return;
    const ctrl = new AbortController();
    state.greedyAbort = ctrl;
    const qs = new URLSearchParams({
      k: String(state.params.k),
      s: String(state.params.s),
      lam: String(state.params.lam),
      refine: '0'
    });
    setStatus('Считаем поле и жадный выбор…', 'busy');
    try {
      const data = await fetchJson('/api/state?' + qs.toString(), ctrl.signal);
      if (myToken !== state.token) return;
      state.greedyAbort = null;
      applyState(data);
      if (state.params.refine) {
        setStatus('Жадный выбор готов · уточняем L-BFGS-B…', 'busy');
        state.refineTimer = setTimeout(() => runRefine(myToken), 60);
      } else {
        setStatus(`Жадный выбор · Σσ² = ${fmt2(data.total_variance)} (${data.reduction_pct.toFixed(1)}%)`, 'ok');
      }
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (myToken === state.token) {
        state.greedyAbort = null;
        setStatusError(err);
      }
    }
  }

  async function runRefine(myToken) {
    if (myToken !== state.token || !state.params.refine) return;
    const ctrl = new AbortController();
    state.refineAbort = ctrl;
    const qs = new URLSearchParams({
      k: String(state.params.k),
      s: String(state.params.s),
      lam: String(state.params.lam),
      refine: '1'
    });
    setStatus('Уточняем координаты L-BFGS-B…', 'busy');
    try {
      const data = await fetchJson('/api/state?' + qs.toString(), ctrl.signal);
      if (myToken !== state.token) return;
      state.refineAbort = null;
      applyState(data);
      const r = data.refine;
      setStatus(
        `L-BFGS-B: Σσ² ${fmt2(r.obj_before)} → ${fmt2(r.obj_after)} (−${r.delta_pct.toFixed(2)}%)`,
        'ok'
      );
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      if (myToken === state.token) {
        state.refineAbort = null;
        setStatus('Уточнение L-BFGS-B не удалось: ' + (err.message || 'ошибка'), 'error');
      }
    }
  }

  // ------------------------------------------------------------ элементы управления
  function syncK(value) {
    const maxK = state.meta ? state.meta.k_max : 100000;
    const k = Math.max(1, Math.min(maxK, Math.round(Number(value) || 1)));
    state.params.k = k;
    $('k-range').value = String(k);
    $('k-number').value = String(k);
  }

  function syncS(value) {
    let s = Number(value);
    if (!Number.isFinite(s)) s = 5.75;
    s = Math.max(1, Math.min(100, s));
    s = Math.round(s * 10000) / 10000;
    state.params.s = s;
    $('s-range').value = String(s);
    $('s-number').value = String(s);
  }

  function syncLam(value) {
    let lam = Number(value);
    if (!Number.isFinite(lam) || lam <= 0) lam = 0.001;
    lam = Math.max(1e-8, Math.min(1, lam));
    state.params.lam = lam;
    const exp = Math.log10(lam);
    const slider = $('lam-range');
    slider.value = String(Math.max(Number(slider.min), Math.min(Number(slider.max), exp)));
    $('lam-number').value = String(Number(lam.toPrecision(6)));
    $('lam-readout').textContent = 'λ = ' + fmtLam(lam);
  }

  function syncControlsFromParams() {
    if (!state.meta) return;
    $('k-range').min = '1';
    $('k-range').max = String(state.meta.k_max);
    $('k-number').min = '1';
    $('k-number').max = String(state.meta.k_max);
    $('k-number').title = `1…${state.meta.k_max} (кандидатов в границах города)`;
    $('k-range').title = `1…${state.meta.k_max}`;
    $('s-range').min = String(state.meta.s_min);
    $('s-range').max = String(state.meta.s_max);
    $('s-number').min = String(state.meta.s_min);
    $('s-number').max = String(state.meta.s_max);
    $('lam-range').min = String(Math.log10(state.meta.lam_min));
    $('lam-range').max = String(Math.log10(state.meta.lam_max));
    $('lam-number').min = String(state.meta.lam_min);
    $('lam-number').max = String(state.meta.lam_max);
    $('refine-toggle').checked = !!state.params.refine;
    $('show-greedy').checked = !!state.showGreedy;
    syncK(state.params.k);
    syncS(state.params.s);
    syncLam(state.params.lam);
  }

  function onParamChanged(delay) {
    triggerUpdate(delay || 0);
  }

  function bindEvents() {
    $('k-range').addEventListener('input', ev => {
      syncK(ev.target.value);
      onParamChanged(120);
    });
    $('k-number').addEventListener('change', ev => {
      syncK(ev.target.value);
      onParamChanged(0);
    });

    $('s-range').addEventListener('input', ev => {
      syncS(ev.target.value);
      onParamChanged(450);
    });
    $('s-number').addEventListener('change', ev => {
      syncS(ev.target.value);
      onParamChanged(0);
    });

    $('lam-range').addEventListener('input', ev => {
      const exp = Number(ev.target.value);
      const lam = Math.pow(10, exp).toPrecision(4);
      syncLam(Number(lam));
      onParamChanged(450);
    });
    $('lam-number').addEventListener('change', ev => {
      syncLam(ev.target.value);
      onParamChanged(0);
    });

    $('refine-toggle').addEventListener('change', ev => {
      state.params.refine = ev.target.checked;
      onParamChanged(0);
    });
    $('show-greedy').addEventListener('change', ev => {
      state.showGreedy = ev.target.checked;
      renderNewPoints();
    });

    $('reset-btn').addEventListener('click', () => {
      if (!state.meta) return;
      state.params.k = state.meta.k_default;
      state.params.s = state.meta.s_default;
      state.params.lam = state.meta.lam_default;
      state.params.refine = true;
      syncControlsFromParams();
      onParamChanged(0);
    });

    $('layer-switch').addEventListener('click', ev => {
      const btn = ev.target.closest('button[data-layer]');
      if (!btn) return;
      state.layer = btn.dataset.layer;
      document.querySelectorAll('#layer-switch button').forEach(b => {
        b.classList.toggle('active', b === btn);
      });
      renderOverlay();
    });

    $('fit-btn').addEventListener('click', () => {
      if (!state.meta || !state.map) return;
      const b = state.meta.bounds;
      state.map.fitBounds([[b.lat_min, b.lon_min], [b.lat_max, b.lon_max]], { padding: [30, 30] });
    });

    let resizeTimer = null;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        drawCurve();
        if (state.map) state.map.invalidateSize();
      }, 120);
    });
  }

  async function init() {
    bindEvents();
    try {
      const meta = await fetchJson('/api/meta');
      state.meta = meta;
      const vals = meta.stations.map(s => s.pm25);
      state.stationMin = Math.min(...vals);
      state.stationMax = Math.max(...vals);
      $('snapshot-badge').textContent = 'Снимок ' + fmtSnapshot(meta.snapshot);
      $('stations-badge').textContent = `${meta.n_stations} станций`;

      state.params.k = meta.k_default;
      state.params.s = meta.s_default;
      state.params.lam = meta.lam_default;
      state.params.refine = true;

      initMap();
      syncControlsFromParams();
      const b = meta.bounds;
      state.map.fitBounds([[b.lat_min, b.lon_min], [b.lat_max, b.lon_max]], { padding: [30, 30] });
      $('legend').classList.add('hidden');
      triggerUpdate(0);
    } catch (err) {
      setStatusError(err);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
