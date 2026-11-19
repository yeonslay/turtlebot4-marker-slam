'use strict';
// Simulation board: polls /api/runs every second and draws one card per trial.

const $ = (id) => document.getElementById(id);
const scenes = new Map();   // run id -> scene geometry (fetched once)
const maps = new Map();     // run id -> {snapshot, canvas, meta}
const pending = new Set();
let latest = null;
let openId = null;
let openDetail = null;

const PHASE = {running: '진행 중', stalled: '기록 멈춤', waiting: '준비 중', finished: '종료'};
const KIND = {inspect: '면 관측', look: '제자리 둘러보기', frontier: '미탐색 경계', approach: '마커 접근',
  rgb_approach: 'RGB 후보 접근', rgb_reacquire: 'RGB 재관측', corridor: '통로 진행', detour: '우회'};
const STATE = {EXPLORE: '탐색', PLANNING: '계획', NAVIGATE: '이동', OBSERVE: '관측', SCAN: '회전', CANCELING: '취소',
  FINISHING: '종료 중', FINISHED: '종료', READY: '대기'};

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function fmt(value, digits = 0, unit = '') {
  return value === null || value === undefined || Number.isNaN(value) ? '—' : `${Number(value).toFixed(digits)}${unit}`;
}
function clock(seconds) {
  if (seconds === null || seconds === undefined) return '—';
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function json(url) {
  const response = await fetch(url, {cache: 'no-store'});
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

async function loadScene(id) {
  if (scenes.has(id) || pending.has('s' + id)) return;
  pending.add('s' + id);
  try { scenes.set(id, await json(`/api/scene?id=${id}`)); } catch (e) { /* not written yet */ }
  pending.delete('s' + id);
}

function parsePgm(buffer) {
  const bytes = new Uint8Array(buffer);
  let pos = 0;
  const fields = [];
  while (fields.length < 4) {
    while (bytes[pos] === 10 || bytes[pos] === 13 || bytes[pos] === 32 || bytes[pos] === 9) pos++;
    if (bytes[pos] === 35) { while (bytes[pos] !== 10) pos++; continue; }
    let token = '';
    while (pos < bytes.length && ![10, 13, 32, 9].includes(bytes[pos])) token += String.fromCharCode(bytes[pos++]);
    fields.push(token);
  }
  pos++;
  const width = Number(fields[1]); const height = Number(fields[2]);
  return {width, height, pixels: bytes.subarray(pos, pos + width * height)};
}

async function loadMap(id, snapshot) {
  const known = maps.get(id);
  if (!snapshot || (known && known.snapshot === snapshot) || pending.has('m' + id)) return;
  pending.add('m' + id);
  try {
    const response = await fetch(`/api/map?id=${id}`, {cache: 'no-store'});
    if (response.ok) {
      const resolution = Number(response.headers.get('X-Map-Resolution'));
      const origin = response.headers.get('X-Map-Origin').split(',').map(Number);
      const pgm = parsePgm(await response.arrayBuffer());
      const canvas = document.createElement('canvas');
      canvas.width = pgm.width; canvas.height = pgm.height;
      const ctx = canvas.getContext('2d');
      const image = ctx.createImageData(pgm.width, pgm.height);
      const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
      const free = hex(css('--floor')); const occupied = hex(css('--occupied'));
      for (let i = 0; i < pgm.pixels.length; i++) {
        const v = pgm.pixels[i]; const o = i * 4;
        const color = v === 0 ? occupied : v === 254 ? free : null;
        if (color) { image.data[o] = color[0]; image.data[o + 1] = color[1]; image.data[o + 2] = color[2]; image.data[o + 3] = 255; }
      }
      ctx.putImageData(image, 0, 0);
      maps.set(id, {snapshot: response.headers.get('X-Map-Snapshot'), canvas, resolution, origin, height: pgm.height});
    }
  } catch (e) { /* next poll retries */ }
  pending.delete('m' + id);
}

// ---------------------------------------------------------------- drawing
function view(canvas, scene) {
  const [xmin, xmax, ymin, ymax] = scene ? scene.bounds : [-10, 10, -6, 6];
  const pad = 0.5;
  const w = canvas.width; const h = canvas.height;
  const s = Math.min(w / (xmax - xmin + 2 * pad), h / (ymax - ymin + 2 * pad));
  const ox = (w - s * (xmax - xmin)) / 2; const oy = (h - s * (ymax - ymin)) / 2;
  return {s, X: (x) => ox + s * (x - xmin), Y: (y) => oy + s * (ymax - y), xmin, ymax, ox, oy,
    inv: (px, py) => [xmin + (px - ox) / s, ymax - (py - oy) / s]};
}

function drawSlam(ctx, v, map, frame) {
  if (!map || !frame) return;
  // Pixel (col,row) -> map (origin + res*col, origin + res*(H-row)) -> world -> canvas.
  const r = map.resolution; const [mx, my] = map.origin;
  const A = [[frame.a, frame.c], [frame.b, frame.d]];
  const P = [mx - frame.tx, my + r * map.height - frame.ty];
  const W0 = [A[0][0] * P[0] + A[0][1] * P[1], A[1][0] * P[0] + A[1][1] * P[1]];
  const u = [r * A[0][0], r * A[1][0]]; const w = [-r * A[0][1], -r * A[1][1]];
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.setTransform(v.s * u[0], -v.s * u[1], v.s * w[0], -v.s * w[1],
    v.s * W0[0] + v.ox - v.s * v.xmin, -v.s * W0[1] + v.oy + v.s * v.ymax);
  ctx.globalAlpha = 0.9;
  ctx.drawImage(map.canvas, 0, 0);
  ctx.restore();
}

function markerState(card, id) {
  if (card.approached.includes(id)) return 'approached';
  if (card.confirmed.includes(id)) return 'confirmed';
  return 'unseen';
}

function drawRun(canvas, card, scene, options = {}) {
  const ctx = canvas.getContext('2d');
  const v = view(canvas, scene);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const unit = canvas.width / 480;
  if (!scene) {
    ctx.fillStyle = css('--muted'); ctx.font = `${Math.max(12, 14 * unit)}px sans-serif`; ctx.textAlign = 'center';
    ctx.fillText('장면을 기다리는 중', canvas.width / 2, canvas.height / 2); ctx.textAlign = 'start';
    return v;
  }
  ctx.beginPath();
  scene.outline.forEach(([x, y], i) => (i ? ctx.lineTo(v.X(x), v.Y(y)) : ctx.moveTo(v.X(x), v.Y(y))));
  ctx.closePath();
  ctx.fillStyle = css(options.slam && maps.get(card.id) ? '--unknown' : '--floor');
  ctx.fill();
  if (options.slam) drawSlam(ctx, v, maps.get(card.id), card.frame);
  if (scene && options.truth) {
    ctx.lineWidth = Math.max(1.5, 2 * unit);
    ctx.strokeStyle = css('--wall');
    ctx.beginPath();
    scene.outline.forEach(([x, y], i) => (i ? ctx.lineTo(v.X(x), v.Y(y)) : ctx.moveTo(v.X(x), v.Y(y))));
    ctx.closePath(); ctx.stroke();
    for (const b of scene.boxes) {
      ctx.save();
      ctx.translate(v.X(b.x), v.Y(b.y)); ctx.rotate(-b.yaw);
      ctx.fillStyle = b.kind === 'chairs' ? '#426f9a' : b.kind === 'tables' ? '#ae9473' : css('--box');
      ctx.globalAlpha = options.slam ? 0.45 : (b.kind === 'tables' ? 0.55 : 1);
      ctx.fillRect(-b.sx * v.s / 2, -b.sy * v.s / 2, b.sx * v.s, b.sy * v.s);
      ctx.restore();
    }
  }
  // Path, light to dark with mission time, drawn in chunks.
  const path = card.path || [];
  if (path.length > 1) {
    const chunks = Math.min(24, path.length - 1);
    const c1 = [1, 3, 5].map((i) => parseInt(css('--path-1').slice(i, i + 2), 16));
    const c2 = [1, 3, 5].map((i) => parseInt(css('--path-2').slice(i, i + 2), 16));
    ctx.lineWidth = Math.max(1.5, 2 * unit); ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    for (let k = 0; k < chunks; k++) {
      const a = Math.floor(k * (path.length - 1) / chunks); const b = Math.floor((k + 1) * (path.length - 1) / chunks);
      const f = chunks > 1 ? k / (chunks - 1) : 1;
      ctx.strokeStyle = `rgb(${c1.map((c, i) => Math.round(c + (c2[i] - c) * f)).join(',')})`;
      ctx.beginPath(); ctx.moveTo(v.X(path[a][0]), v.Y(path[a][1]));
      for (let i = a + 1; i <= b; i++) ctx.lineTo(v.X(path[i][0]), v.Y(path[i][1]));
      ctx.stroke();
    }
  }
  if (options.goals) {
    ctx.font = `${Math.max(9, 10 * unit)}px sans-serif`; ctx.fillStyle = css('--text-2');
    options.goals.forEach((g, i) => {
      ctx.globalAlpha = 0.55;
      ctx.beginPath(); ctx.arc(v.X(g.x), v.Y(g.y), 2.5 * unit, 0, 2 * Math.PI); ctx.fillStyle = css('--goal'); ctx.fill();
      ctx.globalAlpha = 1; ctx.fillStyle = css('--text-2');
      ctx.fillText(String(i + 1), v.X(g.x) + 4 * unit, v.Y(g.y) - 4 * unit);
    });
  }
  // Markers: square on the face, tick toward the side it faces.
  if (scene) {
    ctx.font = `600 ${Math.max(10, 11 * unit)}px sans-serif`;
    for (const m of scene.markers) {
      const state = markerState(card, m.id);
      const x = v.X(m.x); const y = v.Y(m.y); const half = 5 * unit;
      ctx.lineWidth = Math.max(1.5, 2 * unit);
      ctx.strokeStyle = css('--unseen'); ctx.fillStyle = css(state === 'approached' ? '--approached' : '--confirmed');
      if (state === 'unseen') ctx.strokeRect(x - half, y - half, 2 * half, 2 * half);
      else ctx.fillRect(x - half, y - half, 2 * half, 2 * half);
      ctx.beginPath(); ctx.moveTo(x, y);
      ctx.lineTo(x - Math.cos(m.yaw) * 12 * unit, y + Math.sin(m.yaw) * 12 * unit);
      ctx.strokeStyle = css('--text-2'); ctx.lineWidth = Math.max(1, unit); ctx.stroke();
      ctx.fillStyle = css('--text');
      ctx.fillText(String(m.id), x + 7 * unit, y - 6 * unit);
    }
  }
  if (card.start) {
    ctx.beginPath(); ctx.arc(v.X(card.start.x), v.Y(card.start.y), 5 * unit, 0, 2 * Math.PI);
    ctx.lineWidth = Math.max(1.5, 2 * unit); ctx.strokeStyle = css('--text'); ctx.stroke();
  }
  if (card.goal) {
    const x = v.X(card.goal.x); const y = v.Y(card.goal.y); const r = 6 * unit;
    ctx.save(); ctx.translate(x, y); ctx.rotate(Math.PI / 4);
    ctx.fillStyle = css('--goal'); ctx.fillRect(-r / 1.6, -r / 1.6, r * 1.25, r * 1.25); ctx.restore();
    ctx.beginPath(); ctx.moveTo(x, y);
    ctx.lineTo(x + Math.cos(card.goal.yaw) * 16 * unit, y - Math.sin(card.goal.yaw) * 16 * unit);
    ctx.strokeStyle = css('--goal'); ctx.lineWidth = Math.max(1.5, 2 * unit); ctx.stroke();
  }
  if (card.pose) {
    const x = v.X(card.pose.x); const y = v.Y(card.pose.y); const a = -card.pose.yaw; const r = 9 * unit;
    ctx.beginPath();
    ctx.moveTo(x + Math.cos(a) * r, y + Math.sin(a) * r);
    ctx.lineTo(x + Math.cos(a + 2.5) * r * 0.75, y + Math.sin(a + 2.5) * r * 0.75);
    ctx.lineTo(x + Math.cos(a - 2.5) * r * 0.75, y + Math.sin(a - 2.5) * r * 0.75);
    ctx.closePath();
    ctx.fillStyle = css('--text'); ctx.fill();
    ctx.lineWidth = Math.max(1, 1.5 * unit); ctx.strokeStyle = css('--surface'); ctx.stroke();
  }
  return v;
}

// ---------------------------------------------------------------- cards
function chips(card) {
  const total = scenes.get(card.id) ? scenes.get(card.id).markers.length : '?';
  return [
    ['시뮬 시간', `${clock(card.sim_time)} / ${clock(card.duration)}`],
    ['실제 경과', clock(card.wall_time)],
    ['속도(실시간 대비)', card.rtf === null ? '—' : `×${card.rtf.toFixed(2)}`],
    ['마커 확정·접근', `${card.confirmed.length}·${card.approached.length} / ${total}`],
    ['주행 거리', fmt(card.path_m, 1, ' m')],
    ['상태', STATE[card.state] || card.state || '—'],
    ['현재 목표', card.goal ? (KIND[card.goal.kind] || card.goal.kind) : '—'],
    ['RGB로 인정된 면', card.camera_faces ?? '—'],
    ['범퍼 접촉', card.bumper_events],
  ];
}

function renderCard(card) {
  let node = document.querySelector(`.card[data-id="${card.id}"]`);
  if (!node) {
    node = el('article', {class: 'card', 'data-id': card.id, tabindex: '0', role: 'button',
      'aria-label': `${card.label} 자세히 보기`});
    node.innerHTML = `<div class="card-head"><div><h2></h2><p class="muted"></p></div><span class="badge"></span></div>
      <canvas class="map" width="960" height="576" role="img"></canvas><div class="bar"><span></span></div>
      <dl class="chips"></dl><p class="note"></p>`;
    node.addEventListener('click', () => openRun(card.id));
    node.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openRun(card.id); } });
  }
  node.querySelector('h2').textContent = card.label;
  node.querySelector('.card-head p').textContent = card.where;
  const badge = node.querySelector('.badge');
  badge.className = `badge ${card.phase}`;
  badge.textContent = PHASE[card.phase] || card.phase;
  node.querySelector('.bar span').style.width = `${Math.min(100, 100 * card.sim_time / card.duration)}%`;
  const list = node.querySelector('.chips');
  list.replaceChildren(...chips(card).map(([k, value]) => {
    const div = el('div'); div.append(el('dt', {}, k), el('dd', {}, String(value))); return div;
  }));
  const note = node.querySelector('.note');
  let text = '';
  if (card.final) text = `최종 평가: ${card.final.evaluation ?? '—'} (마커 ${card.final.markers ?? '—'}, 지도 ${card.final.map_passed ? '통과' : '미통과'})`;
  else if (card.start_abandoned) text = `시작하지 못했습니다${card.waiting_reason ? ` (마지막 응답: ${card.waiting_reason})` : ''}.`;
  else if (card.phase === 'stalled') text = `기록이 ${Math.round(card.updated_age)}초째 갱신되지 않습니다.`;
  else if (card.phase === 'waiting') {
    text = `시뮬레이터·미션 기동 중${card.waiting_for !== null && card.waiting_for !== undefined ? ` (${clock(card.waiting_for)})` : ''}`;
    if (card.waiting_reason) text += ` · 시작 요청 응답: ${card.waiting_reason}`;
  }
  else if (card.reason && card.phase === 'finished') text = `종료 사유: ${card.reason}`;
  if (card.bumper_events > 0) text = `범퍼 접촉 ${card.bumper_events}회. ` + text;
  note.textContent = text;
  note.className = card.bumper_events > 0 ? 'note alert' : 'note';
  node.querySelector('canvas').setAttribute('aria-label',
    `${card.label} 지도: 로봇 위치, 지나온 길 ${fmt(card.path_m, 1)} m, 마커 확정 ${card.confirmed.length}개`);
  return node;
}

function draw() {
  if (!latest) return;
  const slam = $('showSlam').checked; const truth = $('showTruth').checked;
  for (const card of latest.runs) {
    const node = document.querySelector(`.card[data-id="${card.id}"]`);
    if (node) drawRun(node.querySelector('canvas'), card, scenes.get(card.id), {slam, truth});
  }
  if (openId && openDetail) drawDetail();
}

async function poll() {
  try {
    latest = await json(`/api/runs?all=${$('showAll').checked ? 1 : 0}`);
    $('roots').textContent = `시험 폴더: ${latest.roots.join(', ')}`;
    const counts = {running: 0, stalled: 0, waiting: 0, finished: 0};
    latest.runs.forEach((c) => { counts[c.phase] = (counts[c.phase] || 0) + 1; });
    $('counts').replaceChildren(...Object.entries(counts).filter(([, n]) => n).map(([phase, n]) => {
      const span = el('span', {class: 'count'}); span.append(`${PHASE[phase]} `, el('b', {}, String(n))); return span;
    }));
    const grid = $('grid');
    const nodes = latest.runs.map(renderCard);
    grid.replaceChildren(...nodes);
    $('empty').hidden = latest.runs.length > 0;
    $('updated').textContent = `갱신 ${new Date().toLocaleTimeString('ko-KR')}`;
    latest.runs.forEach((c) => { loadScene(c.id); if ($('showSlam').checked) loadMap(c.id, c.snapshot); });
    if (openId) openDetail = await json(`/api/run?id=${openId}`).catch(() => openDetail);
    draw();
  } catch (e) {
    $('updated').textContent = `연결 실패: ${e.message}`;
  }
}

// ---------------------------------------------------------------- detail view
function openRun(id) {
  openId = id; openDetail = null;
  $('detail').showModal();
  json(`/api/run?id=${id}`).then((d) => { openDetail = d; drawDetail(); });
}
$('close').addEventListener('click', () => $('detail').close());
$('detail').addEventListener('close', () => { openId = null; openDetail = null; });

let bigView = null;
function drawDetail() {
  const d = openDetail; if (!d) return;
  const scene = scenes.get(d.id);
  $('detailTitle').textContent = d.label;
  $('detailWhere').textContent = `${d.where} · ${PHASE[d.phase] || d.phase}`;
  bigView = drawRun($('bigMap'), d, scene, {slam: $('showSlam').checked, truth: $('showTruth').checked, goals: d.goals});
  const stats = [
    ['시뮬 시간', `${clock(d.sim_time)} / ${clock(d.duration)}`], ['실제 경과', clock(d.wall_time)],
    ['속도(실시간 대비)', d.rtf === null ? '—' : `×${d.rtf.toFixed(2)}`], ['주행 거리', fmt(d.path_m, 1, ' m')],
    ['보낸 목표', d.goal_count], ['RGB 후보 활성화', d.rgb_activations ?? '—'],
    ['상태', STATE[d.state] || d.state || '—'], ['범퍼 접촉', d.bumper_events],
    ['선택 방식', d.policy || '—'], ['지도 좌표 변환', d.frame ? (d.frame.kind === 'measured' ? '평가 결과 기준' : '출발 자세 기준') : '—'],
  ];
  $('detailStats').replaceChildren(...stats.flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, String(v))]));
  const body = $('markerTable').querySelector('tbody');
  body.replaceChildren(...(scene ? scene.markers : []).map((m) => {
    const state = markerState(d, m.id);
    const label = {unseen: '발견 전', confirmed: '확정', approached: '접근 완료'}[state];
    const tr = el('tr');
    const cell = el('td'); cell.append(el('span', {class: `state-dot ${state}`}), label);
    tr.append(el('td', {}, String(m.id)), el('td', {}, m.on || '—'), cell,
      el('td', {}, d.confirmed_at[String(m.id)] !== undefined ? `${d.confirmed_at[String(m.id)]}초` : '—'));
    return tr;
  }));
  $('events').replaceChildren(...d.events.slice(-14).reverse().map((e) => el('li', {}, `${e.t}초 ${STATE[e.state] || e.state}`)));
  $('planning').replaceChildren(...Object.entries(d.planning || {}).filter(([, v]) => typeof v !== 'object')
    .slice(0, 30).flatMap(([k, v]) => [el('dt', {}, k), el('dd', {}, String(v))]));
  drawProgress(d.map_progress || [], d.duration);
}

function drawProgress(rows, duration) {
  const box = $('progressChart');
  if (!rows.length) { box.textContent = '아직 기록이 없습니다(30초마다 기록).'; return; }
  const W = 320; const H = 120; const L = 30; const B = 18; const T = 8; const R = 8;
  const x = (t) => L + (W - L - R) * t / duration; const y = (v) => T + (H - T - B) * (1 - v);
  const line = (key) => rows.filter((r) => r[key] !== null && r[key] !== undefined)
    .map((r, i) => `${i ? 'L' : 'M'}${x(r.t).toFixed(1)},${y(r[key]).toFixed(1)}`).join(' ');
  const last = rows[rows.length - 1];
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="SLAM 지도 진행: 바닥 ${Math.round(100 * (last.floor || 0))}%, 경계 ${Math.round(100 * (last.boundary || 0))}%">
    <line class="axis" x1="${L}" y1="${y(0)}" x2="${W - R}" y2="${y(0)}"/><line class="axis" x1="${L}" y1="${y(1)}" x2="${W - R}" y2="${y(1)}"/>
    <text x="${L - 4}" y="${y(1) + 3}" text-anchor="end">100%</text><text x="${L - 4}" y="${y(0) + 3}" text-anchor="end">0</text>
    <text x="${W - R}" y="${H - 4}" text-anchor="end">${clock(duration)}</text>
    <path d="${line('floor')}" fill="none" stroke="${css('--path-1')}" stroke-width="2"/>
    <path d="${line('boundary')}" fill="none" stroke="${css('--confirmed')}" stroke-width="2" stroke-dasharray="4 3"/>
    <text x="${L + 4}" y="${H - 4}">— 바닥 ${Math.round(100 * (last.floor || 0))}%   - - 경계 ${Math.round(100 * (last.boundary || 0))}%</text></svg>`;
}

$('bigMap').addEventListener('mousemove', (e) => {
  const d = openDetail; const scene = d && scenes.get(d.id);
  if (!bigView || !scene) return;
  const canvas = $('bigMap'); const rect = canvas.getBoundingClientRect();
  const px = (e.clientX - rect.left) * canvas.width / rect.width; const py = (e.clientY - rect.top) * canvas.height / rect.height;
  const [wx, wy] = bigView.inv(px, py);
  let text = `x ${wx.toFixed(2)} m, y ${wy.toFixed(2)} m`;
  const near = (list, r) => list.map((o) => [Math.hypot(o.x - wx, o.y - wy), o]).filter(([dist]) => dist < r).sort((a, b) => a[0] - b[0])[0];
  const marker = near(scene.markers, 0.6);
  const goal = near((d.goals || []).map((g, i) => ({...g, n: i + 1})), 0.35);
  if (marker) {
    const m = marker[1];
    text = `마커 ${m.id} · ${m.on || ''} · ${{unseen: '발견 전', confirmed: '확정', approached: '접근 완료'}[markerState(d, m.id)]}`;
  } else if (goal) {
    const g = goal[1];
    text = `목표 ${g.n} · ${KIND[g.kind] || g.kind} · ${g.t}초${g.policy ? ' · ' + g.policy : ''}`;
  }
  const tip = $('tip'); tip.hidden = false; tip.textContent = text;
  tip.style.left = `${Math.min(e.clientX - rect.left + 12, rect.width - 220)}px`;
  tip.style.top = `${e.clientY - rect.top + 12}px`;
});
$('bigMap').addEventListener('mouseleave', () => { $('tip').hidden = true; });

for (const id of ['showSlam', 'showTruth']) $(id).addEventListener('change', () => { if ($('showSlam').checked && latest) latest.runs.forEach((c) => loadMap(c.id, c.snapshot)); draw(); });
$('showAll').addEventListener('change', poll);
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { maps.clear(); poll(); });

poll();
setInterval(poll, 1000);
setInterval(draw, 2000);  // redraw when a scene or SLAM map arrives between polls
