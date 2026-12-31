// Arm-camera calibration page. Moves use the operator joint-move (collision-checked plan, speed factor, stop);
// captures and analysis use /api/operator/calibration and calib-* actions. Nothing here writes configuration files.
const $ = id => document.getElementById(id);
let runId = null, run = null, report = null, analysis = {state: 'idle'}, armState = null, opState = null, auto = null, saveTimer = null;
const poseStatus = new Map();   // pose index -> text

async function api(path, data) {
  const r = await fetch(path, {method: data === undefined ? 'GET' : 'POST', headers: data === undefined ? {} : {'Content-Type': 'application/json'},
    body: data === undefined ? undefined : JSON.stringify(data), cache: 'no-store', signal: AbortSignal.timeout(10000)});
  if (r.status === 401) { const e = Error('로봇 작업실에 로그인한 뒤 다시 열어 주세요.'); e.unauthorized = true; throw e; }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(d.error || ('요청 실패 ' + r.status));
  return d;
}
const post = (action, data = {}) => api('/api/operator/' + action, data);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const fmt = v => (Math.round(v * 10) / 10).toFixed(1);
const live = () => { const a = armState; return a && a.connected && a.age < .7 && Array.isArray(a.joints_deg) ? a.joints_deg.slice() : null; };
const limits = () => (armState && Array.isArray(armState.limits_deg) && armState.limits_deg.length === 6) ? armState.limits_deg : Array.from({length: 6}, () => [-180, 180]);
const clampQ = q => q.map((v, k) => Math.max(limits()[k][0] + 2, Math.min(limits()[k][1] - 2, v)));
const speed = () => Number($('speed').value) || 1;
function note(text, bad = false) { $('auto-status').textContent = text; $('auto-status').classList.toggle('bad', bad); }

// ---- live state
async function pollLive() {
  try {
    const [s, o] = await Promise.all([api('/api/state'), api('/api/operator/state')]);
    armState = s.arm; opState = o; renderChecks(s, o);
  } catch (e) { if (e.unauthorized) { note(e.message, true); } }
  finally { setTimeout(pollLive, 800); }
}
function chip(id, ok, text) { $(id).textContent = text; $(id).className = 'badge ' + (ok ? 'good' : 'bad'); }
function renderChecks(s, o) {
  const a = s.arm || {}, sel = (o.connections || {}).selected || {}, camAge = (s.age || {}).color;
  const items = [
    ['PiPER 연결', !!sel.piper], ['관절 피드백', a.connected === true && a.age < .7], ['팔 정지 (1초 이상)', !!a.capture_ready],
    ['카메라 연결', !!sel.camera], ['카메라 영상', Number.isFinite(camAge) && camAge < 1.5], ['진행 중인 팔 작업 없음', !(o.task || {}).busy]];
  $('checks').innerHTML = items.map(([t, ok]) => `<span class="check ${ok ? 'ok' : 'no'}">${ok ? '✓' : '·'} ${t}</span>`).join('');
  chip('arm-chip', a.connected === true && a.age < .7, a.connected ? `팔 ${a.age < .7 ? '연결됨' : '피드백 지연'}` : '팔 연결 대기');
  chip('cam-chip', !!sel.camera && Number.isFinite(camAge) && camAge < 1.5, sel.camera ? '카메라 연결됨' : '카메라 연결 대기');
  updateButtons();
}
function updateButtons() {
  const has = !!run, busy = !!auto, task = !!(opState && (opState.task || {}).busy);
  $('pose-suggest').disabled = !has || busy; $('pose-add').disabled = !has || busy || !live(); $('pose-clear').disabled = !has || busy || !run.poses.length;
  $('auto-start').disabled = !has || busy || task || !run.poses.length || !live(); $('auto-stop').disabled = !busy;
  $('cap-now').disabled = !has || busy || task; $('analyze').disabled = !has || busy || analysis.state === 'running' || (run && run.captures.length < 3);
  document.querySelectorAll('[data-act]').forEach(b => b.disabled = busy || task || (b.dataset.act !== 'del' && !live()));
}

// ---- runs
async function loadRuns(select) {
  const d = await api('/api/operator/calibration');
  $('run-select').innerHTML = '<option value="">— 선택 —</option>' + d.runs.map(r => `<option value="${r.id}">${r.name} · 촬영 ${r.captures}${r.analyzed ? ' · 분석됨' : ''}</option>`).join('');
  const want = select || (() => { try { return localStorage.getItem('calib-run'); } catch { return null; } })();
  if (want && d.runs.some(r => r.id === want)) { $('run-select').value = want; await openRun(want); }
}
async function openRun(id) {
  runId = id || null; try { if (id) localStorage.setItem('calib-run', id); } catch {}
  if (!runId) { run = null; report = null; render(); return; }
  const d = await api('/api/operator/calibration/' + runId); run = d.run; report = d.report; analysis = d.analysis || {state: 'idle'}; render();
}
async function refreshRun() { if (runId) { const d = await api('/api/operator/calibration/' + runId); run = d.run; report = d.report; analysis = d.analysis || analysis; render(); } }
$('run-select').onchange = e => openRun(e.target.value).catch(err => note(err.message, true));
$('run-new').onclick = async () => { try { const d = await post('calib-new', {}); await loadRuns(d.run); note('새 캘리브레이션을 만들었습니다. 자세를 넣으세요.'); } catch (e) { note(e.message, true); } };

// ---- poses
function render() {
  $('run-badge').textContent = run ? run.name : '실행 없음'; $('run-badge').className = 'badge ' + (run ? 'good' : '');
  renderPoses(); renderCaptures(); renderReport(); updateButtons();
}
function renderPoses() {
  const rows = $('pose-rows'); $('pose-count').textContent = `${run ? run.poses.length : 0}개`;
  if (!run || !run.poses.length) { rows.innerHTML = `<tr><td colspan="10" class="muted">${run ? '‘추천 자세 넣기’나 ‘현재 자세 추가’를 누르세요.' : '새 캘리브레이션을 만들거나 고른 뒤 자세를 넣으세요.'}</td></tr>`; return; }
  rows.innerHTML = run.poses.map((p, i) => `<tr data-i="${i}" class="${auto && auto.index === i ? 'active' : ''}"><td>${i + 1}</td>
    <td><input class="pose-label" value="${p.label.replace(/"/g, '&quot;')}" aria-label="${i + 1}번 자세 이름"></td>
    ${p.joints_deg.map((v, k) => `<td><input class="pose-q" type="number" step="0.5" data-k="${k}" value="${fmt(v)}" aria-label="${i + 1}번 자세 J${k + 1}"></td>`).join('')}
    <td class="pose-state">${poseStatus.get(i) || '대기'}</td>
    <td class="pose-btns"><button data-act="move" type="button">이동</button><button data-act="shot" type="button">이동+촬영</button><button data-act="del" type="button" aria-label="${i + 1}번 자세 삭제">✕</button></td></tr>`).join('');
  rows.querySelectorAll('tr[data-i]').forEach(tr => {
    const i = Number(tr.dataset.i);
    tr.querySelector('.pose-label').onchange = e => { run.poses[i].label = e.target.value || `자세 ${i + 1}`; savePoses(); };
    tr.querySelectorAll('.pose-q').forEach(inp => inp.onchange = () => { const v = Number(inp.value); if (Number.isFinite(v)) { run.poses[i].joints_deg[Number(inp.dataset.k)] = v; savePoses(); } });
    tr.querySelector('[data-act=move]').onclick = () => runOne(i, false);
    tr.querySelector('[data-act=shot]').onclick = () => runOne(i, true);
    tr.querySelector('[data-act=del]').onclick = () => { run.poses.splice(i, 1); poseStatus.clear(); savePoses(true); };
  });
}
function savePoses(now = false) {
  clearTimeout(saveTimer);
  const send = async () => { try { await post('calib-poses', {run: runId, poses: run.poses}); } catch (e) { note(e.message, true); } };
  if (now) { send(); renderPoses(); updateButtons(); } else saveTimer = setTimeout(send, 400);
}
$('pose-add').onclick = () => { const q = live(); if (!q) return; run.poses.push({label: `자세 ${run.poses.length + 1}`, joints_deg: q.map(v => Math.round(v * 2) / 2)}); savePoses(true); };
$('pose-clear').onclick = () => { if (confirm('자세 목록을 모두 지울까요? (촬영은 남습니다)')) { run.poses = []; poseStatus.clear(); savePoses(true); } };
$('pose-suggest').onclick = () => {
  const base = (armState && armState.reference && armState.reference.joints_deg) || live();
  if (!base) { note('기본 자세나 현재 자세를 알 수 없습니다.', true); return; }
  const v = (label, d) => ({label, joints_deg: clampQ(base.map((x, k) => x + (d[k] || 0))).map(x => Math.round(x * 2) / 2)});
  // diverse but camera-friendly: base yaw both ways, wrist rolls both ways, more/less look-down, a longer reach
  // J1 limited to +15/-12 deg: beyond that link2 meets the basket front margin at the folded default (CAD check 2026-11-25)
  run.poses.push(v('기본 자세', []), v('J1 +15°', [15]), v('J1 −12°', [-12]), v('손목 돌림 +', [0, 0, 0, 35, 0, 35]), v('손목 돌림 −', [0, 0, 0, -35, 0, -35]),
                 v('더 숙이기', [0, 0, 0, 0, 15]), v('덜 숙이기', [0, 0, 0, 0, -15]), v('팔 뻗기', [0, 12, -12]), v('기본 자세 (반복)', []));
  savePoses(true); note('추천 자세 9개를 넣었습니다. 충돌하는 자세는 이동할 때 경로 검사에서 거절되니, 값을 조금 바꿔 주세요.');
};

// ---- moves (operator joint-move) and captures
async function waitTask(timeoutS = 240) {
  const t0 = Date.now(); let seenBusy = false;
  while (Date.now() - t0 < timeoutS * 1000) {
    if (auto && auto.stop) throw Error('중지했습니다.');
    const o = await api('/api/operator/state'); opState = o; const t = o.task || {};
    if (t.busy) { seenBusy = true; note(`${auto ? `[${auto.index + 1}/${run.poses.length}] ` : ''}${t.message || '이동 중'}`); }
    else if (seenBusy || Date.now() - t0 > 3000) { if (t.success === false) throw Error(t.message || '이동 실패'); return t; }
    await sleep(400);
  }
  throw Error('이동이 너무 오래 걸립니다.');
}
async function moveTo(q) { await post('joint-move', {joints_deg: q.map(v => Math.round(v * 100) / 100), speed_factor: speed()}); await waitTask(); }
async function goPose(i) {
  const q = clampQ(run.poses[i].joints_deg);
  // always arrive from the same side: J1 and the wrist (J4-J6). J2/J3 are preloaded by gravity, and lowering them
  // by 3 deg pushes link2 into the basket margin at the folded default pose.
  if ($('approach').checked) { poseStatus.set(i, '접근 중'); renderPoses(); await moveTo(clampQ(q.map((v, j) => [0, 3, 4, 5].includes(j) ? v - 3 : v))); }
  poseStatus.set(i, '이동 중'); renderPoses(); await moveTo(q);
}
async function shoot(label) {
  const settle = Math.max(1, Math.min(10, Number($('settle').value) || 2));
  await sleep(settle * 1000);
  const d = await post('calib-capture', {run: runId, label}); await refreshRun(); return d;
}
async function runOne(i, capture) {
  auto = {index: i, stop: false}; updateButtons();
  try { await goPose(i); if (capture) { poseStatus.set(i, '촬영 중'); renderPoses(); const d = await shoot(run.poses[i].label); poseStatus.set(i, `촬영됨 (depth ${d.valid_depth_percent}%)`); } else poseStatus.set(i, '도착'); note('완료'); }
  catch (e) { poseStatus.set(i, '실패'); note(e.message, true); }
  finally { auto = null; renderPoses(); updateButtons(); }
}
$('auto-start').onclick = async () => {
  if (!confirm(`자세 ${run.poses.length}개를 차례로 이동하며 촬영합니다 (속도 ×${speed()}).\n팔 주변에 사람·물체가 없고, 바로 멈출 준비(Space)가 됐나요?`)) return;
  auto = {index: 0, stop: false}; poseStatus.clear(); updateButtons(); let ok = 0, fail = 0;
  for (let i = 0; i < run.poses.length; i++) {
    if (auto.stop) break; auto.index = i;
    try { await goPose(i); poseStatus.set(i, '촬영 중'); renderPoses(); const d = await shoot(run.poses[i].label); poseStatus.set(i, `촬영됨 (depth ${d.valid_depth_percent}%)`); ok++; }
    catch (e) { poseStatus.set(i, '실패: ' + e.message.slice(0, 40)); fail++; if (auto.stop) break; }
    renderPoses();
  }
  const stopped = auto.stop; auto = null; renderPoses(); updateButtons();
  note(stopped ? `중지했습니다 (촬영 ${ok}장).` : `자동 촬영 끝: 성공 ${ok}, 실패 ${fail}. ${ok >= 3 ? '이제 분석을 실행하세요.' : ''}`, fail > 0 && ok < 3);
};
$('auto-stop').onclick = async () => { if (auto) auto.stop = true; try { await post('stop', {}); } catch {} note('중지 요청 · 전체 정지를 보냈습니다.'); };
$('stop').onclick = async () => { if (auto) auto.stop = true; try { await post('stop', {}); note('전체 정지를 보냈습니다.'); } catch (e) { note(e.message, true); } };
addEventListener('keydown', e => { if (e.code === 'Space' && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); $('stop').click(); } });
$('cap-now').onclick = async () => { try { const d = await shoot(`지금 자세 ${run.captures.length + 1}`); note(`촬영했습니다 (depth ${d.valid_depth_percent}%).`); } catch (e) { note(e.message, true); } };
$('speed').oninput = () => { const f = speed(); $('speed-value').textContent = `×${f}${f === 1 ? ' · 기본 저속' : ''}`; $('speed').closest('label').classList.toggle('fast', f > 1.5); };

function renderCaptures() {
  const caps = run ? run.captures : []; $('cap-count').textContent = `${caps.length}장`;
  if (!caps.length) { $('cap-grid').innerHTML = '<p class="muted">아직 촬영이 없습니다.</p>'; return; }
  $('cap-grid').innerHTML = caps.map(c => `<figure class="cap"><img loading="lazy" src="/api/operator/calibration/image/${runId}/${c.name}" alt="${c.label}">
    <figcaption><b>${c.label}</b><span>${c.joints_deg.map(fmt).join(' / ')}°</span><span>depth ${c.valid_depth_percent}% · ${c.captured_at.slice(11, 19)}</span></figcaption>
    <button type="button" data-cap="${c.name}" aria-label="${c.label} 삭제">✕</button></figure>`).join('');
  $('cap-grid').querySelectorAll('[data-cap]').forEach(b => b.onclick = async () => { if (!confirm('이 촬영을 지울까요?')) return; try { await post('calib-delete', {run: runId, capture: b.dataset.cap}); await refreshRun(); } catch (e) { note(e.message, true); } });
}

// ---- analysis
$('analyze').onclick = async () => {
  try { await post('calib-analyze', {run: runId}); analysis = {state: 'running'}; renderReport(); updateButtons();
    while (true) { await sleep(2000); await refreshRun(); if (analysis.state !== 'running') break; }
    if (analysis.state === 'failed') note('분석 실패: ' + (analysis.error || ''), true);
  } catch (e) { note(e.message, true); }
};
function renderReport() {
  const badge = $('ana-badge');
  badge.textContent = {running: '분석 중', completed: '완료', failed: '실패', idle: '대기'}[analysis.state] || '대기';
  badge.className = 'badge ' + (analysis.state === 'completed' ? 'good' : analysis.state === 'failed' ? 'bad' : '');
  if (analysis.state === 'running') { $('report').innerHTML = '<p class="muted">특징점을 맞추고 보정값을 계산하는 중입니다…</p>'; return; }
  if (analysis.state === 'failed') { $('report').innerHTML = `<p class="bad-text">${analysis.error || '분석 실패'}</p>`; return; }
  const r = report; if (!r) { $('report').innerHTML = '<p class="muted">분석 결과가 여기에 나옵니다.</p>'; return; }
  const rec = r.recommended, best = rec ? (rec.held_out_median_mm ?? rec.held_out_rms_mm) : null;
  const val = v => [Object.entries(v.joint_delta_deg || {}).map(([j, d]) => `${j} ${d > 0 ? '+' : ''}${d}°`).join(', '),
                    v.handeye_rotation_deg ? `카메라 회전 ${v.handeye_rotation_deg.join(' / ')}°` : '',
                    v.handeye_translation_mm ? `위치 ${v.handeye_translation_mm.join(' / ')} mm` : ''].filter(Boolean).join(' · ') || '—';
  const modelRows = (b, baseName) => Object.entries(b.models).map(([k, v]) => `<tr class="${rec && rec.base === baseName && rec.model === k ? 'pick' : ''}"><td>${k}</td><td>${v.fit_median_mm ?? v.fit_rms_mm}</td><td>${v.held_out_median_mm ?? v.held_out_rms_mm ?? '—'}</td><td>${val(v)}</td></tr>`).join('');
  const bases = r.bases || {[r.current_base || '현재 설정']: r};
  const baseTable = Object.keys(bases).length > 1 ? `<table class="calib-mini wide"><thead><tr><th>시작 hand-eye</th><th>보정 없이 (중간값)</th><th>최선 보정</th><th>안 쓴 자세 예측</th><th>자세별 보정</th></tr></thead><tbody>${
      Object.entries(bases).map(([n, b]) => `<tr class="${r.best_base === n ? 'pick' : ''}"><td>${n}</td><td>${b.baseline_median_mm} mm</td><td>${b.best_model ?? '—'}</td><td>${b.best_held_out_mm ?? '—'} mm</td><td>${b.per_pose_free_correction_median_mm} mm</td></tr>`).join('')}</tbody></table>` : '';
  const offsets = rec && rec.joint_offsets_deg_new ? `<table class="calib-mini"><thead><tr><th></th>${[1,2,3,4,5,6].map(j => `<th>J${j}</th>`).join('')}</tr></thead><tbody>
     <tr><td>현재</td>${rec.joint_offsets_deg_current.map(v => `<td>${v}</td>`).join('')}</tr><tr class="pick"><td>추천</td>${rec.joint_offsets_deg_new.map(v => `<td>${v}</td>`).join('')}</tr></tbody></table>` : '';
  const handeye = rec && rec.T_flange_color_optical ? `<p class="muted">추천 hand-eye (flange → color optical):</p><pre class="calib-matrix">${rec.T_flange_color_optical.map(row => row.map(x => x.toFixed(4).padStart(8)).join(' ')).join('\n')}</pre>` : '';
  const applyNote = rec ? `<p class="muted">추천값은 자동으로 반영하지 않습니다. 반영하면 <code>scene.json</code>(위치 인식·3D)과 파지 설정에 함께 넣고 다시 분석해 확인합니다.</p>` : '';
  $('report').innerHTML = `<div class="calib-kpis"><div><span>지금 설정의 자세 간 불일치 (중간값)</span><b>${r.baseline_median_mm} mm</b><small>RMS ${r.baseline_rms_mm} mm (잘못된 대응점 포함)</small></div>
     <div><span>${rec ? '추천 보정 후 (안 쓴 자세 예측)' : '고정 보정으로 최선'}</span><b>${best ?? r.best_held_out_mm ?? '—'} mm</b><small>${rec ? (rec.model || '보정 없이') : '보정값 변경 비추천'}</small></div>
     <div><span>같은 자세 반복 잡음</span><b>${r.same_pose_rms_mm ?? '—'} ${r.same_pose_rms_mm ? 'mm' : ''}</b><small>${r.same_pose_rms_mm ? '' : '같은 자세를 두 번 찍으면 계산'}</small></div>
     <div><span>자세별로 따로 맞추면</span><b>${r.per_pose_free_correction_median_mm} mm</b><small>이 값만 작으면 유격·처짐 의심</small></div></div>
    <ul class="calib-verdict">${r.verdict.map(v => `<li>${v}</li>`).join('')}</ul>${baseTable}${offsets}${handeye}${applyNote}
    <details><summary>모델별 결과 · 자세별 오차 (촬영 ${r.captures}장, 대응점 ${r.matches}개)</summary>
     ${Object.entries(bases).map(([n, b]) => `<p class="muted"><b>${n}</b></p><table class="calib-mini wide"><thead><tr><th>보정 방식</th><th>맞춘 오차 (중간값)</th><th>안 쓴 자세 예측 (중간값)</th><th>값</th></tr></thead><tbody>${modelRows(b, n)}</tbody></table>`).join('')}
     <table class="calib-mini"><thead><tr><th>자세</th><th>회전</th><th>이동</th></tr></thead><tbody>${r.per_pose.map(p => `<tr><td>${p.label}${p.reference ? ' (기준)' : ''}</td><td>${p.rotation_deg}°</td><td>${p.translation_mm} mm</td></tr>`).join('')}</tbody></table></details>`;
}

loadRuns().catch(e => note(e.message, true)); pollLive();
