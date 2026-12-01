import { filterRecords, pageSlice, parseTags } from './logic.mjs';

const TYPE_NAMES = { object: '物体', existence: '存在性', attribute: '属性', location: '位置', state: '状态', knowledge: '常识', counting: '计数' };
const state = { rows: [], notes: {}, drafts: {}, category: 'all', page: 1, activeId: null,
  query: '', noteQuery: '', tag: '', annotatedOnly: false, media: {}, mediaMode: 'rgb', mediaLimit: 12 };
const $ = selector => document.querySelector(selector);
const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
const mediaUrl = (episode, filename) => `/media/${encodeURIComponent(episode)}/${encodeURIComponent(filename)}`;
const formatVector = value => Array.isArray(value) ? value.map(number => Number(number).toFixed(3)).join(', ') : '—';
const annotationFor = id => state.drafts[String(id)] || state.notes[String(id)] || { note: '', tags: [] };

async function getJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try { message = (await response.json()).error || message; } catch { /* server HTML error */ }
    throw new Error(message);
  }
  return response.json();
}

function showError(message) {
  const notice = $('#notice');
  notice.hidden = false;
  notice.textContent = message;
}
function clearError() { $('#notice').hidden = true; }

function renderCategories() {
  const counts = Object.create(null);
  for (const row of state.rows) counts[row.type] = (counts[row.type] || 0) + 1;
  const entries = [['all', '全部问题', state.rows.length], ...Object.entries(TYPE_NAMES).map(([key, label]) => [key, label, counts[key] || 0])];
  $('#categories').innerHTML = entries.map(([key, label, count]) =>
    `<button type="button" class="category-button ${state.category === key ? 'active' : ''}" data-category="${key}" aria-current="${state.category === key ? 'page' : 'false'}"><span>${label}</span><span class="category-count">${count.toLocaleString()}</span></button>`).join('');
  $('#sectionTitle').textContent = state.category === 'all' ? '全部问题' : `${TYPE_NAMES[state.category]}问题`;
}

function renderTagOptions() {
  const tags = [...new Set(Object.values(state.notes).flatMap(item => item.tags || []))].sort((a, b) => a.localeCompare(b, 'zh-CN'));
  const select = $('#tagFilter');
  const selected = state.tag;
  select.replaceChildren(new Option('全部标签', ''), ...tags.map(tag => new Option(tag, tag)));
  select.value = selected;
}

function renderRow(row) {
  const id = String(row.episode_id);
  const annotation = annotationFor(id);
  const actionCount = Object.keys(row.actions || {}).length;
  const episode = row.episode_path;
  return `<tr class="qa-row" data-id="${escapeHtml(id)}">
    <td><span class="id-number">#${escapeHtml(id)}</span><br><span class="type-pill">${escapeHtml(TYPE_NAMES[row.type] || row.type)}</span></td>
    <td><a href="${mediaUrl(episode, '000_rgb.png')}" target="_blank" rel="noopener" aria-label="查看 QA ${escapeHtml(id)} 的起始图像"><img class="thumb" loading="lazy" src="${mediaUrl(episode, '000_rgb.png')}" alt="QA ${escapeHtml(id)} 起始 RGB 图像"></a></td>
    <td class="query-text">${escapeHtml(row.question)}</td><td class="answer-text">${escapeHtml(row.answer)}</td>
    <td><button class="action-link" type="button" data-action="toggle" data-id="${escapeHtml(id)}">${state.activeId === id ? '收起详情' : '查看全部'}</button><span class="action-count">${actionCount} 步</span></td>
    <td><textarea class="note-input" data-id="${escapeHtml(id)}" aria-label="QA ${escapeHtml(id)} 备注" placeholder="添加备注或其他信息…">${escapeHtml(annotation.note || '')}</textarea><input class="tag-input" data-id="${escapeHtml(id)}" aria-label="QA ${escapeHtml(id)} 标签" placeholder="标签，用逗号分隔" value="${escapeHtml((annotation.tags || []).join(', '))}"><div class="note-tools"><button type="button" class="save-button" data-action="save" data-id="${escapeHtml(id)}">保存</button><span class="save-state" data-save-state="${escapeHtml(id)}">${state.drafts[id] ? '未保存' : (state.notes[id] ? '已标注' : '')}</span></div></td>
  </tr>${state.activeId === id ? renderDetail(row) : ''}`;
}

function renderDetail(row) {
  const id = String(row.episode_id);
  const actionRows = Object.entries(row.actions || {}).sort((a, b) => Number(a[0].replace(/\D/g, '')) - Number(b[0].replace(/\D/g, '')))
    .map(([step, item]) => `<tr><td>${escapeHtml(step)}</td><td>${escapeHtml(item.action)}</td><td>${escapeHtml(formatVector(item.position))}</td><td>${escapeHtml(formatVector(item.rotation))}</td></tr>`).join('');
  const meta = [
    ['Episode ID', row.episode_id], ['Trajectory ID', row.trajectory_id], ['Episode path', row.episode_path],
    ['Scene ID', row.scene_id], ['Start position', formatVector(row.start_position)], ['Start rotation', formatVector(row.start_rotation)],
    ['Goal position', formatVector(row.goal_position)], ['Goal rotation', formatVector(row.goal_rotation)],
    ['Geodesic distance', row.geodesic_distance], ['Step length', row.step_length],
  ];
  return `<tr class="detail-row" data-detail-id="${escapeHtml(id)}"><td colspan="6"><div class="detail-panel">
    <div class="detail-head"><h3>QA #${escapeHtml(id)} · 轨迹与完整字段</h3><button type="button" class="close-detail" data-action="close">关闭详情</button></div>
    <div class="detail-grid"><div class="panel-card"><h4>轨迹图像与视频</h4><div class="gallery-slot">正在读取图像列表…</div></div>
    <div class="panel-card"><h4>原始记录信息</h4><dl class="meta-list">${meta.map(([key, value]) => `<div><dt>${escapeHtml(key)}</dt><dd>${escapeHtml(value ?? '—')}</dd></div>`).join('')}</dl></div></div>
    <div class="panel-card actions-card"><h4>Actions · ${Object.keys(row.actions || {}).length} 步</h4><div class="actions-scroll"><table class="actions-table"><thead><tr><th>Step</th><th>Action</th><th>Position</th><th>Rotation</th></tr></thead><tbody>${actionRows || '<tr><td colspan="4">无 actions</td></tr>'}</tbody></table></div></div>
    <details class="panel-card raw-card"><summary>查看完整原始 JSON（包含所有字段）</summary><pre class="raw-json"></pre></details>
  </div></td></tr>`;
}

function render() {
  renderCategories();
  renderTagOptions();
  const filtered = filterRecords(state.rows, state.notes, { category: state.category, query: state.query,
    noteQuery: state.noteQuery, tag: state.tag, annotatedOnly: state.annotatedOnly });
  const page = pageSlice(filtered, state.page, 25);
  state.page = page.page;
  $('#resultCount').textContent = `显示 ${filtered.length.toLocaleString()} / ${state.rows.length.toLocaleString()} 条`;
  $('#qaBody').innerHTML = page.items.length ? page.items.map(renderRow).join('') : '<tr><td colspan="6" class="empty">没有符合条件的 QA。试试调整筛选条件。</td></tr>';
  $('#pageStatus').textContent = `第 ${page.page} / ${page.pages} 页`;
  $('#previousPage').disabled = page.page <= 1;
  $('#nextPage').disabled = page.page >= page.pages;
  const active = page.items.find(row => String(row.episode_id) === state.activeId);
  if (active) {
    $('.raw-json').textContent = JSON.stringify(active, null, 2);
    loadMedia(active);
  }
}

async function loadMedia(row) {
  const episode = row.episode_path;
  try {
    if (!state.media[episode]) state.media[episode] = await getJson(`/api/episodes/${encodeURIComponent(episode)}`);
    if (state.activeId === String(row.episode_id)) renderGallery(row);
  } catch (error) {
    const slot = $('.gallery-slot');
    if (slot) slot.textContent = `图像读取失败：${error.message}`;
  }
}

function renderGallery(row) {
  const slot = $('.gallery-slot');
  if (!slot) return;
  const media = state.media[row.episode_path];
  const files = media[state.mediaMode] || [];
  const shown = files.slice(0, state.mediaLimit);
  slot.innerHTML = `<div class="gallery-bar"><button type="button" data-action="media-mode" data-mode="rgb" class="${state.mediaMode === 'rgb' ? 'active' : ''}">RGB</button><button type="button" data-action="media-mode" data-mode="depth" class="${state.mediaMode === 'depth' ? 'active' : ''}">深度图</button><span class="gallery-count">${shown.length} / ${files.length} 帧</span></div>
    <div class="gallery">${shown.map(filename => `<a class="frame-link" href="${mediaUrl(row.episode_path, filename)}" target="_blank" rel="noopener"><img loading="lazy" src="${mediaUrl(row.episode_path, filename)}" alt="${escapeHtml(filename)}"><span>${escapeHtml(filename)}</span></a>`).join('')}</div>
    ${files.length > shown.length ? '<button type="button" class="load-more" data-action="more-media">加载更多图像</button>' : ''}
    ${media.video ? `<video class="episode-video" controls preload="none" src="${mediaUrl(row.episode_path, media.video)}" aria-label="QA ${escapeHtml(row.episode_id)} 的轨迹视频"></video>` : ''}`;
}

async function saveAnnotation(id) {
  const draft = state.drafts[id];
  if (!draft) return;
  const label = document.querySelector(`[data-save-state="${id}"]`);
  if (label) label.textContent = '保存中…';
  try {
    const result = await getJson(`/api/notes/${encodeURIComponent(id)}`, { method: 'PUT',
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(draft) });
    if (result.note.trim() || result.tags.length) state.notes[id] = result;
    else delete state.notes[id];
    if (state.drafts[id] === draft) delete state.drafts[id];
    clearError();
    render();
  } catch (error) {
    if (label) { label.textContent = '保存失败'; label.classList.add('error'); }
    showError(`QA #${id} 保存失败：${error.message}`);
  }
}

$('#categories').addEventListener('click', event => {
  const button = event.target.closest('[data-category]');
  if (!button) return;
  state.category = button.dataset.category;
  state.page = 1;
  state.activeId = null;
  render();
});
for (const [selector, key] of [['#queryFilter', 'query'], ['#noteFilter', 'noteQuery']]) {
  $(selector).addEventListener('input', event => { state[key] = event.target.value; state.page = 1; render(); });
}
$('#tagFilter').addEventListener('change', event => { state.tag = event.target.value; state.page = 1; render(); });
$('#annotatedOnly').addEventListener('change', event => { state.annotatedOnly = event.target.checked; state.page = 1; render(); });
$('#previousPage').addEventListener('click', () => { state.page -= 1; state.activeId = null; render(); window.scrollTo({ top: 0 }); });
$('#nextPage').addEventListener('click', () => { state.page += 1; state.activeId = null; render(); window.scrollTo({ top: 0 }); });
$('#qaBody').addEventListener('input', event => {
  const field = event.target;
  if (!field.matches('.note-input, .tag-input')) return;
  const id = field.dataset.id;
  const row = field.closest('.qa-row');
  state.drafts[id] = { note: row.querySelector('.note-input').value,
    tags: parseTags(row.querySelector('.tag-input').value) };
  const label = row.querySelector('.save-state');
  label.textContent = '未保存';
  label.classList.remove('error');
});
$('#qaBody').addEventListener('click', event => {
  const button = event.target.closest('[data-action]');
  if (!button) return;
  const action = button.dataset.action;
  if (action === 'save') saveAnnotation(button.dataset.id);
  else if (action === 'toggle') {
    state.activeId = state.activeId === button.dataset.id ? null : button.dataset.id;
    state.mediaMode = 'rgb'; state.mediaLimit = 12; render();
  } else if (action === 'close') { state.activeId = null; render(); }
  else if (action === 'media-mode') {
    state.mediaMode = button.dataset.mode; state.mediaLimit = 12;
    const row = state.rows.find(item => String(item.episode_id) === state.activeId);
    if (row) renderGallery(row);
  } else if (action === 'more-media') {
    state.mediaLimit += 24;
    const row = state.rows.find(item => String(item.episode_id) === state.activeId);
    if (row) renderGallery(row);
  }
});
window.addEventListener('beforeunload', event => { if (Object.keys(state.drafts).length) event.preventDefault(); });

try {
  const [rows, notes] = await Promise.all([getJson('/api/records'), getJson('/api/notes')]);
  state.rows = rows;
  state.notes = notes;
  $('#totalCount').textContent = rows.length.toLocaleString();
  $('#trajectoryCount').textContent = new Set(rows.map(row => row.trajectory_id)).size.toLocaleString();
  render();
} catch (error) {
  $('#qaBody').innerHTML = '<tr><td colspan="6" class="empty">数据加载失败。请检查服务端是否能读取原始 JSON。</td></tr>';
  showError(`数据加载失败：${error.message}`);
}
