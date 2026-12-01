export function parseTags(text) {
  return [...new Set(String(text || '').split(/[,，\n]/).map(tag => tag.trim()).filter(Boolean))];
}

export function filterRecords(rows, notes, filters = {}) {
  const category = filters.category || 'all';
  const query = (filters.query || '').trim().toLocaleLowerCase();
  const noteQuery = (filters.noteQuery || '').trim().toLocaleLowerCase();
  const tag = filters.tag || '';
  return rows.filter(row => {
    if (category !== 'all' && row.type !== category) return false;
    const annotation = notes[String(row.episode_id)] || { note: '', tags: [] };
    if (filters.annotatedOnly && !annotation.note?.trim() && !annotation.tags?.length) return false;
    if (tag && !annotation.tags?.includes(tag)) return false;
    if (noteQuery && !`${annotation.note || ''} ${(annotation.tags || []).join(' ')}`.toLocaleLowerCase().includes(noteQuery)) return false;
    if (query && !`${row.episode_id} ${row.trajectory_id ?? ''} ${row.question || ''} ${row.answer || ''} ${row.scene_id || ''}`.toLocaleLowerCase().includes(query)) return false;
    return true;
  });
}

export function pageSlice(rows, requestedPage, pageSize = 25) {
  const pages = Math.max(1, Math.ceil(rows.length / pageSize));
  const page = Math.max(1, Math.min(pages, Number(requestedPage) || 1));
  return { page, pages, items: rows.slice((page - 1) * pageSize, page * pageSize) };
}
