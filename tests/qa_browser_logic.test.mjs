import test from 'node:test';
import assert from 'node:assert/strict';
import { filterRecords, pageSlice, parseTags } from '../tools/qa_browser/logic.mjs';

const rows = [
  { episode_id: 0, type: 'state', question: 'Is the faucet running?', answer: 'No', scene_id: 'kitchen' },
  { episode_id: 1, type: 'object', question: 'What is on the wall?', answer: 'A clock', scene_id: 'hall' },
  { episode_id: 2, type: 'state', question: 'Is the cabinet closed?', answer: 'Yes', scene_id: 'kitchen' },
];
const notes = { '0': { note: '复核水龙头', tags: ['待复核'] }, '2': { note: '通过', tags: ['完成'] } };

test('category, question and note filters combine without losing QA records', () => {
  assert.deepEqual(filterRecords(rows, notes, { category: 'state', query: 'kitchen', noteQuery: '复核' }).map(x => x.episode_id), [0]);
  assert.deepEqual(filterRecords(rows, notes, { category: 'all', query: '1' }).map(x => x.episode_id), [1]);
  assert.deepEqual(filterRecords(rows, notes, { category: 'state', tag: '完成', annotatedOnly: true }).map(x => x.episode_id), [2]);
  assert.deepEqual(filterRecords(rows, notes, { category: 'all', annotatedOnly: true }).map(x => x.episode_id), [0, 2]);
});

test('tag parsing and pagination are stable', () => {
  assert.deepEqual(parseTags('待复核, 厨房，待复核\n完成'), ['待复核', '厨房', '完成']);
  assert.deepEqual(pageSlice(rows, 2, 2), { page: 2, pages: 2, items: [rows[2]] });
  assert.deepEqual(pageSlice(rows, 20, 2), { page: 2, pages: 2, items: [rows[2]] });
  assert.deepEqual(pageSlice([], 1, 2), { page: 1, pages: 1, items: [] });
});
