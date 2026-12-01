import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFile } from 'node:fs/promises';
import {
  boardResolution,
  sizeBoardCanvas,
} from '../viewer/board-resolution.mjs';

const source = await readFile(
  new URL('../viewer/app.js', import.meta.url),
  'utf8',
);
const scheduler = source.slice(
  source.indexOf('let boardRedraw = 0;'),
  source.indexOf('new ResizeObserver(resizeWorld)'),
);
const painter = source.slice(
  source.indexOf('function drawBoard() {'),
  source.indexOf('function drawChart() {'),
);
function fixture(mode = '4k') {
  const canvas = {
    width: 3456,
    height: 2160,
    style: { width: '800px', height: '500px' },
  };
  const frames = new Map();
  const state = { tick: 17 };
  let paints = 0,
    fits = 0,
    cancelled = 0,
    id = 0;
  const context = {
    state,
    boardView: { width: 1200, height: 750, mode },
    window: { devicePixelRatio: 1 },
    $: () => canvas,
    boardResolution,
    fitWorld: () => fits++,
    requestAnimationFrame(fn) {
      frames.set(++id, fn);
      return id;
    },
    cancelAnimationFrame(n) {
      cancelled++;
      frames.delete(n);
    },
    drawWorld() {
      paints++;
      sizeBoardCanvas(
        canvas,
        context.boardView.mode,
        parseFloat(canvas.style.width),
        parseFloat(canvas.style.height),
        context.window.devicePixelRatio,
      );
    },
  };
  for (const name of [
    'drawSelectedTracking',
    'drawFeedingHighlights',
    'drawStarvationHighlights',
    'drawBirthHighlights',
    'drawDeathHighlights',
    'drawContestHighlights',
  ])
    context[name] = () => {};
  vm.createContext(context);
  vm.runInContext(scheduler + painter, context);
  return {
    canvas,
    frames,
    context,
    state,
    paints: () => paints,
    fits: () => fits,
    cancelled: () => cancelled,
    resize: () => vm.runInContext('resizeWorld()', context),
    paint: () => vm.runInContext('drawBoard()', context),
    flush() {
      const pending = [...frames.values()];
      frames.clear();
      for (const fn of pending) fn();
    },
  };
}
test('Unchanged 4K targets fit CSS without scheduling unnecessary full paints', () => {
  const f = fixture();
  for (let i = 0; i < 16; i++) f.resize();
  f.canvas.style.width = '1600px';
  f.canvas.style.height = '1000px';
  f.resize();
  assert.equal(f.fits(), 17);
  assert.equal(f.frames.size, 0);
  assert.equal(f.paints(), 0);
});
test('Density and mode changes coalesce to one necessary paused redraw', () => {
  const f = fixture('auto');
  f.canvas.width = 800;
  f.canvas.height = 500;
  f.context.window.devicePixelRatio = 2;
  for (let i = 0; i < 16; i++) f.resize();
  assert.equal(f.frames.size, 1);
  f.flush();
  assert.equal(f.paints(), 1);
  assert.equal(f.canvas.width, 1600);
  assert.equal(f.canvas.height, 1000);
  assert.equal(f.state.tick, 17);
  f.resize();
  assert.equal(f.frames.size, 0);
  f.context.boardView.mode = '1080p';
  f.resize();
  assert.equal(f.frames.size, 1);
  f.flush();
  assert.equal(f.canvas.width, 1728);
  assert.equal(f.canvas.height, 1080);
});
test('A replay or theme paint consumes an already queued resize without painting twice', () => {
  const f = fixture();
  f.context.boardView.mode = '1080p';
  f.resize();
  assert.equal(f.frames.size, 1);
  f.paint();
  assert.equal(f.cancelled(), 1);
  f.flush();
  assert.equal(f.paints(), 1);
  assert.equal(f.state.tick, 17);
  f.context.boardView.mode = '4k';
  f.resize();
  assert.equal(f.frames.size, 1);
  f.flush();
  assert.equal(f.paints(), 2);
});

test('Returning to the current buffer size cancels a pending resize paint', () => {
  const f = fixture();
  f.context.boardView.mode = '1080p';
  f.resize();
  assert.equal(f.frames.size, 1);
  f.context.boardView.mode = '4k';
  f.resize();
  assert.equal(f.frames.size, 0);
  assert.equal(f.cancelled(), 1);
  f.flush();
  assert.equal(f.paints(), 0);
  assert.equal(f.state.tick, 17);
});
