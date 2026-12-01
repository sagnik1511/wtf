import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';

const source = await readFile(
  new URL('../viewer/app.js', import.meta.url),
  'utf8',
);
const html = await readFile(
  new URL('../viewer/index.html', import.meta.url),
  'utf8',
);
const css = await readFile(
  new URL('../viewer/style.css', import.meta.url),
  'utf8',
);
const fitting = source.slice(
  source.indexOf('function fitWorld() {'),
  source.indexOf('let boardRedraw = 0;'),
);

function fixture(width, height, columns, rows) {
  const holder = { style: {} };
  const canvas = {
    width: 1200,
    height: (1200 * rows) / columns,
    parentElement: holder,
    style: {},
  };
  const home = {
    append(node) {
      node.parentElement = this;
    },
  };
  const card = {
    style: {},
    parentElement: home,
    classList: {
      toggle(name, enabled) {
        this[name] = enabled;
      },
    },
  };
  const stage = {
    clientWidth: width,
    clientHeight: height,
    append(node) {
      node.parentElement = this;
    },
  };
  const nodes = {
    world: canvas,
    'world-stage': stage,
    'environment-home': home,
    'environment-time': card,
  };
  const context = vm.createContext({
    $: (id) => nodes[id],
    boardView: { width: canvas.width, height: canvas.height },
  });
  vm.runInContext(fitting, context);
  return {
    holder,
    canvas,
    stage,
    card,
    home,
    fit: () => vm.runInContext('fitWorld()', context),
  };
}

test('All eleven counters have room without hardcoding ten grid columns', () => {
  const stats = html.slice(
    html.indexOf('<div class="stats">'),
    html.indexOf('id="world-stage"'),
  );
  assert.equal((stats.match(/<strong\b/g) ?? []).length, 11);
  for (const id of [
    'tick',
    'run',
    'prey',
    'predator',
    'omnivore',
    'food',
    'kills',
    'starvation-events',
    'competition-events',
    'births',
    'updates',
  ]) {
    assert.match(stats, new RegExp(`id="${id}"`));
  }
  assert.match(css, /--stat-columns:\s*11/);
  assert.match(
    css,
    /\.stats:has\(> #omnivore-card\[hidden\]\)[^{]*\{[^}]*--stat-columns:\s*10/,
  );
  assert.match(css, /\.stats > div\[hidden\]\s*\{\s*display:\s*none/);
  assert.match(
    css,
    /@media \(max-width: 1100px\)\s*\{\s*\.stats\s*\{\s*grid-template-columns:\s*repeat\(6,/,
  );
  assert.match(
    css,
    /@media \(max-width: 600px\)\s*\{\s*\.stats\s*\{\s*grid-template-columns:\s*repeat\(4,/,
  );
});

test('Map fitting encloses exactly the canvas while preserving square cells', () => {
  for (const [width, height] of [
    [1020, 412],
    [754, 270],
    [350, 320],
    [1600, 800],
    [340, 180],
  ]) {
    for (const [columns, rows] of [
      [64, 40],
      [40, 28],
      [20, 40],
      [80, 20],
    ]) {
      const { canvas, holder, fit } = fixture(width, height, columns, rows);
      fit();
      const cw = Number.parseFloat(canvas.style.width),
        ch = Number.parseFloat(canvas.style.height);
      assert(Math.abs(cw / columns - ch / rows) < 1e-10);
      assert(cw + 2 <= width + 1e-8);
      assert(ch + 2 <= height + 1e-8);
      assert.equal(Number.parseFloat(holder.style.width), cw + 2);
      assert.equal(Number.parseFloat(holder.style.height), ch + 2);
      const initial = JSON.stringify([canvas.style, holder.style]);
      for (let i = 0; i < 10; i++) fit();
      assert.equal(JSON.stringify([canvas.style, holder.style]), initial);
    }
  }
});

test('Resize follows the independent stage rather than the fitted canvas container', () => {
  const { canvas, holder, stage, fit } = fixture(1020, 412, 64, 40);
  fit();
  const initial = Number.parseFloat(canvas.style.width);
  stage.clientWidth = 350;
  stage.clientHeight = 260;
  fit();
  assert(Number.parseFloat(canvas.style.width) < initial);
  assert.equal(Number.parseFloat(holder.style.width), 350);
  const previous = canvas.style.width;
  stage.clientHeight = 0;
  fit();
  assert.equal(canvas.style.width, previous);
  assert.match(
    source,
    /new ResizeObserver\(resizeWorld\)\.observe\(\$\('world-stage'\)\)/,
  );
});

test('Events overlay the fitted board and legends cannot resize the desktop board row', () => {
  const stage = html.slice(
    html.indexOf('id="world-stage"'),
    html.indexOf('<div class="world-footer">'),
  );
  assert.match(stage, /class="world-wrap"/);
  for (const id of [
    'world',
    'kill-banner',
    'contest-banner',
    'birth-banner',
    'empty',
  ])
    assert.match(stage, new RegExp(`id="${id}"`));
  assert.match(
    css,
    /grid-template-rows:\s*auto auto minmax\(0, 1fr\) 36px auto/,
  );
  assert.match(css, /\.event-banners\s*\{[^}]*position:\s*absolute/);
  assert.match(css, /\.birth-banner\s*\{[^}]*position:\s*absolute/);
  assert.match(css, /#empty\s*\{[^}]*position:\s*absolute/);
  assert.match(
    css,
    /\.legend\s*\{[^}]*max-height:\s*28px;[^}]*overflow:\s*auto/s,
  );
});

test('The sun dial uses an existing gutter or the sidebar without covering grid cells', () => {
  const { card, home, stage, holder, fit } = fixture(1400, 400, 64, 40);
  fit();
  assert.equal(card.parentElement, stage);
  assert.equal(card.classList['is-docked'], true);
  const gutter =
    (stage.clientWidth - Number.parseFloat(holder.style.width)) / 2;
  assert(Number.parseFloat(card.style.left) >= 0);
  assert(Number.parseFloat(card.style.left) + 144 <= gutter);
  stage.clientWidth = 600;
  fit();
  assert.equal(card.parentElement, home);
  assert.equal(card.classList['is-docked'], false);
  assert.equal(card.style.left, '');
  const geometry = JSON.stringify(holder.style);
  card.hidden = true;
  fit();
  card.hidden = false;
  fit();
  assert.equal(JSON.stringify(holder.style), geometry);
});

test('The timeline holds playback controls and FPS, while desktop width is not capped', () => {
  const toolbar = html.slice(
    html.indexOf('<div class="toolbar">'),
    html.indexOf('<div class="stats">'),
  );
  const timeline = html.slice(
    html.indexOf('<div class="timeline">'),
    html.indexOf('</section>\n      <aside>'),
  );
  for (const id of [
    'previous-run',
    'next-run',
    'back',
    'step',
    'play',
    'speed',
  ]) {
    assert.doesNotMatch(toolbar, new RegExp(`id="${id}"`));
    assert.match(timeline, new RegExp(`id="${id}"`));
    assert.equal((html.match(new RegExp(`id="${id}"`, 'g')) ?? []).length, 1);
  }
  const footer = html.slice(
    html.indexOf('<div class="world-footer">'),
    html.indexOf('<div class="timeline">'),
  );
  assert.doesNotMatch(footer, /id="day-night-(clock|status)"/);
  assert.match(html, /id="environment-time"/);
  assert.match(
    css,
    /body:not\(\.playground-page\) main\s*\{\s*max-width:\s*none/,
  );
  assert.match(css, /\.environment-time\[hidden\]\s*\{\s*display:\s*none/);
  assert.match(
    css,
    /\.environment-time\.is-docked\s*\{[^}]*max-height:\s*calc\(100% - 16px\);[^}]*overflow:\s*auto/s,
  );
});
