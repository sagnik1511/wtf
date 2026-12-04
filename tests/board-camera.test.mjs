import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFile } from 'node:fs/promises';
import {
  agentCamera,
  applyCamera,
  cameraCell,
  FOLLOW_ZOOM,
  FOLLOW_DEAD_ZONE,
  reuseCamera,
} from '../viewer/board-camera.mjs';

test('Follow is opt-in, fixed at 2x and initially centered', () => {
  const animal = { id: 8, x: 39, y: 19 },
    full = { zoom: 1, left: 0, top: 0, width: 80, height: 40 };
  assert.deepEqual(agentCamera(80, 40, animal), full);
  assert.equal(FOLLOW_ZOOM, 2);
  const first = agentCamera(80, 40, animal, true);
  assert.deepEqual(first, {
    zoom: 2,
    left: 19.5,
    top: 9.5,
    width: 40,
    height: 20,
  });
  const next = agentCamera(80, 40, { x: 45, y: 23 }, true, first);
  assert.equal(next.left, first.left);
  assert.equal(next.top, first.top);
  assert.deepEqual(agentCamera(80, 40, animal, true), first);
  assert.deepEqual(animal, { id: 8, x: 39, y: 19 });
});

test('Back-and-forth movement inside the central 40% leaves the camera still', () => {
  const first = agentCamera(100, 60, { x: 49, y: 29 }, true);
  let view = first;
  assert.equal(FOLLOW_DEAD_ZONE, 0.4);
  for (const x of [49, 50, 48, 55, 40, 59, 49, 48]) {
    view = agentCamera(100, 60, { x, y: 29 }, true, view);
    assert.deepEqual(view, first);
  }
  for (const y of [29, 30, 28, 23, 35, 29]) {
    view = agentCamera(100, 60, { x: 49, y }, true, view);
    assert.deepEqual(view, first);
  }
});

test('Crossing the central box pans minimally on each axis without snapping back', () => {
  const first = agentCamera(100, 60, { x: 49, y: 29 }, true),
    right = agentCamera(100, 60, { x: 60, y: 29 }, true, first);
  assert.equal(right.left, first.left + 1);
  assert.equal(right.top, first.top);
  const reverse = agentCamera(100, 60, { x: 59, y: 29 }, true, right);
  assert.deepEqual(reverse, right);
  const bottom = agentCamera(100, 60, { x: 60, y: 36 }, true, right);
  assert.equal(bottom.left, right.left);
  assert.equal(bottom.top, first.top + 1);
  const corner = agentCamera(100, 60, { x: 0, y: 0 }, true, bottom);
  assert.equal(corner.left, 0.5 - corner.width * 0.3);
  assert.equal(corner.top, 0.5 - corner.height * 0.3);
  assert.equal(corner.zoom, FOLLOW_ZOOM);
});

test('Camera reuse is limited to same/adjacent forward frames of the same selected animal', () => {
  const previous = { recording: 'saved', run: 1, selected: 8, frame: 20 };
  assert(reuseCamera(previous, { ...previous }));
  assert(reuseCamera(previous, { ...previous, frame: 21 }));
  for (const change of [
    { recording: 'other' },
    { run: 2 },
    { selected: 9 },
    { frame: 19 },
    { frame: 22 },
    { frame: NaN },
  ])
    assert.equal(reuseCamera(previous, { ...previous, ...change }), false);
  assert.equal(reuseCamera(null, previous), false);
  const camera = agentCamera(100, 60, { x: 49, y: 29 }, true),
    moved = agentCamera(100, 60, { x: 60, y: 29 }, true, camera);
  assert.notEqual(
    moved.left,
    agentCamera(100, 60, { x: 60, y: 29 }, true).left,
  );
  // A seek/reselection supplies no previous camera and centers on current data.
  const reset = agentCamera(100, 60, { x: 49, y: 29 }, true, null);
  assert.deepEqual(reset, camera);
});

test('Turning off, missing animals and map-size changes discard old view positioning', () => {
  const old = agentCamera(100, 60, { x: 0, y: 0 }, true),
    missing = agentCamera(100, 60, null, true, old);
  assert.equal(missing.zoom, 1);
  assert.deepEqual(
    agentCamera(100, 60, { x: 70, y: 30 }, true, missing),
    agentCamera(100, 60, { x: 70, y: 30 }, true),
  );
  assert.equal(agentCamera(100, 60, { x: 0, y: 0 }, false, old).left, 0);
  assert.deepEqual(
    agentCamera(80, 40, { x: 30, y: 20 }, true, old),
    agentCamera(80, 40, { x: 30, y: 20 }, true),
  );
});

test('Edge animals remain exactly centered on wide, square and tall maps', () => {
  for (const [width, height] of [
    [80, 40],
    [40, 80],
    [3, 3],
  ]) {
    for (const x of [0, width - 1])
      for (const y of [0, height - 1]) {
        const camera = agentCamera(width, height, { x, y }, true);
        assert.equal(camera.left + camera.width / 2, x + 0.5);
        assert.equal(camera.top + camera.height / 2, y + 0.5);
      }
  }
});

test('Missing/dead/unborn animals show the full map without stale or future positions', () => {
  for (const animal of [
    null,
    undefined,
    { x: NaN, y: 4 },
    { x: -1, y: 3 },
    { x: 80, y: 40 },
  ]) {
    assert.deepEqual(
      agentCamera(80, 40, animal, true),
      agentCamera(80, 40, null),
    );
  }
  assert.equal(agentCamera(80, 40, { x: 20, y: 10 }, true).zoom, 2);
});

test('Click picking inverts the rendered camera at all display densities and map edges', () => {
  for (const [width, height] of [
    [80, 40],
    [40, 80],
  ]) {
    for (const animal of [
      { x: 0, y: 0 },
      { x: 39, y: 19 },
      { x: width - 1, y: height - 1 },
    ]) {
      for (const follow of [false, true])
        for (const density of [1, 2, 3]) {
          const camera = agentCamera(width, height, animal, follow),
            rect = {
              left: 31,
              top: 17,
              width: 800 * density,
              height: 500 * density,
            },
            sx =
              rect.left +
              ((animal.x + 0.5 - camera.left) / camera.width) * rect.width,
            sy =
              rect.top +
              ((animal.y + 0.5 - camera.top) / camera.height) * rect.height;
          assert.deepEqual(cameraCell(sx, sy, rect, camera), animal);
        }
    }
  }
  const rect = { left: 10, top: 20, width: 800, height: 400 },
    camera = agentCamera(80, 40, null);
  for (const [x, y] of [
    [9, 20],
    [810, 20],
    [10, 420],
    [10, 19],
    [NaN, 20],
  ])
    assert.equal(cameraCell(x, y, rect, camera), null);
  assert.equal(cameraCell(10, 20, { ...rect, width: 0 }, camera), null);
  assert.equal(cameraCell(10, 20, rect, null), null);
});

test('Camera uses vector transforms without resizing or adding a canvas', () => {
  const camera = agentCamera(80, 40, { x: 39, y: 19 }, true),
    canvas = Object.freeze({ width: 3840, height: 1920 }),
    transforms = [],
    ctx = { setTransform: (...matrix) => transforms.push(matrix) };
  applyCamera(ctx, canvas, camera, 1200, 600);
  const [sx, , , sy, tx, ty] = transforms[0];
  assert.equal(sx, 6.4);
  assert.equal(sy, 6.4);
  assert.equal(39.5 * 15 * sx + tx, 1920);
  assert.equal(19.5 * 15 * sy + ty, 960);
  applyCamera(ctx, canvas, agentCamera(80, 40, null), 1200, 600);
  assert.equal(transforms[1][0], 3.2);
  assert.equal(canvas.width * canvas.height, 7372800);
});

const source = await readFile(
  new URL('../viewer/app.js', import.meta.url),
  'utf8',
);
test('Board wiring retains a stable view during playback and resets it for seeks and retargeting', () => {
  const update = source.slice(
      source.indexOf('  const observed = state.animals.find'),
      source.indexOf('  const unavailable ='),
    ),
    context = {
      state: {
        width: 100,
        height: 60,
        run: 1,
        frame_index: 10,
        animals: [
          { id: 8, x: 49, y: 29 },
          { id: 9, x: 60, y: 30 },
        ],
      },
      selected: 8,
      player: { id: 'saved' },
      boardView: { follow: true, camera: null, cameraContext: null },
      $: () => ({}),
      agentCamera,
      reuseCamera,
    };
  vm.createContext(context);
  vm.runInContext(`function update() { ${update} }`, context);
  const paint = () => vm.runInContext('update()', context);
  paint();
  const first = context.boardView.camera;
  context.state.animals[0].x = 50;
  context.state.frame_index++;
  paint();
  assert.deepEqual(context.boardView.camera, first);
  paint(); // Theme/resize redraw at the same frame.
  assert.deepEqual(context.boardView.camera, first);
  context.state.frame_index = 9;
  paint();
  assert.equal(context.boardView.camera.left + 25, 50.5);
  context.selected = 9;
  paint();
  assert.equal(context.boardView.camera.left + 25, 60.5);
  context.player.id = 'other';
  context.state.animals[1].x = 59;
  paint();
  assert.equal(context.boardView.camera.left + 25, 59.5);
});
test('Follow toggle repaints only the board without pausing, advancing or fetching replay', () => {
  const handler = source.slice(
      source.indexOf("$('board-follow').onclick ="),
      source.indexOf('function drawWorld() {'),
    ),
    button = {};
  let paints = 0;
  const context = {
    $: () => button,
    busy: false,
    state: { tick: 84 },
    playing: true,
    boardView: { follow: false },
    drawBoard: () => paints++,
  };
  vm.createContext(context);
  vm.runInContext(handler, context);
  button.onclick();
  assert.equal(context.boardView.follow, true);
  assert.equal(context.playing, true);
  assert.equal(context.state.tick, 84);
  assert.equal(paints, 1);
  button.onclick();
  assert.equal(context.boardView.follow, false);
  assert.equal(paints, 2);
  context.busy = true;
  button.onclick();
  assert.equal(paints, 2);
});
test('Main board picks another animal through the current camera without moving the playhead', () => {
  const handler = source.slice(
      source.indexOf("$('world').onclick ="),
      source.indexOf("$('dashboard-play').onclick ="),
    ),
    canvas = {
      getBoundingClientRect: () => ({
        left: 0,
        top: 0,
        width: 800,
        height: 400,
      }),
    },
    state = {
      tick: 120,
      animals: [
        { id: 8, x: 39, y: 19 },
        { id: 11, x: 40, y: 20 },
      ],
    };
  let paints = 0;
  const context = {
    $: () => canvas,
    busy: false,
    state,
    selected: 8,
    cameraCell,
    boardView: { camera: agentCamera(80, 40, state.animals[0], true) },
    render: () => paints++,
  };
  vm.createContext(context);
  vm.runInContext(handler, context);
  canvas.onclick({ clientX: 420, clientY: 220 });
  assert.equal(context.selected, 11);
  assert.equal(context.state.tick, 120);
  assert.equal(paints, 1);
  context.busy = true;
  canvas.onclick({ clientX: 400, clientY: 200 });
  assert.equal(context.selected, 11);
});
