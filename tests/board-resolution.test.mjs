import test from 'node:test';
import assert from 'node:assert/strict';
import {
  boardResolution,
  sizeBoardCanvas,
} from '../viewer/board-resolution.mjs';

test('Auto follows display density instead of stretching a fixed bitmap', () => {
  assert.deepEqual(boardResolution('auto', 800, 500, 1), {
    width: 800,
    height: 500,
  });
  assert.deepEqual(boardResolution('auto', 800, 500, 2), {
    width: 1600,
    height: 1000,
  });
  assert.deepEqual(boardResolution('auto', 800, 500, 1.25), {
    width: 1000,
    height: 625,
  });
});
test('4K and 1080p fit landscape, portrait and wide maps without forcing 16:9', () => {
  for (const [width, height] of [
    [800, 500],
    [300, 600],
    [800, 200],
    [1920, 1080],
  ]) {
    for (const [mode, maxW, maxH] of [
      ['4k', 3840, 2160],
      ['1080p', 1920, 1080],
    ]) {
      const pixels = boardResolution(mode, width, height, 3);
      assert(pixels.width <= maxW && pixels.height <= maxH);
      assert(Math.abs(pixels.width / pixels.height - width / height) < 0.003);
      assert(pixels.width === maxW || pixels.height === maxH);
      assert.deepEqual(pixels, boardResolution(mode, width, height, 1));
    }
  }
  assert.deepEqual(boardResolution('4k', 800, 500), {
    width: 3456,
    height: 2160,
  });
});
test('Auto is bounded even on large or high-density screens', () => {
  for (const [w, h, dpr] of [
    [7680, 4320, 2],
    [100000, 1000, 8],
    [1, 100000, 4],
  ]) {
    const r = boardResolution('auto', w, h, dpr);
    assert(
      r.width >= 1 && r.height >= 1 && r.width <= 3840 && r.height <= 2160,
    );
  }
});
test('Invalid sizes, density and stored mode cannot allocate invalid buffers', () => {
  for (const value of [0, -2, NaN, Infinity, undefined]) {
    assert.deepEqual(boardResolution('unknown', value, value, value), {
      width: 1,
      height: 1,
    });
    assert.deepEqual(boardResolution('auto', 100, 50, value), {
      width: 100,
      height: 50,
    });
  }
});
test('Ordinary frames do not reallocate or clear an unchanged canvas', () => {
  let width = 1200,
    height = 750,
    writes = 0;
  const canvas = {
    get width() {
      return width;
    },
    set width(v) {
      width = v;
      writes++;
    },
    get height() {
      return height;
    },
    set height(v) {
      height = v;
      writes++;
    },
  };
  sizeBoardCanvas(canvas, '4k', 800, 500);
  assert.equal(writes, 2);
  for (let i = 0; i < 100; i++) sizeBoardCanvas(canvas, '4k', 800, 500);
  assert.equal(writes, 2);
  sizeBoardCanvas(canvas, 'auto', 800, 500, 1);
  assert.equal(width, 800);
  assert.equal(height, 500);
  assert.equal(writes, 4);
});

test('Portrait-to-wide transitions avoid a maximum-size intermediate surface', () => {
  let width = 1080,
    height = 2160;
  const surfaces = [];
  const canvas = {
    get width() {
      return width;
    },
    set width(v) {
      width = v;
      surfaces.push([width, height]);
    },
    get height() {
      return height;
    },
    set height(v) {
      height = v;
      surfaces.push([width, height]);
    },
  };
  sizeBoardCanvas(canvas, '4k', 800, 200);
  assert.deepEqual(surfaces, [
    [1080, 960],
    [3840, 960],
  ]);
  assert.equal(Math.max(...surfaces.map(([w, h]) => w * h * 4)), 14745600);
  surfaces.length = 0;
  sizeBoardCanvas(canvas, '4k', 300, 600);
  assert.deepEqual(surfaces, [
    [1080, 960],
    [1080, 2160],
  ]);
});
