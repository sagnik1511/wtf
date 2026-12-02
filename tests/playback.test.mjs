import test from 'node:test';
import assert from 'node:assert/strict';
import { Playback } from '../viewer/playback.mjs';
import { recentBirths } from '../viewer/birth-highlights.mjs';

function setup(cycle, movement = false) {
  const manifest = {
    recording_version: 1,
    name: 'test',
    mode: 'train',
    recording: { frames_per_chunk: 3 },
    config: {
      ...(cycle ? { day_night: cycle } : {}),
      world: { width: 8, height: 8 },
      resources: { capacity_per_patch: 20 },
      species: { prey: { diet: 'resource' } },
    },
    runs: [
      { run: 1, obstacles: [], frame_count: 8 },
      { run: 2, obstacles: [[1, 1]], frame_count: 2 },
    ],
  };
  const calls = [];
  const p = new Playback(
    async (path) => {
      calls.push(path);
      assert.ok(!path.includes('/api/step'));
      if (path === '/api/recordings/test') return manifest;
      if (path.endsWith('/metrics')) {
        const run = Number(path.match(/runs\/(\d+)/)[1]);
        return Array.from(
          { length: manifest.runs[run - 1].frame_count },
          (_, tick) => ({ tick, populations: { prey: 4 }, food: 10 * run }),
        );
      }
      if (path.includes('/movement/')) {
        const url = new URL(path, 'http://localhost');
        const index = Number(url.pathname.split('/').at(-1));
        return {
          ...(url.searchParams.get('by_species') === '1'
            ? {
                by_species: Object.fromEntries(
                  Object.keys(manifest.config.species).map((name) => [
                    name,
                    {
                      species: name,
                      width: 8,
                      height: 8,
                      counts: Array(64).fill(0),
                    },
                  ]),
                ),
              }
            : {}),
          ...(url.searchParams.has('species')
            ? { species: url.searchParams.get('species') }
            : {}),
          width: 8,
          height: 8,
          counts: Array(64).fill(0),
          arrivals: 0,
          maximum: 0,
          frame_index: index,
          tick: index,
        };
      }
      const match = path.match(/runs\/(\d+)\/chunks\/(\d+)$/);
      const run = Number(match[1]),
        chunk = Number(match[2]),
        count = manifest.runs[run - 1].frame_count;
      return Array.from({ length: Math.min(3, count - chunk * 3) }, (_, i) => ({
        tick: chunk * 3 + i,
        animals: [],
        resources: [],
        metrics: {
          tick: chunk * 3 + i,
          populations: { prey: 4 },
          food: 10 * run,
        },
        ...(i === 0
          ? {
              diagnostics: {
                7: { tick: chunk * 3, action_values: { rest: 1 } },
              },
            }
          : {}),
      }));
    },
    undefined,
    { movement },
  );
  return { p, calls, manifest };
}

test('Playback reads one bounded chunk and reuses it for local frames', async () => {
  const { p, calls } = setup();
  await p.open('test');
  assert.equal(calls.length, 3);
  await p.advance();
  await p.advance();
  assert.equal(calls.length, 3);
  assert.equal(p.snapshot(7).selected.tick, 0);
  await p.advance();
  assert.equal(calls.length, 4);
  assert.equal(p.frames.length, 3);
  assert.equal(p.snapshot().tick, 3);
  assert.equal(p.snapshot(7).selected.tick, 3);
  await p.seek(7);
  assert.equal(p.frames.length, 2);
  assert.equal(p.snapshot().tick, 7);
  await p.seek(0);
  assert.equal(p.frames.length, 3);
  assert.equal(p.snapshot().tick, 0);
});
test('Playback handles run boundaries, end, and arbitrary seeking', async () => {
  const { p } = setup();
  await p.open('test');
  await p.seek(7);
  assert.equal(p.atEnd, false);
  await p.advance();
  assert.equal(p.run.run, 2);
  assert.equal(p.frameIndex, 0);
  await p.advance();
  assert.equal(p.atEnd, true);
  await p.advance();
  assert.equal(p.frameIndex, 1);
  await p.changeRun(1);
  assert.equal(p.snapshot().tick, 0);
  await assert.rejects(p.seek(-1));
  await assert.rejects(p.seek(8));
  await assert.rejects(p.changeRun(99));
});

test('Kill markers identify removed prey from the attacking predator direction', async () => {
  const { recentKills } = await import('../viewer/kill-highlights.mjs');
  const frame = {
    tick: 10,
    animals: [{ id: 4, x: 3, y: 2, heading: 1 }],
    events: [
      { kind: 'kill', actor: 4, target: 8 },
      { kind: 'died', actor: 9, cause: 'starvation' },
    ],
  };
  const markers = recentKills([frame], 0, 0);
  assert.equal(markers.length, 1);
  assert.deepEqual(markers[0].position, [4, 2]);
  assert.equal(markers[0].actor, 4);
  assert.equal(markers[0].target, 8);
  // Do not invent a position if the hunter also disappeared this step.
  assert.equal(
    recentKills([{ ...frame, animals: [] }], 0, 0)[0].position,
    null,
  );
});
test('Kill markers expire, do not show future events, and stay bounded', async () => {
  const { recentKills, KILL_HOLD_FRAMES } = await import(
    '../viewer/kill-highlights.mjs'
  );
  const frames = Array.from({ length: 20 }, (_, tick) => ({
    tick,
    animals: [{ id: 4, x: 2, y: 2, heading: 0 }],
    events: tick === 2 ? [{ kind: 'kill', actor: 4, target: 8 }] : [],
  }));
  assert.equal(recentKills(frames, 0, 1).length, 0);
  assert.equal(recentKills(frames, 0, 2).length, 1);
  assert.equal(recentKills(frames, 0, 2 + KILL_HOLD_FRAMES).length, 0);
  const crowded = {
    ...frames[2],
    events: Array.from({ length: 100 }, (_, i) => ({
      kind: 'kill',
      actor: 4,
      target: i,
    })),
  };
  assert.equal(recentKills([crowded], 0, 0).length, 32);
});
test('Sequential chunk transitions retain kill markers without retaining frames', async () => {
  const metadata = {
    recording_version: 1,
    name: 'kills',
    mode: 'train',
    recording: { frames_per_chunk: 3 },
    config: {
      world: { width: 8, height: 8 },
      resources: { capacity_per_patch: 20 },
      species: { prey: { diet: 'resource' } },
    },
    runs: [
      { run: 1, obstacles: [], frame_count: 6 },
      { run: 2, obstacles: [], frame_count: 3 },
    ],
  };
  const p = new Playback(async (path) => {
    if (path === '/api/recordings/kills') return metadata;
    if (path.endsWith('/metrics')) {
      const run = Number(path.match(/runs\/(\d+)/)[1]);
      return Array.from(
        { length: metadata.runs[run - 1].frame_count },
        (_, tick) => ({ tick, populations: { prey: 4 }, food: 10 * run }),
      );
    }
    const match = path.match(/runs\/(\d+)\/chunks\/(\d+)$/),
      run = Number(match[1]),
      chunk = Number(match[2]);
    return Array.from({ length: 3 }, (_, i) => ({
      tick: chunk * 3 + i,
      animals: [{ id: 4, x: 3, y: 2, heading: 1 }],
      metrics: {
        tick: chunk * 3 + i,
        populations: { prey: 4 },
        food: 10 * run,
      },
      events:
        run === 1 && chunk === 0 && i === 2
          ? [{ kind: 'kill', actor: 4, target: 8 }]
          : [],
    }));
  });
  await p.open('kills');
  await p.seek(2);
  assert.equal(p.snapshot().kill_highlights.length, 1);
  await p.advance();
  assert.equal(p.snapshot().kill_highlights[0].age, 1);
  assert.equal(p.frames.length, 3);
  await p.seek(1);
  assert.equal(p.snapshot().kill_highlights.length, 0);
  await p.seek(2);
  await p.changeRun(2);
  assert.equal(p.snapshot().kill_highlights.length, 0);
});

test('Chart history survives chunk boundaries and random seeks without future data', async () => {
  const { p, calls } = setup();
  await p.open('test');
  assert.deepEqual(
    p.snapshot().history.map((m) => m.tick),
    [0],
  );
  await p.seek(2);
  await p.advance();
  assert.deepEqual(
    p.snapshot().history.map((m) => m.tick),
    [0, 1, 2, 3],
  );
  assert.equal(p.frames.length, 3);
  await p.seek(7);
  assert.deepEqual(
    p.snapshot().history.map((m) => m.tick),
    [0, 1, 2, 3, 4, 5, 6, 7],
  );
  assert.equal(p.frames.length, 2);
  await p.seek(1);
  assert.deepEqual(
    p.snapshot().history.map((m) => m.tick),
    [0, 1],
  );
  assert.equal(calls.filter((path) => path.endsWith('/metrics')).length, 1);
  await p.changeRun(2);
  assert.deepEqual(p.snapshot().history, [
    { tick: 0, populations: { prey: 4 }, food: 20 },
  ]);
});

test('Chart appends the exact current frame between sampled metrics', async () => {
  const { p } = setup();
  await p.open('test');
  p.metrics = [
    { tick: 0, populations: { prey: 4 }, food: 10 },
    { tick: 4, populations: { prey: 4 }, food: 10 },
  ];
  await p.seek(3);
  assert.deepEqual(
    p.snapshot().history.map((m) => m.tick),
    [0, 3],
  );
  await p.seek(4);
  assert.deepEqual(
    p.snapshot().history.map((m) => m.tick),
    [0, 4],
  );
  assert.equal(p.metrics.length, 2);
});

test('Natural death markers recover final positions for prey and predators', async () => {
  const { recentNaturalDeaths } = await import(
    '../viewer/death-highlights.mjs'
  );
  const prey = { id: 7, species: 'prey', x: 1, y: 2, heading: 1 },
    predator = { id: 8, species: 'predator', x: 5, y: 6, heading: 3 };
  const frames = [
    { tick: 0, animals: [prey, predator], events: [] },
    {
      tick: 1,
      animals: [predator],
      events: [
        { kind: 'moved', actor: 7 },
        { kind: 'died', actor: 7, cause: 'starvation' },
      ],
    },
    {
      tick: 2,
      animals: [],
      events: [
        { kind: 'movement_blocked', actor: 8 },
        { kind: 'died', actor: 8, cause: 'starvation' },
      ],
    },
  ];
  const markers = recentNaturalDeaths(frames, 0, 2);
  assert.deepEqual(
    markers.map((m) => m.position),
    [
      [2, 2],
      [5, 6],
    ],
  );
  assert.deepEqual(
    markers.map((m) => m.species),
    ['prey', 'predator'],
  );
  assert.deepEqual(
    markers.map((m) => m.age),
    [1, 0],
  );
});
test('Natural deaths exclude predation, stay bounded, and never show future events', async () => {
  const { recentNaturalDeaths } = await import(
    '../viewer/death-highlights.mjs'
  );
  const animal = { id: 7, species: 'prey', x: 1, y: 2, heading: 1 };
  const frames = Array.from({ length: 20 }, (_, tick) => ({
    tick,
    animals: tick === 0 ? [animal] : [],
    events:
      tick === 1
        ? [
            { kind: 'died', actor: 7, cause: 'starvation' },
            { kind: 'died', actor: 8, cause: 'predation' },
            { kind: 'kill', actor: 9, target: 10 },
            { kind: 'died', actor: 10, cause: '' },
          ]
        : [],
  }));
  assert.equal(recentNaturalDeaths(frames, 0, 0).length, 0);
  assert.equal(recentNaturalDeaths(frames, 0, 1).length, 1);
  assert.equal(recentNaturalDeaths(frames, 0, 15).length, 0);
  const crowded = {
    tick: 0,
    animals: [],
    events: Array.from({ length: 100 }, (_, actor) => ({
      kind: 'died',
      actor,
      cause: 'starvation',
    })),
  };
  assert.equal(recentNaturalDeaths([crowded], 0, 0).length, 32);
});
test('Sampled recordings do not invent natural death positions across missing steps', async () => {
  const { recentNaturalDeaths } = await import(
    '../viewer/death-highlights.mjs'
  );
  const animal = { id: 7, species: 'prey', x: 1, y: 2, heading: 1 };
  const frames = [
    { tick: 0, animals: [animal], events: [] },
    {
      tick: 10,
      animals: [],
      events: [{ kind: 'died', actor: 7, cause: 'starvation' }],
    },
  ];
  assert.equal(recentNaturalDeaths(frames, 0, 1)[0].position, null);
  assert.equal(recentNaturalDeaths(frames, 0, 1)[0].species, 'prey');
  frames[1].events[0].position = [3, 4];
  assert.deepEqual(recentNaturalDeaths(frames, 0, 1)[0].position, [3, 4]);
});
test('Natural death effects locate first-frame chunk deaths and survive seeking', async () => {
  const metadata = {
    recording_version: 1,
    name: 'deaths',
    mode: 'train',
    recording: { frames_per_chunk: 3 },
    config: {
      world: { width: 8, height: 8 },
      resources: { capacity_per_patch: 20 },
      species: { prey: { diet: 'resource' } },
    },
    runs: [
      { run: 1, obstacles: [], frame_count: 6 },
      { run: 2, obstacles: [], frame_count: 3 },
    ],
  };
  const p = new Playback(async (path) => {
    if (path === '/api/recordings/deaths') return metadata;
    const run = Number(path.match(/runs\/(\d+)/)[1]);
    if (path.endsWith('/metrics'))
      return Array.from(
        { length: metadata.runs[run - 1].frame_count },
        (_, tick) => ({ tick, populations: { prey: 1 }, food: 10 }),
      );
    const chunk = Number(path.match(/chunks\/(\d+)$/)[1]);
    return Array.from({ length: 3 }, (_, i) => {
      const tick = chunk * 3 + i;
      return {
        tick,
        animals:
          run === 1 && tick >= 3
            ? []
            : [{ id: 7, species: 'prey', x: 1, y: 2, heading: 1 }],
        metrics: { tick, populations: { prey: 1 }, food: 10 },
        events:
          run === 1 && tick === 3
            ? [
                { kind: 'moved', actor: 7 },
                { kind: 'died', actor: 7, cause: 'starvation' },
              ]
            : [],
      };
    });
  });
  await p.open('deaths');
  await p.seek(2);
  await p.advance();
  assert.deepEqual(p.snapshot().natural_death_highlights[0].position, [2, 2]);
  assert.equal(p.snapshot().kill_highlights.length, 0);
  await p.advance();
  assert.equal(p.snapshot().natural_death_highlights[0].age, 1);
  await p.seek(0);
  assert.equal(p.snapshot().natural_death_highlights.length, 0);
  // Directly seek to the first frame of a new chunk: read the preceding
  // positions rather than keeping the old world chunk in memory.
  await p.seek(3);
  assert.deepEqual(p.snapshot().natural_death_highlights[0].position, [2, 2]);
  assert.equal(p.frames.length, 3);
  assert.equal(p.previousAgents.length, 1);
  await p.changeRun(2);
  assert.equal(p.snapshot().natural_death_highlights.length, 0);
});

test('Advance returns a ready-to-render snapshot with selected agent diagnostics', async () => {
  const { p } = setup();
  await p.open('test');
  const next = await p.advance(7);
  assert.equal(next.tick, 1);
  assert.deepEqual(next.selected, p.snapshot(7).selected);
  assert.equal(next.selected.tick, 0);
  const sought = await p.seek(4, 7);
  assert.equal(sought.tick, 4);
  assert.equal(sought.selected.tick, 3);
});

test('Newborns survive chunk transitions and seeking with lineage and diagnostics', async () => {
  const config = {
    world: { width: 8, height: 8 },
    resources: { capacity_per_patch: 20 },
    species: { prey: { diet: 'resource' } },
  };
  const metadata = {
    recording_version: 1,
    name: 'births',
    mode: 'train',
    recording: { frames_per_chunk: 2 },
    config,
    runs: [{ run: 1, obstacles: [], frame_count: 4 }],
  };
  const parent = {
    id: 0,
    x: 2,
    y: 2,
    species: 'prey',
    parent_id: -1,
    generation: 0,
  };
  const child = {
    id: 1,
    x: 2,
    y: 3,
    species: 'prey',
    parent_id: 0,
    generation: 1,
  };
  const p = new Playback(async (path) => {
    if (path === '/api/recordings/births') return metadata;
    if (path.endsWith('/metrics'))
      return [0, 1, 2, 3].map((tick) => ({
        tick,
        food: 10,
        populations: { prey: tick >= 2 ? 2 : 1 },
      }));
    const chunk = Number(path.match(/chunks\/(\d+)$/)[1]);
    return [0, 1].map((i) => {
      const tick = chunk * 2 + i;
      return {
        tick,
        animals: tick >= 2 ? [parent, child] : [parent],
        metrics: {
          tick,
          food: 10,
          populations: { prey: tick >= 2 ? 2 : 1 },
          births: { prey: tick >= 2 ? 1 : 0 },
        },
        events: tick === 2 ? [{ kind: 'born', actor: 0, target: 1 }] : [],
        diagnostics: tick >= 2 ? { 1: { tick, algorithm: 'q_learning' } } : {},
      };
    });
  });
  await p.open('births');
  await p.seek(1);
  assert.equal(p.snapshot(1).animals.length, 1);
  const born = await p.advance(1);
  assert.deepEqual(born.animals[1], child);
  assert.equal(born.selected.algorithm, 'q_learning');
  assert.equal(born.metrics.births.prey, 1);
  assert.deepEqual(
    born.history.map((m) => m.populations.prey),
    [1, 1, 2],
  );
  assert.equal(born.kill_highlights.length, 0);
  assert.equal(born.natural_death_highlights.length, 0);
  await p.seek(0, 1);
  assert.equal(p.snapshot(1).selected, undefined);
  assert.equal(p.snapshot(1).animals.length, 1);
});

test('Birth markers use recorded newborn positions and ignore other events', async () => {
  const { recentBirths } = await import('../viewer/birth-highlights.mjs');
  const frames = [
    {
      tick: 100,
      animals: [{ id: 9, species: 'prey', x: 3, y: 4 }],
      events: [
        { kind: 'born', actor: 2, target: 9 },
        { kind: 'kill', actor: 2, target: 7 },
        { kind: 'died', actor: 8 },
      ],
    },
  ];
  assert.deepEqual(recentBirths(frames, 20, 0), [
    {
      actor: 2,
      target: 9,
      species: 'prey',
      tick: 100,
      frame_index: 20,
      position: [3, 4],
      age: 0,
    },
  ]);
  frames[0].animals = [];
  assert.equal(recentBirths(frames, 20, 0)[0].position, null);
  assert.deepEqual(recentBirths([{ animals: [] }], 0, 0), []);
});
test('Birth markers expire, deduplicate, stay bounded and exclude future births', async () => {
  const { recentBirths, BIRTH_HOLD_FRAMES } = await import(
    '../viewer/birth-highlights.mjs'
  );
  const frames = Array.from({ length: 20 }, (_, tick) => ({
    tick,
    animals: [],
    events: tick === 2 ? [{ kind: 'born', actor: 1, target: 2 }] : [],
  }));
  assert.equal(recentBirths(frames, 0, 1).length, 0);
  const born = recentBirths(frames, 0, 2);
  assert.equal(recentBirths(frames, 0, 3, born).length, 1);
  assert.equal(recentBirths(frames, 0, 3, born)[0].age, 1);
  assert.equal(recentBirths(frames, 0, 2 + BIRTH_HOLD_FRAMES, born).length, 0);
  assert.equal(recentBirths(frames, 0, 1, born).length, 0);
  const crowded = {
    tick: 0,
    animals: [],
    events: Array.from({ length: 100 }, (_, target) => ({
      kind: 'born',
      actor: 1,
      target,
    })),
  };
  assert.equal(recentBirths([crowded], 0, 0).length, 32);
});
test('Birth highlights carry across sequential chunks and reset across runs and seeks', async () => {
  const metadata = {
    recording_version: 1,
    name: 'birth-markers',
    mode: 'train',
    recording: { frames_per_chunk: 3 },
    config: {
      world: { width: 8, height: 8 },
      resources: { capacity_per_patch: 20 },
      species: { prey: { diet: 'resource' } },
    },
    runs: [
      { run: 1, obstacles: [], frame_count: 6 },
      { run: 2, obstacles: [], frame_count: 3 },
    ],
  };
  const p = new Playback(async (path) => {
    if (path === '/api/recordings/birth-markers') return metadata;
    if (path.endsWith('/metrics')) return [];
    const [, run, chunk] = path
      .match(/runs\/(\d+)\/chunks\/(\d+)$/)
      .map(Number);
    return Array.from({ length: 3 }, (_, i) => ({
      tick: chunk * 3 + i,
      animals:
        run === 1 && chunk * 3 + i >= 2
          ? [{ id: 8, species: 'prey', x: 2, y: 3 }]
          : [],
      metrics: { tick: chunk * 3 + i, populations: { prey: 1 }, food: 10 },
      events:
        run === 1 && chunk === 0 && i === 2
          ? [{ kind: 'born', actor: 1, target: 8 }]
          : [],
    }));
  });
  await p.open('birth-markers');
  await p.seek(2);
  assert.equal(p.snapshot().birth_highlights.length, 1);
  const next = await p.advance();
  assert.equal(next.birth_highlights[0].age, 1);
  assert.deepEqual(next.birth_highlights[0].position, [2, 3]);
  assert.equal(p.frames.length, 3);
  await p.seek(1);
  assert.equal(p.snapshot().birth_highlights.length, 0);
  await p.seek(2);
  await p.changeRun(2);
  assert.equal(p.snapshot().birth_highlights.length, 0);
});

test('All ten recorded runs are selectable and advance sequentially to the final run', async () => {
  const runs = Array.from({ length: 10 }, (_, i) => ({
    run: i + 1,
    frame_count: 2,
    obstacles: [],
    seed: i,
    complete: true,
  }));
  const metadata = {
    recording_version: 1,
    name: 'ten',
    status: 'complete',
    mode: 'train',
    recording: { frames_per_chunk: 2 },
    config: {
      world: { width: 8, height: 8 },
      resources: { capacity_per_patch: 20 },
      species: { prey: { diet: 'resource' } },
      experiment: { runs: 10 },
    },
    runs,
  };
  const p = new Playback(async (path) => {
    if (path === '/api/recordings/ten') return metadata;
    if (path.endsWith('/metrics')) return [];
    return [0, 1].map((tick) => ({
      tick,
      animals: [],
      events: [],
      metrics: { tick, populations: { prey: 0 }, food: 0 },
    }));
  });
  await p.open('ten');
  assert.equal(p.runs.length, 10);
  for (let run = 1; run <= 10; run++) {
    assert.equal(p.run.run, run);
    await p.advance();
    assert.equal(p.snapshot().done, run === 10);
    if (run < 10) await p.advance();
    assert.equal(p.frames.length, 2);
  }
  for (const run of [10, 1, 7, 3]) {
    const state = await p.changeRun(run);
    assert.equal(state.run, run);
    assert.equal(state.frame_index, 0);
  }
});

test('Playback waits for writing recordings, refreshes a stale run list and stops after completion', async () => {
  let clock = 0,
    finished = false,
    metadataCalls = 0;
  const base = {
    recording_version: 1,
    name: 'growing',
    status: 'writing',
    mode: 'train',
    recording: { frames_per_chunk: 2 },
    config: {
      world: { width: 8, height: 8 },
      resources: { capacity_per_patch: 20 },
      species: { prey: { diet: 'resource' } },
      experiment: { runs: 2 },
    },
  };
  const p = new Playback(
    async (path) => {
      if (path === '/api/recordings/growing') {
        metadataCalls++;
        return {
          ...base,
          status: finished ? 'complete' : 'writing',
          runs: [
            { run: 1, frame_count: 2, obstacles: [], complete: finished },
            ...(finished
              ? [{ run: 2, frame_count: 2, obstacles: [], complete: true }]
              : []),
          ],
        };
      }
      if (path.endsWith('/metrics')) return [];
      return [0, 1].map((tick) => ({
        tick,
        animals: [],
        events: [],
        metrics: { tick, populations: { prey: 0 }, food: 0 },
      }));
    },
    () => clock,
  );
  await p.open('growing');
  await p.advance();
  assert.equal(p.snapshot().done, false);
  assert.equal(p.snapshot().waiting, true);
  for (let i = 0; i < 5; i++) await p.advance();
  assert.equal(metadataCalls, 1); // No per-frame metadata requests while waiting.
  finished = true;
  clock = 2000;
  const next = await p.advance();
  assert.equal(metadataCalls, 2);
  assert.equal(p.runs.length, 2);
  assert.equal(next.run, 2);
  assert.equal(next.frame_index, 0);
  await p.advance();
  assert.equal(p.snapshot().done, true);
});

test('Metadata refresh extends a partial chunk and clears waiting after a recording finishes', async () => {
  let clock = 0,
    count = 1,
    complete = false;
  const p = new Playback(
    async (path) => {
      if (path === '/api/recordings/partial')
        return {
          recording_version: 1,
          name: 'partial',
          status: complete ? 'complete' : 'writing',
          mode: 'train',
          recording: { frames_per_chunk: 3 },
          config: {
            world: { width: 8, height: 8 },
            resources: { capacity_per_patch: 20 },
            species: {},
          },
          runs: [{ run: 1, frame_count: count, obstacles: [], complete }],
        };
      if (path.endsWith('/metrics')) return [];
      return Array.from({ length: count }, (_, tick) => ({
        tick,
        animals: [],
        events: [],
        metrics: { tick, populations: {}, food: 0 },
      }));
    },
    () => clock,
  );
  await p.open('partial');
  assert.equal(p.snapshot().waiting, true);
  count = 3;
  complete = true;
  clock = 2000;
  const next = await p.advance();
  assert.equal(next.tick, 1);
  assert.equal(p.frames.length, 3);
  await p.advance();
  assert.equal(p.snapshot().done, true);
  assert.equal(p.snapshot().waiting, false);
});

test('Paired birth highlights retain both parents through chunk carry and legacy events still work', () => {
  const frames = [
    {
      tick: 5,
      animals: [{ id: 12, species: 'prey', x: 3, y: 4 }],
      events: [{ kind: 'born', actor: 2, mate: 7, target: 12 }],
    },
  ];
  const markers = recentBirths(frames, 0, 0);
  assert.equal(markers[0].actor, 2);
  assert.equal(markers[0].mate, 7);
  const carried = recentBirths(
    [{ tick: 6, animals: [], events: [] }],
    1,
    0,
    markers,
  );
  assert.equal(carried[0].mate, 7);
});

test('Playback preserves cycle metadata on seek and run changes without frame additions', async () => {
  const cycle = { enabled: true, cycle_steps: 100, start_phase: 0.25 };
  const { p } = setup(cycle);
  await p.open('test');
  assert.deepEqual(p.snapshot().day_night, cycle);
  await p.seek(7);
  assert.deepEqual(p.snapshot().day_night, cycle);
  await p.changeRun(2);
  assert.deepEqual(p.snapshot().day_night, cycle);
  const old = setup().p;
  await old.open('test');
  assert.equal('day_night' in old.snapshot(), false);
});

test('Playback movement follows time without prefix requests for local steps or rewinds', async () => {
  const { p, calls } = setup(undefined, true);
  await p.open('test');
  const buffer = p.movement.map.counts.buffer;
  await p.advance();
  await p.advance();
  await p.seek(1);
  assert.equal(calls.filter((p) => p.includes('/movement/')).length, 0);
  assert.equal(p.movement.map.frame_index, 1);
  await p.seek(7);
  assert.equal(calls.filter((p) => p.includes('/movement/')).length, 1);
  await p.seek(6);
  await p.seek(7);
  assert.equal(calls.filter((p) => p.includes('/movement/')).length, 1);
  await p.seek(0);
  assert.equal(p.movement.map.arrivals, 0);
  assert.equal(p.movement.map.counts.buffer, buffer);
  await p.changeRun(2);
  assert.equal(p.movement.map.frame_index, 0);
  assert.equal(p.movement.map.arrivals, 0);
});

test('Playback opens and seeks original episode IDs when only the scheduled tail is recorded', async () => {
  const metadata = {
    recording_version: 1,
    status: 'complete',
    name: 'tail',
    mode: 'train',
    config: {
      world: { width: 8, height: 8 },
      experiment: { runs: 10 },
      resources: { capacity_per_patch: 20 },
      species: { prey: { diet: 'resource' } },
    },
    recording: { frames_per_chunk: 64, record_last_episodes: 2 },
    runs: [9, 10].map((run) => ({
      run,
      frame_count: 2,
      chunk_count: 1,
      obstacles: [],
    })),
  };
  const calls = [];
  const player = new Playback(async (path) => {
    calls.push(path);
    if (path === '/api/recordings/tail') return metadata;
    if (path.endsWith('/metrics')) return [];
    const match = path.match(/\/runs\/(9|10)\/chunks\/0$/);
    assert.ok(match, path);
    return [0, 1].map((tick) => ({
      tick,
      animals: [],
      resources: [],
      metrics: { tick, food: 1, populations: { prey: 0 } },
    }));
  });
  await player.open('tail');
  assert.equal(player.snapshot().run, 9);
  assert.equal(player.snapshot().total_runs, 10);
  await player.seek(1);
  await player.advance();
  assert.equal(player.snapshot().run, 10);
  await player.seek(1);
  assert.equal(player.atEnd, true);
  await player.changeRun(9);
  assert.equal(player.snapshot().tick, 0);
  assert.ok(calls.every((path) => !path.includes('/runs/1/')));
});

test('Movement species selection reuses cumulative grids without I/O', async () => {
  const { p, calls, manifest } = setup(undefined, true);
  manifest.config.species['field mouse'] = { diet: 'resource' };
  await p.open('test');
  await p.seek(7);
  const chunks = () => calls.filter((path) => path.includes('/chunks/')).length;
  const before = chunks();
  const all = p.snapshot().movement_heatmap;
  const callCount = calls.length;
  const filtered = await p.selectMovementSpecies('field mouse');
  assert.equal(calls.length, callCount);
  assert.equal(filtered.movement_heatmap.species, 'field mouse');
  assert.equal(filtered.movement_heatmap.frame_index, 7);
  assert.notEqual(filtered.movement_heatmap.counts, all.counts);
  assert(calls.at(-1).endsWith('/movement/7?by_species=1'));
  assert.equal(chunks(), before);
  const map = filtered.movement_heatmap;
  await p.selectMovementSpecies('field mouse');
  assert.equal(p.snapshot().movement_heatmap, map);
  await p.seek(6);
  assert.equal(p.snapshot().movement_heatmap.species, 'field mouse');
  await p.selectMovementSpecies(null);
  assert.equal(p.snapshot().movement_heatmap.species, null);
  await assert.rejects(
    p.selectMovementSpecies('unknown'),
    /Unknown movement species/,
  );
  await p.changeRun(2);
  assert.equal(p.snapshot().movement_heatmap.species, null);
});

test('A failed grouped prefix can be retried without changing the replay position', async () => {
  const { p } = setup(undefined, true);
  await p.open('test');
  const loader = p.loadJSON;
  p.loadJSON = async (path) => {
    if (path.includes('/movement/'))
      throw new Error('temporary prefix failure');
    return loader(path);
  };
  await assert.rejects(p.seek(7), /temporary prefix failure/);
  assert.equal(p.frameIndex, 0);
  assert.throws(() => p.snapshot(), /seek incomplete/);
  await assert.rejects(p.selectMovementSpecies('prey'), /seek incomplete/);
  p.loadJSON = loader;
  const snapshot = await p.seek(7);
  assert.equal(snapshot.movement_heatmap.frame_index, 7);
  assert.equal(snapshot.movement_by_species.prey.frame_index, 7);
});

test('A failed run-metrics load cannot relabel the preceding run frames', async () => {
  const { p } = setup(undefined, true);
  await p.open('test');
  const loader = p.loadJSON;
  p.loadJSON = async (path) => {
    if (path.includes('/runs/2/metrics'))
      throw new Error('temporary metrics failure');
    return loader(path);
  };
  await assert.rejects(p.changeRun(2), /temporary metrics failure/);
  assert.equal(p.frames.length, 0);
  assert.equal(p.chunkIndex, -1);
  assert.throws(() => p.snapshot(), /seek incomplete/);
  await assert.rejects(p.selectMovementSpecies('prey'), /seek incomplete/);
  p.loadJSON = loader;
  const snapshot = await p.changeRun(2);
  assert.equal(snapshot.run, 2);
  assert.equal(snapshot.metrics.food, 20);
});

test('Aquatic settings are projected from metadata across seeks without modifying frames', async () => {
  const { p, manifest } = setup();
  const aquatic = {
    capacity_per_patch: 10,
    initial_quantity_per_patch: 4,
    growth_per_step: 0.2,
    appearance: 'algae',
  };
  manifest.config.aquatic_resources = aquatic;
  await p.open('test');
  assert.deepEqual(p.snapshot().aquatic_resources, aquatic);
  assert(p.frames.every((frame) => !Object.hasOwn(frame, 'aquatic_resources')));
  await p.seek(6);
  assert.deepEqual(p.snapshot().aquatic_resources, aquatic);
  await p.seek(0);
  assert.deepEqual(p.snapshot().aquatic_resources, aquatic);
  const legacy = setup().p;
  await legacy.open('test');
  assert.equal(Object.hasOwn(legacy.snapshot(), 'aquatic_resources'), false);
});
