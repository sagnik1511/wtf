import test from 'node:test';
import assert from 'node:assert/strict';
import { ContestCounts } from '../viewer/competition.mjs';
import { Playback } from '../viewer/playback.mjs';
const won = { kind: 'contest_won', actor: 1, target: 2 };
const frame = (tick, n = 0) => ({
  tick,
  animals: [],
  events: Array.from({ length: n }, () => ({ ...won })),
});

test('Contest totals follow the playhead, rewind, and sequential chunks without prefix IO', async () => {
  const counts = new ContestCounts(),
    frames = [frame(0), frame(1, 1), frame(2, 2)];
  let calls = 0;
  const load = () => {
    calls++;
    throw new Error('Unexpected prefix IO');
  };
  await counts.move(frames, 0, 0, load, 1);
  assert.equal(counts.value.competitions, 0);
  await counts.move(frames, 0, 2, load, 1);
  assert.equal(counts.value.competitions, 3);
  await counts.move(frames, 0, 1, load, 1);
  assert.equal(counts.value.competitions, 1);
  await counts.move(frames, 0, 2, load, 1);
  await counts.move([frame(3, 1)], 3, 3, load, 2);
  assert.equal(counts.value.competitions, 4);
  assert.equal(calls, 0);
  assert.equal(counts.prefix.length, 2);
  assert(!Object.hasOwn(counts, 'frames'));
});

test('Distant jumps use only an earlier scalar prefix and expose gaps honestly', async () => {
  const counts = new ContestCounts();
  await counts.move(
    [frame(5, 1), frame(6, 2)],
    3,
    3,
    async (target) => {
      assert.equal(target, 2);
      return { frame_index: 2, competitions: 7, gaps: 0, tick: 2 };
    },
    1,
  );
  assert.equal(counts.value.competitions, 8);
  assert.equal(counts.value.gaps, 2);
  assert.equal(counts.prefix.length, 2); // No future frame counted yet.
  await counts.move(
    [frame(5, 1), frame(6, 2)],
    3,
    4,
    () => {
      throw new Error();
    },
    1,
  );
  assert.equal(counts.value.competitions, 10);
  counts.reset();
  assert.equal(counts.value.competitions, 0);
});

test('Reloaded chunks replace scalar prefixes; failed and stale prefix requests cannot poison totals', async () => {
  const counts = new ContestCounts();
  await counts.move([frame(0, 1)], 0, 0, null, 1);
  await counts.move([frame(0, 2)], 0, 0, null, 2);
  assert.equal(counts.value.competitions, 2);
  await assert.rejects(
    counts.move([frame(10)], 10, 10, async () => {
      throw new Error('retry');
    }),
    /retry/,
  );
  assert.equal(counts.value.competitions, 2);
  let finish;
  const pending = counts.move(
    [frame(10)],
    10,
    10,
    () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  );
  counts.reset();
  finish({ frame_index: 9, competitions: 99, gaps: 0, tick: 9 });
  assert.equal(await pending, false);
  assert.equal(counts.value.competitions, 0);
});

test('Playback totals survive chunks, backward seek and run changes with existing frame data', async () => {
  const frames = [frame(0), frame(1, 1), frame(2, 2), frame(3)];
  for (const f of frames) f.metrics = { food: 0, populations: {} };
  const manifest = {
    recording_version: 1,
    name: 'test',
    mode: 'train',
    recording: { frames_per_chunk: 2 },
    config: {
      world: { width: 2, height: 2 },
      species: {},
      resources: {},
      experiment: { runs: 2 },
    },
    runs: [1, 2].map((run) => ({
      run,
      frame_count: 4,
      chunk_count: 2,
      obstacles: [],
    })),
  };
  const load = async (path) => {
    if (path.endsWith('/metrics')) return [];
    const chunk = path.match(/\/chunks\/(\d+)$/);
    if (chunk)
      return frames.slice(Number(chunk[1]) * 2, Number(chunk[1]) * 2 + 2);
    const prefix = path.match(/\/event-counts\/(\d+)$/);
    if (prefix) {
      const i = Number(prefix[1]);
      return {
        frame_index: i,
        competitions: frames
          .slice(0, i + 1)
          .reduce((n, f) => n + f.events.length, 0),
        gaps: 0,
        tick: frames[i].tick,
      };
    }
    return manifest;
  };
  const player = new Playback(load, undefined, { eventCounts: true });
  assert.equal((await player.open('test')).event_counts.competitions, 0);
  assert.equal((await player.seek(3)).event_counts.competitions, 3);
  assert.equal((await player.seek(1)).event_counts.competitions, 1);
  assert.equal((await player.changeRun(2)).event_counts.competitions, 0);
});

async function olderServerFixture() {
  const { api } = await import('../viewer/api.mjs');
  const frames = [
    frame(0),
    frame(1, 1),
    frame(3),
    frame(4, 2),
    frame(8, 1),
    frame(9, 1),
  ];
  for (const f of frames) {
    f.metrics = { food: 0, populations: {} };
    f.events.push({ kind: 'contest_lost', actor: 2, target: 1 });
  }
  const manifest = {
    recording_version: 1,
    name: 'legacy-server',
    mode: 'train',
    recording: { frames_per_chunk: 2 },
    config: { world: { width: 2, height: 2 }, species: {}, resources: {} },
    runs: [1, 2].map((run) => ({
      run,
      frame_count: 6,
      chunk_count: 3,
      obstacles: [],
    })),
  };
  const requests = [],
    failure = {
      status: 404,
      error: 'Recording endpoint not found',
      chunk: null,
    };
  const load = (path) =>
    api(path, async () => {
      requests.push(path);
      let value = manifest,
        status = 200;
      if (path.endsWith('/metrics')) value = [];
      const chunk = path.match(/\/runs\/(\d+)\/chunks\/(\d+)$/);
      if (chunk) {
        if (failure.chunk && Number(chunk[2]) === 0) {
          status = 500;
          value = { error: failure.chunk };
        } else {
          value = frames
            .slice(Number(chunk[2]) * 2, Number(chunk[2]) * 2 + 2)
            .map((f) => (Number(chunk[1]) === 2 ? { ...f, events: [] } : f));
        }
      }
      if (path.includes('/event-counts/')) {
        status = failure.status;
        value = { error: failure.error };
      }
      return new Response(JSON.stringify(value), {
        status,
        headers: {
          'Content-Type': 'application/json',
          'X-WTF-Replay-Protocol': 'binary-v1',
        },
      });
    });
  const player = new Playback(load, undefined, { eventCounts: true });
  await player.open('legacy-server');
  requests.length = 0;
  return { player, requests, failure };
}

test('Old-server missing counter route cannot block distant seeks, rewinds, or run changes', async () => {
  const { player, requests } = await olderServerFixture();
  let state = await player.seek(5);
  assert.equal(state.frame_index, 5);
  assert.equal(state.event_counts.competitions, 5);
  assert.equal(state.event_counts.gaps, 4);
  assert.equal((await player.seek(1)).event_counts.competitions, 1);
  state = await player.seek(4);
  assert.equal(state.event_counts.competitions, 4);
  assert.equal(state.event_counts.gaps, 4);
  assert.equal((await player.changeRun(2)).event_counts.competitions, 0);
  assert.equal((await player.seek(5)).event_counts.competitions, 0);
  assert.equal(requests.filter((p) => p.includes('/event-counts/')).length, 1);
  assert(player.contests.prefix.length <= 3);
  // Reopening retries server capability, allowing a restarted server to be used.
  await player.open('legacy-server');
  await player.seek(5);
  assert.equal(requests.filter((p) => p.includes('/event-counts/')).length, 2);
});

test('Failed counters or missing recording data are not misclassified as old-server support', async () => {
  for (const [status, error] of [
    [500, 'Reader failed'],
    [404, 'Recording or chunk not found'],
    [403, 'Recording endpoint not found'],
  ]) {
    const { player, requests, failure } = await olderServerFixture();
    Object.assign(failure, { status, error });
    await assert.rejects(
      player.seek(5),
      (e) => e.status === status && e.message === error,
    );
    const counterRequest = requests.findIndex((p) =>
      p.includes('/event-counts/'),
    );
    assert(counterRequest >= 0);
    assert(
      !requests.slice(counterRequest + 1).some((p) => p.includes('/chunks/')),
    );
    assert.equal(player.eventCountsEndpoint, true);
  }
});

test('Fallback preserves real chunk failures and permits retry after the data is available', async () => {
  const { player, failure } = await olderServerFixture();
  failure.chunk = 'Stored prefix chunk failed';
  await assert.rejects(player.contestPrefix(3), /Stored prefix chunk failed/);
  failure.chunk = null;
  const state = await player.seek(5);
  assert.equal(state.frame_index, 5);
  assert.equal(state.event_counts.competitions, 5);
});

test('Superseded fallback work stops before scanning more old chunks', async () => {
  const { player } = await olderServerFixture();
  player.eventCountsEndpoint = false;
  let finish,
    calls = 0;
  player.loadJSON = async () => {
    calls++;
    return new Promise((resolve) => {
      finish = resolve;
    });
  };
  const pending = player.contestPrefix(3);
  player.contests.reset();
  finish([frame(0), frame(1, 1)]);
  await assert.rejects(pending, /Playback changed/);
  assert.equal(calls, 1);
});
