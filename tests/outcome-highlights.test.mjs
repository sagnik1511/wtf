import test from 'node:test';
import assert from 'node:assert/strict';
import {
  deathLabel,
  deathTitle,
  drawEventBadge,
  drawStarvation,
  starvationDamage,
  recentNaturalDeaths,
} from '../viewer/death-highlights.mjs';
import { drawContests, recentContests } from '../viewer/competition.mjs';
import { metrics } from '../viewer/dashboard-stats.mjs';

function context(width = 100, height = 80) {
  const labels = [],
    boxes = [],
    arcs = [];
  return {
    canvas: { width, height },
    labels,
    boxes,
    arcs,
    save() {},
    restore() {},
    beginPath() {},
    arc(x, y, r) {
      arcs.push({ x, y, r, color: this.strokeStyle });
    },
    fill() {},
    stroke() {},
    moveTo() {},
    lineTo() {},
    setLineDash() {},
    measureText(value) {
      return { width: value.length * 8 };
    },
    fillText(value, x, y, maxWidth) {
      labels.push({ value, x, y, maxWidth, color: this.fillStyle });
    },
    fillRect(x, y, w, h) {
      boxes.push({ x, y, w, h, color: this.fillStyle });
    },
  };
}

test('Death cause labels distinguish starvation and competition without guessing legacy causes', () => {
  assert.equal(deathLabel('starvation'), 'STARVED');
  assert.equal(deathTitle('starvation'), 'STARVATION DEATH');
  assert.equal(deathLabel('competition'), 'COMPETITION');
  assert.equal(deathTitle('competition'), 'COMPETITION DEATH');
  assert.equal(deathLabel('drowning'), 'DROWNED');
  assert.equal(deathLabel('stranding'), 'STRANDED');
  assert.equal(deathTitle('stranding'), 'STRANDING DEATH');
  assert.equal(deathLabel('aging'), 'AGED');
  assert.equal(deathLabel(undefined), 'DIED');
  assert.equal(deathTitle('unknown_old_cause'), 'NATURAL DEATH');
});

test('Only confirmed positive starvation damage enters current harm; no history retained', () => {
  const events = [
    { kind: 'damage_taken', actor: 7, amount: 1, cause: 'starvation' },
    { kind: 'damage_taken', actor: 7, amount: 0.5, cause: 'starvation' },
    ...[0, -1, null, Infinity, NaN].map((amount) => ({
      kind: 'damage_taken',
      actor: 8,
      amount,
      cause: 'starvation',
    })),
    { kind: 'damage_taken', actor: 9, amount: 5, cause: 'competition' },
    { kind: 'died', actor: 10, amount: 2, cause: 'starvation' },
  ];
  const before = structuredClone(events);
  assert.deepEqual([...starvationDamage(events)], [[7, 1.5]]);
  assert.equal(starvationDamage([]).size, 0);
  assert.equal(starvationDamage(null).size, 0);
  assert.deepEqual(events, before);
});

test('Active starvation marks living recorded victims only, in either theme', () => {
  const animals = [
    { id: 7, species: 'lynx', x: 0, y: 0 },
    { id: 8, species: 'gazelle', x: 1, y: 1, energy: 0 },
  ];
  const damage = new Map([
    [7, 1],
    [99, 2],
  ]);
  const colors = [];
  for (const light of [false, true]) {
    const ctx = context();
    drawStarvation(ctx, animals, damage, 20, 20, { light });
    assert.deepEqual(
      ctx.labels.map((v) => v.value),
      ['!'],
    );
    assert(ctx.labels[0].x >= 4 && ctx.labels[0].y >= 4);
    colors.push(ctx.labels[0].color);
    drawStarvation(ctx, animals, new Map(), 20, 20, { light });
    assert.equal(ctx.labels.length, 1);
    assert.deepEqual(ctx.canvas, { width: 100, height: 80 });
  }
  assert.notEqual(colors[0], colors[1]);
});

test('Long cause badges stay inside narrow canvas edges and never resize it', () => {
  for (const x of [-10, 0, 60, 200]) {
    const ctx = context(60);
    drawEventBadge(ctx, 'COMPETITION', x, 20, 60, '#fff3d6', '#846118');
    const box = ctx.boxes[0];
    assert(box.x >= 0 && box.x + box.w <= 60);
    assert(ctx.labels[0].maxWidth <= box.w);
    assert.deepEqual(ctx.canvas, { width: 60, height: 80 });
  }
});

test('Starvation and competition deaths retain distinct causes across chunks and rewind', () => {
  const previous = [
    { id: 7, species: 'lynx', x: 1, y: 1 },
    { id: 8, species: 'gazelle', x: 2, y: 1 },
  ];
  const frames = [
    {
      tick: 3,
      animals: [],
      events: [
        { kind: 'died', actor: 7, cause: 'starvation', position: [1, 1] },
        { kind: 'died', actor: 8, cause: 'competition', position: [2, 1] },
      ],
    },
  ];
  const markers = recentNaturalDeaths(frames, 3, 0, [], previous, 2);
  assert.deepEqual(
    markers.map((v) => [v.species, deathLabel(v.cause)]),
    [
      ['lynx', 'STARVED'],
      ['gazelle', 'COMPETITION'],
    ],
  );
  assert.equal(
    recentNaturalDeaths([{ tick: 4, animals: [], events: [] }], 4, 0, markers)
      .length,
    2,
  );
  assert.equal(
    recentNaturalDeaths(
      [{ tick: 2, animals: previous, events: [] }],
      2,
      0,
      markers,
    ).length,
    0,
  );
});

test('Competition outcomes use distinct halos without winner labels, including zero-damage contests', () => {
  for (const dark of [true, false]) {
    const frames = [
      {
        tick: 1,
        animals: [],
        events: [
          {
            kind: 'contest_won',
            actor: 7,
            target: 8,
            amount: 0,
            cause: 'aggression',
            position: [0, 0],
          },
          {
            kind: 'contest_lost',
            actor: 8,
            target: 7,
            amount: 0,
            cause: 'aggression',
            position: [1, 0],
          },
        ],
      },
    ];
    const ctx = context(100);
    drawContests(ctx, recentContests(frames, 0, 0), 20, 20, dark);
    assert.equal(ctx.labels.length, 0);
    assert.equal(ctx.boxes.length, 0);
    assert.equal(ctx.arcs.length, 3);
    assert.notEqual(ctx.arcs[0].color, ctx.arcs[2].color);
  }
});

test('Contest pulses expand the winner and contract the loser, with static reduced motion', () => {
  const marker = {
    actor: 1,
    target: 2,
    position: [1, 1],
    loser_position: [2, 1],
    age: 0,
  };
  const before = context(),
    after = context(),
    reduced = context();
  drawContests(before, [marker], 20, 20, true);
  drawContests(after, [{ ...marker, age: 6 }], 20, 20, true);
  drawContests(reduced, [{ ...marker, age: 6 }], 20, 20, true, {
    reducedMotion: true,
  });
  assert(after.arcs[0].r > before.arcs[0].r);
  assert(after.arcs[2].r < before.arcs[2].r);
  assert.deepEqual(before.arcs, reduced.arcs);
  assert.deepEqual(
    after.arcs.map((a) => [a.x, a.y]),
    before.arcs.map((a) => [a.x, a.y]),
  );
  assert.deepEqual(marker.position, [1, 1]);
});

test('Competition charts use stored species fields and preserve missing/gap values', () => {
  for (const [type, field] of [
    ['challengeAttempts', 'challenge_attempts'],
    ['contestWins', 'contest_wins'],
    ['contestLosses', 'contest_losses'],
    ['competitionDeaths', 'competition_deaths'],
    ['competitionEnergy', 'competition_energy'],
  ]) {
    assert.equal(metrics[type].get({ [field]: 3 }), 3);
    assert.equal(metrics[type].get({ [field]: 0 }), 0);
    assert.equal(metrics[type].get({ [field]: null }), null);
    assert.equal(metrics[type].get({}), undefined);
  }
});
