import assert from 'node:assert/strict';
import test from 'node:test';
import { recentNaturalDeaths } from '../viewer/death-highlights.mjs';
import { metrics } from '../viewer/dashboard-stats.mjs';

test('Aging deaths use recorded positions and existing natural-death markers', () => {
  const frames = [
    {
      tick: 10,
      animals: [{ id: 4, species: 'antelope', x: 3, y: 2 }],
      events: [],
    },
    {
      tick: 11,
      animals: [],
      events: [{ kind: 'died', actor: 4, cause: 'aging', position: [2, 2] }],
    },
  ];
  const markers = recentNaturalDeaths(frames, 0, 1);
  assert.equal(markers.length, 1);
  assert.equal(markers[0].species, 'antelope');
  assert.equal(markers[0].cause, 'aging');
  assert.deepEqual(markers[0].position, [2, 2]);
  assert.equal(metrics.aging.get({ aging_deaths: 1 }), 1);
  assert.equal(metrics.aging.get({}), undefined);
});
