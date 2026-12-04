import test from 'node:test';
import assert from 'node:assert/strict';
import { ageCombat } from '../viewer/inspector-stats.mjs';

function species(deviation = 0) {
  return {
    body: { attack_damage: 40 },
    competition: { enabled: true, damage: 5 },
    aging: {
      enabled: true,
      onset_age_steps: 30,
      onset_deviation_pct: deviation,
      combat: {
        maturity_age_steps: 10,
        birth_damage_multiplier: 0.25,
        senescent_decline_per_step: 0.02,
        minimum_damage_multiplier: 0.4,
      },
    },
  };
}

test('inspector derives juvenile, prime and senescent potential damage', () => {
  for (const [age, multiplier] of [
    [0, 0.25],
    [5, 0.625],
    [10, 1],
    [30, 1],
    [40, 0.8],
    [100, 0.4],
  ]) {
    assert.deepEqual(ageCombat({ id: 0, age }, species(), 100), {
      multiplier,
      attack: 40 * multiplier,
      competition: 5 * multiplier,
    });
  }
});

test('inspector uses the same unsigned onset draw as Python/native', () => {
  assert.equal(ageCombat({ id: 7, age: 40 }, species(20), 100).multiplier, 0.9);
  assert.equal(
    ageCombat({ id: 7, age: 40 }, species(20), '18446744073709551615')
      .multiplier,
    0.8200000000000001,
  );
});

test('legacy, disabled and imprecise-seed views do not invent an age scale', () => {
  assert.equal(
    ageCombat({ id: 0, age: 3 }, { body: { attack_damage: 40 } }, 100),
    null,
  );
  const settings = species();
  settings.aging.enabled = false;
  assert.equal(ageCombat({ id: 0, age: 3 }, settings, 100), null);
  assert.equal(
    ageCombat({ id: 0, age: 3 }, species(), Number.MAX_SAFE_INTEGER + 1),
    null,
  );
  assert.equal(ageCombat({ id: 0, age: 3 }, species(), 'not-a-seed'), null);
});
