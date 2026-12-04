import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { ageCombat } from '../viewer/inspector-stats.mjs';

class Element {
  children = [];
  hidden = false;
  append(...children) {
    this.children.push(...children);
  }
  replaceChildren(...children) {
    this.children = children;
  }
}

async function fixture() {
  const source = await readFile(
    new URL('../viewer/app.js', import.meta.url),
    'utf8',
  );
  const elements = new Map();
  const $ = (id) => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  const animal = {
    id: 0,
    species: 'coastal grazers',
    sex: 'female',
    generation: 2,
    age: 103,
    health: 75.25,
    energy: 42.75,
    x: 3,
    y: 9,
    parent_id: 1,
    second_parent_id: 2,
    last_action: 'rest',
    last_reward: 0,
  };
  const context = vm.createContext({
    $,
    selected: 0,
    ageCombat,
    state: {
      animals: [animal],
      selected: null,
      events: [],
      tick: 103,
      run: 1,
      frame_index: 103,
    },
    document: { createElement: () => new Element() },
    player: { id: 'recording' },
    animalBrain: { update() {} },
    brainExplanation: { update() {} },
    brainContext() {},
    selectedTracking: () => null,
    inspectorHistory: { clear() {} },
    playing: false,
    busy: false,
    terrain: null,
    inspectorVisuals: null,
    inspectorDiagnostic: null,
  });
  vm.runInContext(
    source.slice(
      source.indexOf('function text('),
      source.indexOf('async function loadBehavior('),
    ),
    context,
  );
  return { context, $, animal };
}
const fields = (root) =>
  Object.fromEntries(
    root.children.map((cell) =>
      cell.children.map((child) => child.textContent),
    ),
  );

test('Selected identity and current body attributes stay visible without brain samples', async () => {
  const { context, $, animal } = await fixture();
  vm.runInContext('drawInspector()', context);
  assert.equal($('agent-attributes').hidden, false);
  assert.deepEqual(fields($('agent-attributes')), {
    ID: '#0',
    Species: 'coastal grazers',
    Sex: 'female',
    Generation: '2',
    Age: '103',
    Health: '75.3',
    Energy: '42.8',
    Position: '(3, 9)',
  });
  animal.health = 61;
  animal.age++;
  vm.runInContext('drawInspector()', context);
  assert.equal(fields($('agent-attributes')).Health, '61.0');
  assert.equal(fields($('agent-attributes')).Age, '104');
  // Legacy/other species retain their own identity, without guessing missing sex.
  context.state.animals.push({
    ...animal,
    id: 8,
    species: 'another species',
    sex: undefined,
  });
  context.selected = 8;
  vm.runInContext('drawInspector()', context);
  assert.equal(fields($('agent-attributes')).ID, '#8');
  assert.equal(fields($('agent-attributes')).Species, 'another species');
  assert.equal(fields($('agent-attributes')).Sex, 'Not recorded');
  context.selected = null;
  vm.runInContext('drawInspector()', context);
  assert.equal($('agent-attributes').hidden, true);
  assert.equal($('agent-attributes').children.length, 0);
});

test('Identity summary is above inspector controls and hidden when no animal is selected', async () => {
  const html = await readFile(
    new URL('../viewer/index.html', import.meta.url),
    'utf8',
  );
  const attributes = html.indexOf('id="agent-attributes"');
  assert(attributes > html.indexOf('<h2>Agent inspector</h2>'));
  assert(attributes < html.indexOf('id="show-observation"'));
  const { context, $ } = await fixture();
  context.selected = null;
  vm.runInContext('drawInspector()', context);
  assert.equal($('agent-attributes').hidden, true);
});

test('Inspector food and habitat summaries resolve omitted configuration defaults', async () => {
  const { context, $, animal } = await fixture();
  const spec = {
    diet: 'omnivore',
    habitat: {},
    feeding: { prey: { fish: {} } },
  };
  context.state.species = { [animal.species]: spec };
  for (const diet of ['resource', 'omnivore', 'prey']) {
    spec.diet = diet;
    vm.runInContext('drawInspector()', context);
    const summary = fields($('agent-attributes'));
    assert.equal(summary.Habitat, 'land');
    assert.equal(
      summary['Food targets'],
      diet === 'prey' ? 'fish' : 'resources, fish',
    );
  }
  spec.feeding.resources = false;
  spec.diet = 'omnivore';
  vm.runInContext('drawInspector()', context);
  assert.equal(fields($('agent-attributes'))['Food targets'], 'fish');
  spec.feeding.resources = true;
  spec.diet = 'prey';
  vm.runInContext('drawInspector()', context);
  assert.equal(
    fields($('agent-attributes'))['Food targets'],
    'resources, fish',
  );
});

test('Inspector age combat values are derived from the selected body without diagnostic data', async () => {
  const { context, $ } = await fixture();
  context.state.species = {
    'coastal grazers': {
      body: { attack_damage: 40 },
      competition: { enabled: true, damage: 5 },
      aging: {
        enabled: true,
        onset_age_steps: 1000,
        onset_deviation_pct: 0,
        combat: { maturity_age_steps: 206 },
      },
    },
  };
  context.player.run = { seed: 100 };
  vm.runInContext('drawInspector()', context);
  const values = fields($('agent-attributes'));
  assert.equal(values['Combat power'], '62.5%');
  assert.equal(values['Attack damage'], '25.00');
  assert.equal(values['Contest damage'], '3.13');
});
