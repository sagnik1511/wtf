import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BrainPlayground,
  controlSpec,
  contextFromURL,
  explanationPath,
  inputGroup,
  playgroundURL,
  outputComparison,
} from '../viewer/brain-playground.mjs';
class Node {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.attributes = {};
    this.style = {};
    this.value = '';
    this.textContent = '';
  }
  append(...nodes) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) {
    this.children = [...nodes];
  }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
  }
}
const nodes = new Map();
globalThis.document = {
  createElement: (tag) => new Node(tag),
  createElementNS: (_, tag) => new Node(tag),
  getElementById: (id) => {
    if (!nodes.has(id)) nodes.set(id, new Node('div'));
    return nodes.get(id);
  },
};
const $ = (id) => document.getElementById(id);
const walk = (n) => [n, ...n.children.flatMap(walk)];
const text = (n) =>
  walk(n)
    .map((n) => n.textContent)
    .join(' ');
const report = () => ({
  species: 'vole',
  sex: 'female',
  algorithm: 'ppo',
  model_revision: 'a'.repeat(64),
  criterion: 'lifespan',
  available_criteria: ['lifespan', 'health'],
  source: { animal_id: 5, run: 1 },
  run: 1,
  diagnostic_tick: 10,
  policy: true,
  features: [
    { index: 0, label: 'Energy', value: 0.6 },
    { index: 1, label: 'Blocked front', value: 1 },
    { index: 2, label: 'Sex', value: -1 },
  ],
  outputs: [
    { action: 'rest', score: 0.3 },
    { action: 'eat', score: 0.7 },
  ],
});
const context = { id: 'test recording', run: 1, frame: 12, animal: 3 };
test('Shareable playground URL captures the displayed context and multi-edit query', () => {
  const url = playgroundURL(context, report());
  assert.deepEqual(contextFromURL(url.slice(url.indexOf('?'))), {
    context,
    criterion: 'lifespan',
  });
  assert(
    explanationPath(context, 'health', [
      [0, 0.2],
      [1, 0],
    ]).includes('overrides='),
  );
  assert.throws(() => contextFromURL('?recording=x&run=1&animal=0'));
  assert.throws(() => contextFromURL('?recording=x&run=0&animal=0&frame=0'));
});
test('Controls distinguish exact flags and sex from continuous/soft inputs', () => {
  assert.equal(
    controlSpec({ label: 'Blocked front', value: 1 }).type,
    'checkbox',
  );
  assert.equal(
    controlSpec({ label: 'Predator 2 present', value: 0 }).type,
    'checkbox',
  );
  assert.equal(controlSpec({ label: 'Sex', value: -1 }).type, 'select');
  assert.equal(controlSpec({ label: 'Energy low', value: 0.4 }).type, 'range');
  assert.equal(controlSpec({ label: 'Maturity', value: 0.7 }).type, 'range');
  assert.equal(
    controlSpec({ label: 'Blocked front', value: 0.4 }).type,
    'range',
  );
  for (const [label, group] of [
    ['Species action rest confidence', 'General consequences'],
    ['Consequence eat harm', 'Context consequences'],
    ['Collective combat harm', 'Local witnessed outcomes'],
    ['Scent blended any strength', 'Scent'],
    ['Prey track 1 trend forward', 'Movement history'],
    ['Mate present', 'Mating and readiness'],
  ])
    assert.equal(inputGroup(label), group);
});
test('Populated draft edits multiple inputs together, compares outputs and resets without mutation', async () => {
  const baseline = report(),
    snapshot = JSON.stringify(baseline),
    paths = [];
  const lab = new BrainPlayground(
    async (path) => {
      paths.push(path);
      const r = structuredClone(baseline);
      if (paths.length > 1) {
        r.outputs[0].score = 0.8;
        r.outputs[1].score = 0.2;
      }
      return r;
    },
    context,
    'lifespan',
  );
  await lab.load();
  assert.equal(lab.values.get(0), 0.6);
  assert.equal(lab.values.get(1), 1);
  assert(text($('playground-model')).includes('vole female'));
  const controls = walk($('playground-inputs')).filter(
    (n) => n.attributes['aria-label'],
  );
  const energy = controls.find((n) => n.attributes['aria-label'] === 'Energy');
  energy.value = '0.25';
  energy.oninput();
  const blocked = controls.find(
    (n) => n.attributes['aria-label'] === 'Blocked front',
  );
  blocked.checked = false;
  blocked.onchange();
  await lab.predict();
  const q = new URL('http://localhost' + paths[1]).searchParams;
  assert.deepEqual(JSON.parse(q.get('overrides')), [
    [0, 0.25],
    [1, 0],
  ]);
  assert(text($('playground-output')).includes('30.00% → 80.00%'));
  lab.reset();
  assert.equal(lab.values.get(0), 0.6);
  assert.equal(lab.values.get(1), 1);
  assert.equal(JSON.stringify(baseline), snapshot);
});
test('Only one evaluation runs at once and a new load cannot show stale outputs', async () => {
  let release,
    calls = 0;
  const lab = new BrainPlayground(async () => {
    calls++;
    if (calls === 2) return new Promise((resolve) => (release = resolve));
    return report();
  }, context);
  await lab.load();
  lab.values.set(0, 0.1);
  const pending = lab.predict();
  await lab.predict();
  assert.equal(calls, 2);
  assert.equal($('playground-inputs').disabled, true);
  await lab.load();
  const other = report();
  other.outputs[0].score = 0.99;
  release(other);
  await pending;
  assert(!text($('playground-output')).includes('99.00%'));
});
test('Value-based outputs retain signed returns instead of probability bars', () => {
  const base = report();
  base.policy = false;
  base.outputs = [{ action: 'attack', score: -2, masked: true }];
  const rendered = outputComparison(base, {
    outputs: [{ action: 'attack', score: 3, masked: true }],
  });
  assert(text(rendered).includes('-2 → 3'));
  assert(text(rendered).includes('masked'));
  assert(!walk(rendered).some((n) => n.className === 'playground-bars'));
});

test('Large exact-value numeric drafts fit GET after WHATWG normalization without changing query data', () => {
  const edits = Array.from({ length: 2048 }, (_, i) => [i, 0.1234567890123456]);
  const path = explanationPath(
    context,
    'health&action=attack',
    edits,
    'a'.repeat(64),
  );
  const request = new Request('http://localhost' + path);
  assert(request.url.length < 64000);
  assert(request.url.includes('overrides=[[0,'));
  const query = new URL(request.url).searchParams;
  assert.equal(query.get('criterion'), 'health&action=attack');
  assert.equal(query.get('action'), null);
  assert.deepEqual(JSON.parse(query.get('overrides')), edits);
  assert.equal(query.get('model_revision'), 'a'.repeat(64));
  assert.throws(
    () =>
      explanationPath({ ...context, id: 'x'.repeat(64000) }, 'health', [
        [0, 0],
      ]),
    /too large/,
  );
});

test('Edited comparisons reject a changed saved-brain revision and recover through Reload brain', async () => {
  let revision = 'a'.repeat(64);
  const paths = [];
  const lab = new BrainPlayground(async (path) => {
    paths.push(path);
    const result = report();
    result.model_revision = revision;
    result.outputs[0].score = revision[0] === 'a' ? 0.3 : 0.99;
    return result;
  }, context);
  await lab.load();
  lab.values.set(0, 0.1);
  revision = 'b'.repeat(64);
  await lab.predict();
  assert(text($('playground-status')).includes('Reload brain'));
  assert(!text($('playground-output')).includes('99.00%'));
  assert.equal(
    new URL('http://localhost' + paths[1]).searchParams.get('model_revision'),
    'a'.repeat(64),
  );
  await lab.load();
  lab.values.set(0, 0.1);
  await lab.predict();
  assert(text($('playground-status')).includes('Prediction updated'));
});

test('An older server without revision protection cannot silently compare different saved brains', async () => {
  let calls = 0;
  const lab = new BrainPlayground(async () => {
    calls++;
    const r = report();
    delete r.model_revision;
    return r;
  }, context);
  await lab.load();
  lab.values.set(0, 0.1);
  await lab.predict();
  assert.equal(calls, 1);
  assert(text($('playground-status')).includes('Restart the playback server'));
});

test('Tiny nonzero probability responses stay visible and extreme Q deltas do not claim Infinity', () => {
  const base = report();
  const edited = structuredClone(base);
  edited.outputs[0].score += 0.000001;
  assert(text(outputComparison(base, edited)).includes('e-4 pp'));
  base.policy = false;
  base.outputs = [{ action: 'rest', score: -1e308 }];
  edited.outputs = [{ action: 'rest', score: 1e308 }];
  const words = text(outputComparison(base, edited));
  assert(words.includes('+beyond finite numeric range'));
  assert(!words.includes('Infinity'));
});

test('Local observation follows draft positions/presence immediately and reset restores it without inference', async () => {
  const { rawInputLabels } = await import('../viewer/input-layout.mjs');
  const baseline = report();
  const values = [
    0.6, 1, 1, 0, 0, 0, 0, 0, 0.5, 0.25, 0.56, 1, 0, 0, 0, 0, 0, 0, 0, 0,
  ];
  const names = rawInputLabels({ observation_version: 1 }, values.length);
  baseline.features = values.map((value, index) => ({
    index,
    label: names[index],
    value,
  }));
  const snapshot = JSON.stringify(baseline);
  let calls = 0;
  const lab = new BrainPlayground(async () => {
    calls++;
    return baseline;
  }, context);
  lab.setEnvironment({
    brains: { simple: { observation_version: 1 } },
    species: {
      vole: { brain: 'simple', body: { field_of_view_degrees: 150 } },
    },
  });
  await lab.load();
  const foodMark = () =>
    walk($('playground-local-view')).find(
      (n) =>
        n.tagName === 'rect' &&
        n.children.some((c) => c.textContent.startsWith('food slot 1:')),
    );
  assert.equal(foodMark().attributes.x, '174.5');
  assert(
    walk($('playground-local-view')).some(
      (n) => n.attributes['data-visual-field'] === '150',
    ),
  );
  const input = walk($('playground-inputs')).find(
    (n) => n.attributes['aria-label'] === 'Food 1 dx',
  );
  input.value = '-0.5';
  input.oninput();
  assert.equal(foodMark().attributes.x, '98.5');
  assert.equal(calls, 1);
  const exact = walk($('playground-inputs')).find(
    (n) => n.attributes['aria-label'] === 'Food 1 dx exact value',
  );
  exact.value = '0.25';
  exact.oninput();
  assert.equal(foodMark().attributes.x, '155.5');
  exact.value = '';
  exact.oninput();
  assert.equal(foodMark().attributes.x, '155.5');
  assert.equal(exact.value, '');
  exact.onchange();
  assert.equal(exact.value, '0.25');
  const present = walk($('playground-inputs')).find(
    (n) => n.attributes['aria-label'] === 'Food 1 present',
  );
  present.checked = false;
  present.onchange();
  assert.equal(foodMark(), undefined);
  lab.reset();
  assert.equal(foodMark().attributes.x, '174.5');
  assert.equal(calls, 1);
  assert.equal(JSON.stringify(baseline), snapshot);
});

test('Missing preview layout leaves the populated editor usable', async () => {
  const lab = new BrainPlayground(async () => report(), context);
  await lab.load();
  lab.setEnvironment(null);
  assert(
    text($('playground-local-view')).includes(
      'needs the recording’s observation layout',
    ),
  );
  assert.equal(lab.values.get(0), 0.6);
  assert.equal($('playground-run').disabled, false);
});

test('V7 local preview reuses compact scent and top-k target semantics', async () => {
  const { localObservationPreview } = await import('../viewer/inspector.mjs');
  const { compactLayout } = await import('../viewer/input-layout.mjs');
  const template = {
    observation_version: 7,
    observation_top_k: 3,
    scent_observation: { mode: 'blended', radius: 2 },
  };
  const layout = compactLayout(template),
    values = Array(layout.width).fill(0);
  values[2] = 1;
  values[8] = 0.5;
  values[9] = 0.25;
  values[10] = 1;
  values.splice(layout.scentStart, 4, 0, 1, 0.8, 0.7);
  const before = JSON.stringify(values);
  const preview = localObservationPreview(values, template, {
    body: { field_of_view_degrees: 210 },
  });
  assert(
    walk(preview).some((n) => n.attributes['data-visual-field'] === '210'),
  );
  assert(text(preview).includes('food slot 1:'));
  assert(
    walk(preview).some(
      (n) =>
        n.attributes['aria-label'] === 'Scent bearing relative to the animal',
    ),
  );
  assert(text(preview).includes('Blended scent'));
  assert.equal(JSON.stringify(values), before);
  const unknown = localObservationPreview([0], { observation_version: 7 });
  assert(text(unknown).includes('cannot be decoded'));
});

test('Standalone bootstrap fetches one layout and one brain, with no duplicate metadata request', async () => {
  const previousFetch = globalThis.fetch,
    previousWindow = globalThis.window;
  const previousRoot = document.documentElement;
  const paths = [];
  document.documentElement = { dataset: {} };
  globalThis.window = {
    location: { search: '?recording=test&run=1&animal=3&frame=0' },
    history: { replaceState() {} },
  };
  globalThis.fetch = async (path) => {
    paths.push(path);
    return new Response(
      JSON.stringify(
        path.includes('/explain/')
          ? report()
          : {
              config: {
                brains: { simple: { observation_version: 1 } },
                species: { vole: { brain: 'simple' } },
              },
            },
      ),
      { headers: { 'Content-Type': 'application/json' } },
    );
  };
  try {
    await import('../viewer/playground.mjs?single-layout-request-test');
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(paths.filter((p) => !p.includes('/explain/')).length, 1);
    assert.equal(paths.filter((p) => p.includes('/explain/')).length, 1);
    const input = walk($('playground-inputs')).find(
      (n) => n.attributes['aria-label'] === 'Energy',
    );
    assert.equal(Number(input.value), 0.6);
  } finally {
    globalThis.fetch = previousFetch;
    globalThis.window = previousWindow;
    document.documentElement = previousRoot;
  }
});

test('Workspace marks modified inputs and stale predictions, then clears them on reset', async () => {
  const baseline = report();
  const lab = new BrainPlayground(async () => baseline, context);
  await lab.load();
  assert.equal($('playground-modified').textContent, '0 modified');
  assert.equal($('playground-output-state').textContent, 'Baseline');
  const input = walk($('playground-inputs')).find(
    (n) => n.attributes['aria-label'] === 'Energy',
  );
  assert.equal(input.attributes['aria-description'], 'Original value: 0.6');
  input.value = '0.3';
  input.oninput();
  assert.equal($('playground-modified').textContent, '1 modified');
  assert.equal($('playground-output-state').textContent, 'Edits pending');
  const row = walk($('playground-inputs')).find(
    (n) => n.attributes['data-original'] === 'Original value: 0.6',
  );
  assert.equal(row.attributes['data-edited'], 'true');
  lab.reset();
  assert.equal($('playground-modified').textContent, '0 modified');
  assert.equal($('playground-output-state').textContent, 'Baseline');
  assert.equal(row.attributes['data-edited'], 'false');
});

test('Detailed consequence chart remains available and keeps its disclosure state', async () => {
  const baseline = report();
  baseline.late_consequence = {
    base_logits: [0, 1],
    adjustments: [0.1, -0.1],
    final_logits: [0.1, 0.9],
  };
  const lab = new BrainPlayground(async () => baseline, context);
  await lab.load();
  const disclosure = () =>
    walk($('playground-output')).find(
      (n) => n.className === 'playground-consequences',
    );
  assert.equal(disclosure().open, false);
  assert(!text(disclosure()).includes('How consequences change the decision'));
  disclosure().open = true;
  disclosure().ontoggle();
  assert(text(disclosure()).includes('How consequences change the decision'));
  const chart = disclosure().children[1];
  disclosure().open = false;
  disclosure().ontoggle();
  disclosure().open = true;
  disclosure().ontoggle();
  assert.equal(disclosure().children[1], chart);
  assert.equal(disclosure().children.length, 2);
  const previous = disclosure();
  lab.show(structuredClone(baseline));
  assert.equal(disclosure().open, true);
  assert.notEqual(disclosure().children[1], chart);
  previous.open = false;
  previous.ontoggle();
  assert.equal(lab.breakdownOpen, true);
  assert.equal($('playground-output-state').textContent, 'Updated');
  const reloading = lab.load();
  assert.equal(lab.breakdownDetails, null);
  await reloading;
  assert.equal(disclosure().open, true);
});

test('Exact numeric typing preserves decimal and exponent text and skips duplicate draft redraws', async () => {
  let calls = 0;
  const lab = new BrainPlayground(async () => {
    calls++;
    return report();
  }, context);
  await lab.load();
  let draws = 0;
  const render = lab.renderLocalView.bind(lab);
  lab.renderLocalView = () => {
    draws++;
    render();
  };
  const exact = walk($('playground-inputs')).find(
    (n) => n.attributes['aria-label'] === 'Energy exact value',
  );
  const slider = walk($('playground-inputs')).find(
    (n) => n.attributes['aria-label'] === 'Energy',
  );
  for (const [typed, value] of [
    ['0.0', 0],
    ['0.00', 0],
    ['0.005', 0.005],
    ['1e-2', 0.01],
  ]) {
    exact.value = typed;
    exact.oninput();
    assert.equal(exact.value, typed);
    assert.equal(lab.values.get(0), value);
    assert.equal(Number(slider.value), value);
  }
  assert.equal(draws, 3);
  exact.onchange();
  assert.equal(exact.value, '0.01');
  assert.equal(draws, 3);
  slider.value = '0.2';
  slider.oninput();
  slider.onchange();
  assert.equal(draws, 4);
  assert.equal(calls, 1);
  lab.reset();
  assert.equal(exact.value, '0.6');
});

test('Opened local terrain and memory cues survive edits, Reset and metadata redraw without inference', async () => {
  const { compactLayout } = await import('../viewer/input-layout.mjs');
  const template = {
    observation_version: 7,
    observation_top_k: 1,
    movement_history_steps: 2,
    scent_observation: { mode: 'blended', radius: 2 },
  };
  const layout = compactLayout(template);
  const base = report();
  base.features = layout.names.map((label, index) => ({
    index,
    label,
    value: index === 0 ? 0.6 : 0,
  }));
  const snapshot = JSON.stringify(base);
  let calls = 0;
  const lab = new BrainPlayground(async () => {
    calls++;
    return base;
  }, context);
  const environment = {
    brains: { simple: template },
    species: { vole: { brain: 'simple' } },
  };
  lab.setEnvironment(environment);
  await lab.load();
  const details = () =>
    walk($('playground-local-view')).filter((n) => n.tagName === 'details');
  assert.equal(details().length, 2);
  for (const panel of details()) {
    panel.open = true;
    panel.ontoggle();
  }
  const energy = walk($('playground-inputs')).find(
    (n) => n.attributes['aria-label'] === 'Energy',
  );
  energy.value = '0.2';
  energy.oninput();
  assert(details().every((n) => n.open));
  lab.reset();
  assert(details().every((n) => n.open));
  lab.setEnvironment(environment);
  assert(details().every((n) => n.open));
  details()[0].open = false;
  details()[0].ontoggle();
  lab.setEnvironment(environment);
  assert.equal(details()[0].open, false);
  assert.equal(details()[1].open, true);
  assert.equal(calls, 1);
  assert.equal(JSON.stringify(base), snapshot);
});
