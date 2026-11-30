import test from 'node:test';
import assert from 'node:assert/strict';
import {
  lateDecision,
  actionEvidence,
  lateConsequenceView,
} from '../viewer/late-consequence-view.mjs';
class Node {
  constructor(tag) {
    this.tagName = tag;
    this.children = [];
    this.attributes = {};
    this.style = {};
    this.textContent = '';
  }
  append(...children) {
    this.children.push(...children);
  }
  replaceChildren(...children) {
    this.children = [...children];
  }
  setAttribute(key, value) {
    this.attributes[key] = String(value);
  }
}
globalThis.document = {
  createElement: (tag) => new Node(tag),
  createElementNS: (_, tag) => new Node(tag),
};
const walk = (n) => [n, ...n.children.flatMap(walk)];
const text = (n) =>
  walk(n)
    .map((n) => n.textContent)
    .join(' ');
const sample = () => ({
  actions: ['rest', 'eat', 'reproduce'],
  policy: true,
  late: {
    base_logits: [2, 1, 0],
    adjustments: [-2, 2, 0.1],
    final_logits: [0, 3, 0.1],
  },
});

test('Before/after use the final distribution and highlight a genuine preference change', () => {
  const data = sample(),
    decision = lateDecision(data);
  assert.equal(decision.beforeBest, 0);
  assert.equal(decision.afterBest, 1);
  assert(decision.changed);
  const denominator = 1 + Math.exp(3) + Math.exp(0.1);
  assert(Math.abs(decision.rows[1].after - Math.exp(3) / denominator) < 1e-14);
  const snapshot = JSON.stringify(data);
  const rendered = lateConsequenceView(data);
  assert(text(rendered).includes('Top action: rest → eat'));
  assert(text(rendered).includes('raw scores, not probabilities'));
  assert(text(rendered).includes('Source evidence is unavailable'));
  assert.equal(snapshot, JSON.stringify(data));
});

test('Masks apply identically to both distributions while masked evidence stays inspectable', () => {
  const data = {
    actions: ['rest', 'attack'],
    policy: true,
    mask: { attack: false },
    late: {
      base_logits: [0, 1e6],
      adjustments: [0, 2],
      final_logits: [0, 1e6 + 2],
    },
  };
  const decision = lateDecision(data);
  assert.deepEqual(
    decision.rows.map((r) => r.before),
    [1, 0],
  );
  assert.deepEqual(
    decision.rows.map((r) => r.after),
    [1, 0],
  );
  assert.equal(decision.rows[1].adjustment, 2);
  const view = lateConsequenceView(data);
  assert(
    walk(view).some((n) => n.tagName === 'option' && n.value === 'attack'),
  );
  assert.equal(
    lateDecision({ ...data, mask: { rest: false, attack: false } }),
    null,
  );
});

test('Negative Q values retain their scale and do not pass through softmax', () => {
  const data = {
    actions: ['rest', 'swim'],
    policy: false,
    late: {
      base_logits: [-2, -1],
      adjustments: [3, -0.5],
      final_logits: [1, -1.5],
    },
  };
  assert.deepEqual(
    lateDecision(data).rows.map((r) => [r.before, r.after]),
    [
      [-2, 1],
      [-1, -1.5],
    ],
  );
  const view = lateConsequenceView(data);
  assert(text(view).includes('additive Q-value adjustment'));
  assert(text(view).includes('-2.000'));
  assert(text(view).includes('1.000'));
});

test('Recorded local/general/context estimates select the right action without merging sources', () => {
  const evidence = {
    scope: 'both',
    collective: [
      { action: 'feed', confidence: 0.2, harm: 0.1, feeding: 1, birth: 0 },
    ],
    general_consequences: [
      { action: 'eat', confidence: 0.7, harm: 0.3, feeding: 0.8, birth: 0.1 },
    ],
    consequences: [
      { action: 'eat', confidence: 0.4, harm: 0.2, feeding: 0.9, birth: 0.2 },
    ],
  };
  assert.deepEqual(
    actionEvidence('eat', { evidence }).map((r) => [r.source, r.confidence]),
    [
      ['Local witnesses', 0.2],
      ['General species knowledge', 0.7],
      ['Context knowledge', 0.4],
    ],
  );
  const features = ['confidence', 'harm', 'feeding', 'birth'].map(
    (part, i) => ({
      label: `Species action eat ${part}`,
      value: [0.7, 0.3, 0.8, 0.1][i],
    }),
  );
  assert.deepEqual(actionEvidence('eat', { features })[0], {
    source: 'General species knowledge',
    confidence: 0.7,
    harm: 0.3,
    feeding: 0.8,
    birth: 0.1,
  });
});

test('Evidence selection persists during replay, zero confidence means unknown, and no sample is mutated', () => {
  const data = sample(),
    state = {},
    evidence = {
      scope: 'species_action',
      consequences: data.actions.map((action) => ({
        action,
        confidence: 0,
        harm: 0,
        feeding: 0,
        birth: 0,
      })),
    };
  const original = JSON.stringify(evidence);
  const view = lateConsequenceView({ ...data, evidence, state });
  assert(text(view).includes('Zero confidence means unknown'));
  const select = walk(view).find((n) => n.tagName === 'select');
  select.value = 'reproduce';
  select.onchange();
  assert.equal(state.lateAction, 'reproduce');
  assert(text(view).includes('Saved evidence for reproduce'));
  const next = lateConsequenceView({ ...data, evidence, state });
  assert.equal(
    walk(next).find((n) => n.tagName === 'select').value,
    'reproduce',
  );
  assert.equal(original, JSON.stringify(evidence));
});

test('Neutral/legacy and incomplete samples do not invent effects', () => {
  assert.equal(lateConsequenceView({ actions: ['rest'] }), null);
  assert.equal(
    lateDecision({
      ...sample(),
      late: { base_logits: [0], adjustments: [], final_logits: [0] },
    }),
    null,
  );
  assert.equal(
    lateDecision({
      ...sample(),
      late: { ...sample().late, adjustments: [0, NaN, 0] },
    }),
    null,
  );
  const data = sample();
  data.late.adjustments = [0, 0, 0];
  data.late.final_logits = data.late.base_logits.slice();
  const decision = lateDecision(data);
  assert(!decision.changed);
  assert.deepEqual(
    decision.rows.map((r) => r.before),
    decision.rows.map((r) => r.after),
  );
});

test('Archived what-if evidence is labeled separately and changing the explained target updates focus', () => {
  const state = {};
  const first = lateConsequenceView({ ...sample(), target: 'rest', state });
  const select = walk(first).find((n) => n.tagName === 'select');
  select.value = 'reproduce';
  select.onchange();
  const second = lateConsequenceView({
    ...sample(),
    target: 'eat',
    hypothetical: true,
    state,
  });
  assert.equal(walk(second).find((n) => n.tagName === 'select').value, 'eat');
  assert(text(second).includes('What-if evidence for eat'));
  assert(!text(second).includes('Saved evidence for eat'));
});

test('Wide comparison and evidence panels remain keyboard-scrollable in narrow inspectors', () => {
  const data = sample();
  const view = lateConsequenceView({
    ...data,
    features: ['confidence', 'harm', 'feeding', 'birth'].map((part, i) => ({
      label: `Species action eat ${part}`,
      value: [0.7, 0.1, 0.8, 0.2][i],
    })),
  });
  const regions = walk(view).filter((n) => n.attributes.role === 'region');
  assert.equal(regions.length, 2);
  for (const region of regions) {
    assert.equal(region.attributes.tabindex, '0');
    assert.match(region.attributes['aria-label'], /scroll horizontally/);
  }
});

test('Raw main-net and adjusted logits stay visible while only the prediction is normalized', () => {
  const data = sample(),
    decision = lateDecision(data);
  assert.deepEqual(
    decision.rows.map((row) => row.mainScore),
    [2, 1, 0],
  );
  assert.deepEqual(
    decision.rows.map((row) => row.adjustedScore),
    [0, 3, 0.1],
  );
  assert.notEqual(decision.rows[0].mainScore, decision.rows[0].before);
  const view = lateConsequenceView(data),
    words = text(view);
  assert(words.includes('Main-net logit'));
  assert(words.includes('Adjusted logit'));
  assert(words.includes('Prediction'));
  assert(words.includes('+2.000'));
  assert(words.includes('+3.000'));
  const masked = lateDecision({ ...data, mask: { rest: false } });
  assert.equal(masked.rows[0].mainScore, 2);
  assert.equal(masked.rows[0].adjustedScore, 0);
  assert.equal(masked.rows[0].after, 0);
});

test('Increase, decrease and neutral markers expose action evidence by pointer or keyboard without changing samples', () => {
  const data = sample();
  data.late.adjustments = [-2, 2, 0];
  data.late.final_logits = [0, 3, 0];
  const state = {},
    snapshot = JSON.stringify(data),
    view = lateConsequenceView({ ...data, state });
  let markers = walk(view).filter(
    (n) => n.attributes.class === 'late-consequence-marker',
  );
  assert.equal(markers.length, 3);
  assert(
    markers.every(
      (n) => n.attributes.role === 'button' && n.attributes.tabindex === '0',
    ),
  );
  assert(walk(markers[0]).some((n) => n.tagName === 'path'));
  assert(walk(markers[1]).some((n) => n.tagName === 'path'));
  assert(walk(markers[2]).some((n) => n.tagName === 'circle'));
  markers[0].onclick();
  assert.equal(state.lateAction, 'rest');
  assert(text(view).includes('Saved evidence for rest'));
  markers = walk(view).filter(
    (n) => n.attributes.class === 'late-consequence-marker',
  );
  let prevented = false;
  markers[2].onkeydown({
    key: ' ',
    preventDefault() {
      prevented = true;
    },
  });
  assert(prevented);
  assert.equal(state.lateAction, 'reproduce');
  assert(text(view).includes('Saved evidence for reproduce'));
  assert.equal(snapshot, JSON.stringify(data));
});

test('Tiny nonzero changes and large raw scores remain legible rather than rounding to neutral', () => {
  const data = {
    actions: ['rest', 'eat'],
    policy: true,
    late: {
      base_logits: [1e6, 1e6],
      adjustments: [1e-8, -1e-8],
      final_logits: [1e6 + 1e-8, 1e6 - 1e-8],
    },
  };
  const view = lateConsequenceView(data),
    words = text(view);
  assert(words.includes('+1.00e+6'));
  assert(words.includes('+1.00e-8'));
  assert(words.includes('-1.00e-8'));
});

test('Interactive markers remain inside a labeled accessible group rather than a flattened image', () => {
  const view = lateConsequenceView(sample());
  const chart = walk(view).find((node) => node.tagName === 'svg');
  assert.equal(chart.attributes.role, 'group');
  assert.match(chart.attributes['aria-label'], /Main-network logits/);
  assert(walk(chart).some((node) => node.attributes.role === 'button'));
});

test('Finite extreme scores keep geometry finite and tiny Q returns remain visibly nonzero', () => {
  const view = lateConsequenceView({
    actions: ['rest', 'swim'],
    policy: false,
    late: {
      base_logits: [1e308, -1e308],
      adjustments: [10, -10],
      final_logits: [1e308, -1e308],
    },
  });
  for (const node of walk(view))
    for (const value of Object.values(node.attributes))
      assert(!/Infinity|NaN/.test(value));
  const tiny = lateConsequenceView({
    actions: ['rest'],
    policy: false,
    late: {
      base_logits: [1e-8],
      adjustments: [1e-8],
      final_logits: [2e-8],
    },
  });
  assert(
    walk(tiny).some(
      (node) => node.tagName === 'text' && node.textContent === '2.00e-8',
    ),
  );
});
