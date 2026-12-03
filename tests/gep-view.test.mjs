import { predictionView } from '../viewer/inspector-stats.mjs';
import { animalStructure } from '../viewer/network-structure.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { activationPanel, gepPanel } from '../viewer/brain-activations.mjs';
import { explanationCharts } from '../viewer/explainability.mjs';
import { outputComparison } from '../viewer/brain-playground.mjs';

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
  setAttribute(key, value) {
    this.attributes[key] = value;
  }
}
globalThis.document = {
  createElement: (tag) => new Node(tag),
  createElementNS: (_, tag) => new Node(tag),
};
const walk = (node) => [node, ...node.children.flatMap(walk)];
const text = (node) =>
  walk(node)
    .map((n) => n.textContent)
    .join(' ');
const sample = () => ({
  algorithm: 'gep',
  tick: 12,
  features: [0.5, 1, 0.2, 0.1],
  action_values: { rest: -0.5, move_forward: 2 },
  action_mask: { rest: true, move_forward: false },
  gep: {
    version: 1,
    matching: 'weighted_euclidean',
    memory_size: 7,
    shared_memory_size: 14,
    compact_features: [
      { label: 'Hunger', value: 0.5 },
      { label: 'Front climb', value: -0.2 },
    ],
    matches: [
      {
        action: 'move_forward',
        score: 2,
        personal_count: 1,
        shared_count: 1,
        cases: [
          { source: 'personal', similarity: 0.8, count: 3, mean_return: -1 },
          { source: 'species', similarity: 0.9, count: 5, mean_return: 3 },
        ],
      },
    ],
  },
});

test('GEP playback renders compact matching evidence instead of invented neurons', () => {
  const diagnostic = sample(),
    before = JSON.stringify(diagnostic);
  const panel = activationPanel(diagnostic, { type: 'gep' });
  assert.equal(panel.attributes['data-policy'], 'gep');
  assert.match(text(panel), /General Experience Policy/);
  assert.match(text(panel), /4 observed values → 2 compact values/);
  assert.match(text(panel), /7 personal \/ 14 species cases/);
  assert.match(text(panel), /Hunger/);
  assert.match(text(panel), /Front climb/);
  assert.match(text(panel), /80% similarity/);
  assert.match(text(panel), /mean return -1.000/);
  assert.match(text(panel), /masked/);
  const bestRows = walk(panel).filter((node) =>
    node.className?.includes('prediction-row best'),
  );
  assert.equal(bestRows.length, 1);
  assert.match(text(bestRows[0]), /rest/);
  assert.doesNotMatch(
    text(panel),
    /optimizer updates|Internal activations were not recorded|neuron activation maps/,
  );
  assert.equal(JSON.stringify(diagnostic), before);
  const fills = walk(panel)
    .map((n) => n.attributes.fill)
    .filter(Boolean);
  assert(fills.some((fill) => fill.startsWith('var(--viz-')));
});

test('Missing matching samples do not fabricate retained cases or neural structures', () => {
  const panel = gepPanel({ algorithm: 'gep', action_values: { rest: 0 } });
  assert.match(text(panel), /Matching details were not recorded/);
  assert.doesNotMatch(
    text(panel),
    /personal \/ .* species cases|activation sample/,
  );
});

test('Archive GEP explains private-only evidence and preserves numeric output comparison', () => {
  const diagnostic = sample();
  const report = {
    ...diagnostic,
    algorithm: 'gep',
    policy: false,
    outputs: [
      { action: 'rest', score: -0.5, masked: false },
      { action: 'move_forward', score: 2, masked: true },
    ],
    recorded_policy: false,
    recorded_predictions: { rest: 0, move_forward: 1 },
    target: 'rest',
  };
  const panel = explanationCharts(report);
  assert.match(text(panel), /Private champion cases only/);
  assert.match(text(panel), /species bank/);
  assert.doesNotMatch(
    text(panel),
    /Local input sensitivity|weighted routes, individual activations/,
  );
  assert.match(
    text(outputComparison(report, report)),
    /Experience-based expected returns/,
  );
});

test('GEP action availability also controls inspector highlights and never yields neural topology', () => {
  const diagnostic = sample();
  const view = predictionView(diagnostic);
  assert.deepEqual(
    view.actions.filter((action) => action.best).map((action) => action.action),
    ['rest'],
  );
  assert.equal(animalStructure(diagnostic, { type: 'gep' }), null);
});
