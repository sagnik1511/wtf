import { readFileSync } from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { gepSceneLayout, inputLabels } from '../viewer/input-layout.mjs';
import { observationView } from '../viewer/inspector-stats.mjs';
import {
  localObservationPreview,
  inspectorGraphs,
} from '../viewer/inspector.mjs';
import { activationPanel } from '../viewer/brain-activations.mjs';
import { inputGroup, controlSpec } from '../viewer/brain-playground.mjs';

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
  setAttribute(name, value) {
    this.attributes[name] = value;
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
const template = (
  species = ['grazer', 'fish', 'forager', 'bird'],
  bands = 2,
  directions = 4,
  scent = true,
) => ({
  type: 'gep',
  observation_version: 8,
  gep_scene: {
    species,
    distance_bands: bands,
    movement_directions: directions,
  },
  ...(scent ? { scent_observation: { mode: 'blended' } } : {}),
});
const diagnostic = (features) => ({
  algorithm: 'gep',
  features,
  tick: 4,
  action_values: { rest: 0.5 },
  action_mask: { rest: true },
  gep: {
    version: 1,
    matching: 'weighted_euclidean',
    memory_size: 4,
    shared_memory_size: 5,
    matches: [],
  },
});

test('GEP scene names exactly match Python across species order, dimensions and scent', () => {
  for (const config of [
    template(),
    template(['bird', 'fish', 'grazer'], 4, 8, false),
  ]) {
    const run = spawnSync(
      '.venv/bin/python',
      [
        '-c',
        'import json,sys; from wtf.simulation.gep_scene import scene_names; print(json.dumps(scene_names(json.loads(sys.argv[1]))))',
        JSON.stringify(config),
      ],
      { encoding: 'utf8' },
    );
    assert.equal(run.status, 0, run.stderr);
    const layout = gepSceneLayout(config);
    assert.deepEqual(layout.names, JSON.parse(run.stdout));
    assert.deepEqual(inputLabels(config, layout.width), layout.names);
    assert.equal(layout.groups.length, config.scent_observation ? 7 : 6);
  }
  assert.equal(gepSceneLayout(template()).width, 63);
});

test('Scene inspector and playground render aggregates, never fictional individual targets', () => {
  const config = template(),
    layout = gepSceneLayout(config),
    features = Array(layout.width).fill(0.3);
  assert.equal(observationView(features, config), null);
  for (const panel of [
    localObservationPreview(features, config),
    inspectorGraphs({
      diagnostic: diagnostic(features),
      template: config,
      spec: { body: { vision_radius: 5 } },
    }),
  ]) {
    assert.match(text(panel), /aggregate pressures and soft densities/);
    assert.match(text(panel), /Move front passable/);
    assert.match(text(panel), /Peer role pressure/);
    assert.match(text(panel), /Species fish band 1 density/);
    assert.equal(walk(panel).filter((n) => n.tagName === 'circle').length, 0);
    assert(
      !walk(panel).some((n) => n.attributes.class === 'observation-radar'),
    );
  }
  assert.match(
    text(localObservationPreview(features.slice(1), config)),
    /layout is unavailable or incompatible/,
  );
});

test('Scene matching view reconstructs static names without duplicated replay labels and retains every species', () => {
  const config = template(
    Array.from({ length: 64 }, (_, i) => `species_${i}`),
    4,
    8,
    false,
  );
  const layout = gepSceneLayout(config),
    features = Array(layout.width).fill(0.2);
  assert(layout.width > 128);
  const panel = activationPanel(diagnostic(features), config);
  assert.match(
    text(panel),
    new RegExp(`${layout.width}.*compact values|${layout.width}.*scene values`),
  );
  assert(
    walk(panel).some(
      (n) => n.textContent === 'Species species_63 band 4 density',
    ),
  );
  assert.equal(diagnostic(features).gep.compact_features, undefined);
  assert(walk(panel).some((n) => n.style.overflowY === 'auto'));
});

test('Scene editor groups soft values separately from exact physical flags', () => {
  assert.equal(inputGroup('Move front habitat danger'), 'Movement affordances');
  assert.equal(inputGroup('Mate role pressure'), 'Role pressure and bearing');
  assert.equal(
    inputGroup('Species shore bird band 2 density'),
    'Species abundance by distance band',
  );
  assert.equal(
    controlSpec({ label: 'Move front passable', value: 1 }).type,
    'checkbox',
  );
  for (const label of [
    'Threat role pressure',
    'Species fish band 1 density',
    'Move back effort',
  ]) {
    assert.deepEqual(controlSpec({ label, value: 1 }), {
      type: 'range',
      min: 0,
      max: 1,
    });
  }
});

test('Aggregate chart labels use text colors mapped by the viewer light theme', () => {
  const config = template(),
    features = Array(gepSceneLayout(config).width).fill(0.2);
  const panel = localObservationPreview(features, config);
  const css = readFileSync(
    new URL('../viewer/style.css', import.meta.url),
    'utf8',
  );
  const mapped = new Set(
    [...css.matchAll(/(--viz-[a-f0-9]+):/g)].map((match) => match[1]),
  );
  for (const node of walk(panel).filter((node) => node.tagName === 'text')) {
    const key = String(node.attributes.fill ?? '').match(
      /^var\((--viz-[a-f0-9]+)/,
    )?.[1];
    assert(
      key && mapped.has(key),
      `Text color ${key} must have a light-theme mapping`,
    );
  }
});
