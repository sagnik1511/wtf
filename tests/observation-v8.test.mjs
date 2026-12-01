import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { observationView } from '../viewer/inspector-stats.mjs';
import { inputLabels, compactLayout } from '../viewer/input-layout.mjs';
import { animalPolygon, speciesStyles } from '../viewer/species-style.mjs';
import { controlSpec, inputGroup } from '../viewer/brain-playground.mjs';

test('V8 replay, XAI and playground share exact Python relationship and habitat fields', () => {
  const root = fileURLToPath(new URL('..', import.meta.url));
  const result = spawnSync(
    root + '.venv/bin/python',
    [
      '-c',
      `
import json
from wtf.config import load
from wtf.experiment.runner import Experiment
from wtf.inspection.explainability import feature_names
from wtf.learning.brains import model_signature
c=load('coastal_watershed')
for s in c['species'].values(): s['initial_population']=2
for t in c['brains'].values():
 t['social_observation']={'history_steps':2,'max_neighbors':4}
 t['consequence_scope']='both'
c['experiment']['runs']=1
x=Experiment(c); rows=[]
for heading in range(4):
 for a in x.world.animals.values(): a.heading=heading
 x.step()
 for a in x.world.animals.values():
  spec=x.config['species'][a.species]; t=x.config['brains'][spec['brain']]
  rows.append(dict(features=x.observations[a.id],names=feature_names(model_signature(t,spec['allowed_actions'])),template=t))
print(json.dumps(rows))
`,
    ],
    { cwd: root, encoding: 'utf8' },
  );
  assert.equal(result.status, 0, result.stderr);
  for (const row of JSON.parse(result.stdout)) {
    const layout = compactLayout(row.template);
    assert.deepEqual(inputLabels(row.template, row.features.length), row.names);
    assert.equal(layout.physical, layout.habitatStart + 4);
    const view = observationView(row.features, row.template);
    assert.ok(view);
    assert.equal(view.version, 8);
    assert.equal(view.relationshipBased, true);
    assert.deepEqual(
      view.habitat,
      row.features.slice(layout.habitatStart, layout.habitatStart + 4),
    );
    assert.equal(view.inputs, row.features.length);
    assert.equal(view.compactScents.length, 1);
    assert.ok(row.names.includes('Edible animal 1 present'));
    assert.ok(row.names.includes('Threat 1 present'));
    assert.equal(observationView(row.features.slice(1), row.template), null);
  }
});

test('V8 editing controls categorize relationships and exact habitat flags', () => {
  assert.equal(inputGroup('Edible animal 1 forward'), 'Visible targets');
  assert.equal(inputGroup('Threat 2 right'), 'Visible targets');
  assert.equal(inputGroup('Habitat aquatic'), 'Habitat');
  for (const label of [
    'Edible animal 1 present',
    'Threat 2 present',
    'Habitat aquatic',
    'Habitat flying',
  ])
    assert.equal(controlSpec({ label, value: 1 }).type, 'checkbox');
});

test('Habitat markers are distinct, deterministic and retain legacy polygons', () => {
  const aquatic = { diet: 'resource', habitat: { mode: 'aquatic' } };
  const flying = { diet: 'omnivore', habitat: { mode: 'flying' } };
  assert.notDeepEqual(animalPolygon(aquatic, 1), animalPolygon(flying, 1));
  assert.equal(animalPolygon({ diet: 'resource' }, 1), null);
  assert.deepEqual(animalPolygon({ diet: 'prey' }, 1), [
    [0, -1.2],
    [1, 1],
    [-1, 1],
  ]);
  assert.equal(animalPolygon({ diet: 'omnivore' }, 1).length, 6);
  const styles = speciesStyles({ fish: aquatic, bird: flying });
  assert.equal(styles.get('fish').symbol, '◆');
  assert.equal(styles.get('bird').symbol, '⌃');
});
