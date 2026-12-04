import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { compactLayout, inputLabels } from '../viewer/input-layout.mjs';
import { decodeCompact } from '../viewer/compact-observations.mjs';
import { observationView } from '../viewer/inspector-stats.mjs';

test('peer geometry decodes without moving scent, witness or late evidence channels', () => {
  const root = fileURLToPath(new URL('..', import.meta.url));
  const result = spawnSync(
    root + '.venv/bin/python',
    [
      '-c',
      `
import json
from tests.test_observation_v8 import configuration
from wtf.config import validate
from wtf.experiment.runner import Experiment
from wtf.inspection.explainability import feature_names
from wtf.learning.brains import model_signature
rows=[]
for version in (7,8):
 c=configuration()
 for b in c['brains'].values():b.update(observation_version=version,group_observation={})
 e=Experiment(validate(c))
 for i,b in e.brains.items():
  rows.append(dict(template=b.config,features=e.observations[i],names=feature_names(model_signature(b.config,b.actions))))
print(json.dumps(rows))
`,
    ],
    { cwd: root, encoding: 'utf8' },
  );
  assert.equal(result.status, 0, result.stderr);
  for (const row of JSON.parse(result.stdout)) {
    const layout = compactLayout(row.template);
    assert.deepEqual(inputLabels(row.template, row.features.length), row.names);
    const decoded = decodeCompact(row.features, layout, row.template);
    assert.deepEqual(
      decoded.group,
      row.features.slice(layout.groupStart, layout.groupStart + 8),
    );
    assert.equal(layout.physical, layout.groupStart + 8);
    const view = observationView(row.features, row.template);
    assert.ok(view);
    assert.deepEqual(view.group, decoded.group);
    assert.equal(view.inputs, row.features.length);
    assert.equal(view.compactScents.length, 1);
    assert.equal(
      view.habitat.length,
      row.template.observation_version >= 8 ? 4 : 0,
    );
    assert.throws(
      () => decodeCompact(row.features.slice(0, -1), layout, row.template),
      /width/,
    );
  }
});
