import { localObservationPreview } from './inspector.mjs';
import { lateConsequenceView, lateDecision } from './late-consequence-view.mjs';

const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
export function inputGroup(label) {
  if (/^Move /.test(label)) return 'Movement affordances';
  if (/^(Food|Edible animal|Threat|Peer|Mate|Competition) role /.test(label))
    return 'Role pressure and bearing';
  if (/^Species .+ band \d+ density$/.test(label))
    return 'Species abundance by distance band';
  if (/^Species action /.test(label)) return 'General consequences';
  if (/^Consequence /.test(label)) return 'Context consequences';
  if (/^Collective /.test(label)) return 'Local witnessed outcomes';
  if (/^Habitat /.test(label)) return 'Habitat';
  if (/^Scent /.test(label)) return 'Scent';
  if (/ track |^Track /.test(label)) return 'Movement history';
  if (/^(Sex|Maturity|Cooldown|Self |Mate |Pair |Consenting)/.test(label))
    return 'Mating and readiness';
  if (/^(Food|Prey|Predator|Edible animal|Threat) /.test(label))
    return 'Visible targets';
  if (/water|climb|^Flow |^Elevation|^Swim |^Attack |^Eat /i.test(label))
    return 'Terrain and opportunities';
  return 'Body and movement';
}
export function controlSpec(feature) {
  const { label, value } = feature;
  if (label === 'Sex' && (value === -1 || value === 1))
    return {
      type: 'select',
      options: [
        [-1, 'Female'],
        [1, 'Male'],
      ],
    };
  const flag =
    /^Habitat (aquatic|flying)$/.test(label) ||
    /^Move .+ passable$/.test(label) ||
    /^(Blocked (front|right|back|left)|Self ready|Mate (present|ready|consent)|Self consent|Consenting pair|Pair opportunity|(Attack|Eat|Swim) possible now)$/.test(
      label,
    ) ||
    /^(Food|Prey|Predator|Edible animal|Threat) \d+ present$/.test(label);
  if (flag && (value === 0 || value === 1)) return { type: 'checkbox' };
  if (
    /^Hunger$|^Move .+ (effort|habitat danger|peer blocker|edible blocker|threat blocker)$|^(Food|Edible animal|Threat|Peer|Mate|Competition) role pressure$|^Species .+ band \d+ density$/.test(
      label,
    )
  )
    return { type: 'range', min: 0, max: 1 };
  // Signed bounds are deliberately conservative for unknown/legacy layouts.
  // Preserve the exact initial value, even if outside the editable range.
  return { type: 'range', min: -1, max: 1 };
}
export function playgroundURL(context, report) {
  const query = new URLSearchParams({
    recording: context.id,
    run: String(context.run),
    animal: String(context.animal),
    frame: String(context.frame),
    criterion: report.criterion,
  });
  return `/playground.html?${query}`;
}
export function explanationPath(context, criterion, edits = [], modelRevision) {
  const query = new URLSearchParams();
  if (criterion) query.set('criterion', criterion);
  if (modelRevision) query.set('model_revision', modelRevision);
  if (edits.length) query.set('overrides', JSON.stringify(edits));
  // Numeric JSON delimiters are legal in a WHATWG query. Avoid expanding them
  // threefold: 2,048 exact-value edits must fit the read-only GET request line.
  // All other characters and other parameters keep their normal URL encoding.
  const search = query
    .toString()
    .replace(
      /(^|&)overrides=([^&]*)/,
      (_, lead, value) =>
        `${lead}overrides=${value.replace(/%5B/gi, '[').replace(/%5D/gi, ']').replace(/%2C/gi, ',')}`,
    );
  const path = `/api/recordings/${encodeURIComponent(context.id)}/runs/${context.run}/explain/${context.animal}/${context.frame}?${search}`;
  if (path.length > 64000)
    throw Error('Input draft request is too large. Edit fewer inputs.');
  return path;
}
export function contextFromURL(search) {
  const q = new URLSearchParams(search),
    result = { id: q.get('recording') };
  if (!result.id)
    throw Error(
      'Open Input playground from Explain saved brain in the viewer.',
    );
  for (const key of ['run', 'animal', 'frame']) {
    const value = q.get(key);
    if (!value || !/^\d+$/.test(value) || !Number.isSafeInteger(Number(value)))
      throw Error(`Invalid playground ${key}. Open it from the viewer.`);
    result[key] = Number(value);
  }
  if (result.run < 1) throw Error('Run must be positive.');
  return { context: result, criterion: q.get('criterion') || '' };
}
export function outputComparison(baseline, draft) {
  const root = el('div', undefined, 'playground-output-list');
  root.append(
    el(
      'h3',
      baseline.policy
        ? 'Action probabilities'
        : baseline.algorithm === 'gep'
          ? 'Experience-based expected returns'
          : 'Action Q estimates',
    ),
  );
  const changed = new Map(draft.outputs.map((r) => [r.action, r]));
  for (const before of baseline.outputs) {
    const after = changed.get(before.action);
    if (!after) continue;
    const row = el('div', undefined, 'playground-output');
    row.append(
      el(
        'strong',
        before.action.replaceAll('_', ' ') + (after.masked ? ' · masked' : ''),
      ),
    );
    const format = (v) =>
      baseline.policy
        ? `${(v * 100).toFixed(2)}%`
        : Number(v.toPrecision(6)).toString();
    row.append(el('span', `${format(before.score)} → ${format(after.score)}`));
    const delta = after.score - before.score;
    let deltaText;
    if (!Number.isFinite(delta))
      deltaText = `${after.score > before.score ? '+' : '-'}beyond finite numeric range`;
    else {
      const displayed = baseline.policy ? delta * 100 : delta;
      const magnitude = baseline.policy
        ? displayed !== 0 && Math.abs(displayed) < 0.005
          ? displayed.toExponential(2)
          : displayed.toFixed(2)
        : Number(displayed.toPrecision(6)).toString();
      deltaText = `${delta >= 0 ? '+' : ''}${magnitude}${baseline.policy ? ' pp' : ''}`;
    }
    row.append(el('span', `Δ ${deltaText}`));
    if (baseline.policy) {
      const bars = el('div', undefined, 'playground-bars');
      for (const [kind, value] of [
        ['baseline', before.score],
        ['edited', after.score],
      ]) {
        const bar = el('div', undefined, `playground-bar ${kind}`);
        bar.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`;
        bar.setAttribute('aria-label', `${kind}: ${format(value)}`);
        bars.append(bar);
      }
      row.append(bars);
    }
    root.append(row);
  }
  return root;
}
export class BrainPlayground {
  constructor(loadJSON, context, criterion = '', onLoaded = () => {}) {
    this.loadJSON = loadJSON;
    this.onLoaded = onLoaded;
    this.context = context;
    this.criterion = criterion;
    this.token = 0;
    this.values = new Map();
    this.controls = new Map();
    this.localSections = {};
    $('playground-run').onclick = () => this.predict();
    $('playground-reset').onclick = () => this.reset();
    $('playground-criterion').onchange = () => {
      this.criterion = $('playground-criterion').value;
      this.load();
    };
  }
  busy(value) {
    $('playground-inputs').disabled = value || !this.baseline;
    $('playground-criterion').disabled = value || !this.baseline;
    $('playground-reload').disabled = value;
    $('playground-run').disabled = value || !this.baseline;
    $('playground-reset').disabled = value || !this.baseline;
  }
  async load() {
    const token = ++this.token;
    this.baseline = null;
    this.breakdownDetails = null;
    this.values.clear();
    this.controls.clear();
    $('playground-modified').textContent = '0 modified';
    $('playground-output-state').textContent = 'Loading';
    this.busy(true);
    $('playground-model').textContent = '';
    $('playground-inputs').replaceChildren();
    $('playground-output').replaceChildren();
    $('playground-local-view').replaceChildren();
    $('playground-status').textContent =
      'Loading a saved brain and its recorded observation…';
    try {
      const r = await this.loadJSON(
        explanationPath(this.context, this.criterion),
      );
      if (token !== this.token) return;
      this.baseline = r;
      this.criterion = r.criterion;
      this.onLoaded(r);
      const select = $('playground-criterion');
      select.replaceChildren();
      for (const value of r.available_criteria) {
        const option = el('option', value);
        option.value = value;
        select.append(option);
      }
      select.value = r.criterion;
      $('playground-model').textContent =
        `${r.species} ${r.sex} · ${(r.algorithm ?? 'saved brain').toUpperCase()} · ${r.criterion} champion #${r.source?.animal_id ?? '?'} (run ${r.source?.run ?? '?'}) · observation ${r.run}:${r.diagnostic_tick} · ${r.features.length} inputs${r.recurrent_reset ? ' · Zero initial recurrent memory' : ''}`;
      this.buildInputs(r.features);
      this.renderLocalView();
      this.show(r);
      $('playground-status').textContent =
        'Ready · recorded inputs loaded. Edit a signal, then run prediction.';
    } catch (error) {
      if (token === this.token) {
        $('playground-output-state').textContent = 'Unavailable';
        $('playground-status').textContent =
          `Unable to load brain: ${error.message}`;
      }
    } finally {
      if (token === this.token) this.busy(false);
    }
  }
  buildInputs(features) {
    const groups = new Map();
    for (const feature of features) {
      const group = inputGroup(feature.label);
      if (!groups.has(group)) {
        const details = el('details', undefined, 'playground-group');
        details.open = groups.size === 0;
        details.append(el('summary', group));
        groups.set(group, details);
        $('playground-inputs').append(details);
      }
      this.values.set(feature.index, feature.value);
      const row = el('div', undefined, 'playground-input-row');
      const title = el('label', feature.label);

      const spec = controlSpec(feature);
      row.className += ` is-${spec.type}`;
      row.setAttribute(
        'title',
        `Input ${feature.index} · Original value: ${feature.value}`,
      );
      row.setAttribute('data-original', `Original value: ${feature.value}`);
      const input = el(spec.type === 'select' ? 'select' : 'input');
      input.id = `playground-input-${feature.index}`;
      title.htmlFor = input.id;
      input.setAttribute('aria-label', feature.label);
      input.setAttribute(
        'aria-description',
        `Original value: ${feature.value}`,
      );
      if (spec.type === 'select') {
        for (const [value, name] of spec.options) {
          const option = el('option', name);
          option.value = String(value);
          input.append(option);
        }
      } else input.type = spec.type;
      const number = el('input');
      number.type = 'number';
      number.min = '-1';
      number.max = '1';
      number.step = 'any';
      number.setAttribute('aria-label', `${feature.label} exact value`);
      number.setAttribute(
        'aria-description',
        `Original value: ${feature.value}`,
      );
      if (spec.type === 'range') {
        input.min = '-1';
        input.max = '1';
        input.step = '0.001';
      }
      const sync = (value, preserveNumberText = false) => {
        this.values.set(feature.index, value);
        row.setAttribute('data-edited', String(value !== feature.value));
        input.value = String(value);
        input.checked = Boolean(value);
        if (!preserveNumberText) number.value = String(value);
      };
      sync(feature.value);
      const edit = (value, preserveNumberText = false) => {
        if (!Number.isFinite(value) || value < -1 || value > 1) return;
        const changed = this.values.get(feature.index) !== value;
        sync(value, preserveNumberText);
        // Browser controls can emit input and change for one edit. Keep the
        // exact text while typing and redraw only a numerically changed draft.
        if (!changed) return;
        this.renderLocalView();
        this.updateDraftState();
        $('playground-output-state').textContent = 'Edits pending';
        $('playground-status').textContent =
          'Draft changed · local view is live. Run prediction to update the outputs.';
      };
      input.oninput = () =>
        edit(
          spec.type === 'checkbox'
            ? Number(input.checked)
            : Number(input.value),
        );
      input.onchange = input.oninput;
      number.oninput = () => {
        const value = Number(number.value);
        // Keep incomplete typed values editable; redraw only complete valid numbers.
        if (
          number.value.trim() &&
          Number.isFinite(value) &&
          Math.abs(value) <= 1
        )
          edit(value, true);
      };
      number.onchange = () => {
        if (
          !number.value.trim() ||
          !Number.isFinite(Number(number.value)) ||
          Math.abs(Number(number.value)) > 1
        ) {
          number.value = String(this.values.get(feature.index));
          return;
        }
        edit(Number(number.value));
      };
      row.append(title, input);
      // Flags and sex have exact discrete controls, not a conflicting number box.
      if (spec.type === 'range') row.append(number);

      groups.get(group).append(row);
      this.controls.set(feature.index, sync);
    }
    for (const group of groups.values())
      group.children[0].setAttribute(
        'data-count',
        String(group.children.length - 1),
      );
    this.updateDraftState();
  }
  updateDraftState() {
    let count = 0;
    for (const feature of this.baseline?.features ?? [])
      if (this.values.get(feature.index) !== feature.value) count++;
    $('playground-modified').textContent = `${count} modified`;
  }
  setEnvironment(config) {
    // Keep only the small layout/species contracts, not map rows or replay frames.
    this.environment = config
      ? { brains: config.brains, species: config.species }
      : null;
    this.renderLocalView();
  }
  renderLocalView() {
    const root = $('playground-local-view');
    if (!this.baseline) {
      root.replaceChildren();
      return;
    }
    const spec = this.environment?.species?.[this.baseline.species];
    const template = this.environment?.brains?.[spec?.brain];
    if (!template) {
      root.replaceChildren(
        el(
          'p',
          'Local preview needs the recording’s observation layout. Input editing and prediction remain available.',
          'muted',
        ),
      );
      return;
    }
    root.replaceChildren(
      localObservationPreview(
        this.baseline.features.map((f) => this.values.get(f.index)),
        template,
        spec,
        this.localSections,
      ),
    );
  }
  show(report) {
    const root = $('playground-output');
    root.replaceChildren(outputComparison(this.baseline, report));
    $('playground-output-state').textContent =
      report === this.baseline ? 'Baseline' : 'Updated';
    const options = {
      late: report.late_consequence,
      actions: report.outputs.map((r) => r.action),
      policy: report.policy,
      mask: Object.fromEntries(
        report.outputs.map((r) => [r.action, !r.masked]),
      ),
      features: report.features,
      hypothetical: Boolean(report.intervention),
    };
    this.breakdownDetails = null;
    if (lateDecision(options)) {
      const details = el('details', undefined, 'playground-consequences');
      details.open = Boolean(this.breakdownOpen);
      let chart;
      const render = () => {
        if (!details.open || chart) return;
        chart = lateConsequenceView(options);
        if (chart) details.append(chart);
      };
      this.breakdownDetails = details;
      details.ontoggle = () => {
        // A replaced disclosure can still have a queued browser toggle event.
        if (this.breakdownDetails !== details) return;
        this.breakdownOpen = details.open;
        render();
      };
      details.append(el('summary', 'Main net & consequence breakdown'));
      render();
      root.append(details);
    }
  }
  reset() {
    if (!this.baseline) return;
    ++this.token;
    for (const f of this.baseline.features) this.controls.get(f.index)(f.value);
    this.show(this.baseline);
    this.renderLocalView();
    this.updateDraftState();
    $('playground-status').textContent =
      'Reset to the original recorded inputs and baseline prediction.';
    this.busy(false);
  }
  async predict() {
    if (!this.baseline || this.inFlight) return;
    const edits = [];
    for (const feature of this.baseline.features) {
      const value = this.values.get(feature.index);
      if (value !== feature.value) edits.push([feature.index, value]);
    }
    if (!edits.length) {
      this.show(this.baseline);
      $('playground-status').textContent =
        'No edits: showing the original prediction.';
      return;
    }
    const token = ++this.token;
    this.inFlight = true;
    this.busy(true);
    $('playground-output-state').textContent = 'Running';
    $('playground-status').textContent =
      'Evaluating edited inputs with the same saved brain…';
    try {
      if (!this.baseline.model_revision)
        throw Error(
          'Restart the playback server, then Reload brain to enable stable saved-brain comparisons.',
        );
      const revision = this.baseline.model_revision;
      const r = await this.loadJSON(
        explanationPath(this.context, this.criterion, edits, revision),
      );
      if (token !== this.token) return;
      if (r.model_revision !== revision)
        throw Error(
          'Saved brain changed. Reload brain before comparing edited inputs.',
        );
      this.show(r);
      $('playground-status').textContent =
        `Prediction updated · ${edits.length} modified ${edits.length === 1 ? 'input' : 'inputs'} · same saved brain and recorded mask.`;
    } catch (error) {
      if (token === this.token) {
        $('playground-output-state').textContent = 'Not updated';
        $('playground-status').textContent =
          `Prediction failed: ${error.message}`;
      }
    } finally {
      this.inFlight = false;
      if (token === this.token) this.busy(false);
    }
  }
}
