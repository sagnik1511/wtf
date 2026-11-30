import { visualColor } from './theme.mjs';

const NS = 'http://www.w3.org/2000/svg';
const label = (s) => s.replaceAll('_', ' ');
const el = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const svg = (tag, attributes = {}, text) => {
  const n = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes))
    n.setAttribute(key, String(value));
  if (text !== undefined) n.textContent = text;
  return n;
};
const scoreText = (v) =>
  v !== 0 && (Math.abs(v) < 0.001 || Math.abs(v) >= 10000)
    ? v.toExponential(2)
    : v.toFixed(3);
const signed = (v) => `${v >= 0 ? '+' : ''}${scoreText(v)}`;
const numeric = (v, policy) =>
  policy ? `${(v * 100).toFixed(1)}%` : scoreText(v);
const groups = {
  move_forward: 'walk',
  move_backward: 'walk',
  strafe_left: 'walk',
  strafe_right: 'walk',
  swim: 'swim',
  eat: 'feed',
  attack: 'combat',
  challenge: 'combat',
  reproduce: 'reproduce',
  rest: 'idle',
  turn_left: 'idle',
  turn_right: 'idle',
};

// O(actions), transient display data only. Never normalize Q values as probabilities.
export function lateDecision({ late, actions, policy = true, mask = {} }) {
  if (
    !late ||
    !Array.isArray(actions) ||
    !actions.length ||
    actions.length > 32 ||
    new Set(actions).size !== actions.length ||
    !actions.every((a) => typeof a === 'string') ||
    !['base_logits', 'adjustments', 'final_logits'].every(
      (key) =>
        Array.isArray(late[key]) &&
        late[key].length === actions.length &&
        late[key].every(Number.isFinite),
    )
  )
    return null;
  const valid = actions.map((a) => mask?.[a] !== false);
  if (!valid.some(Boolean)) return null;
  const values = (scores) => {
    if (!policy) return scores.slice();
    const peak = Math.max(...scores.filter((_, i) => valid[i]));
    const weights = scores.map((v, i) => (valid[i] ? Math.exp(v - peak) : 0));
    const total = weights.reduce((a, b) => a + b, 0);
    return weights.map((v) => v / total);
  };
  const before = values(late.base_logits),
    after = values(late.final_logits);
  const best = (scores) =>
    scores.reduce(
      (winner, v, i) =>
        valid[i] && (winner < 0 || v > scores[winner]) ? i : winner,
      -1,
    );
  const beforeBest = best(before),
    afterBest = best(after);
  return {
    policy,
    beforeBest,
    afterBest,
    changed: beforeBest !== afterBest,
    rows: actions.map((action, i) => ({
      action,
      before: before[i],
      after: after[i],
      mainScore: late.base_logits[i],
      adjustedScore: late.final_logits[i],
      adjustment: late.adjustments[i],
      valid: valid[i],
    })),
  };
}

// Source evidence is already recorded. It is not an attribution of the learned residual.
export function actionEvidence(action, { evidence, features = [] } = {}) {
  if (evidence) {
    const sources = [
      ['Local witnesses', evidence.collective, groups[action]],
      [
        'General species knowledge',
        evidence.scope === 'both'
          ? evidence.general_consequences
          : evidence.scope === 'species_action'
            ? evidence.consequences
            : [],
        action,
      ],
      [
        'Context knowledge',
        evidence.scope === 'species_action' ? [] : evidence.consequences,
        action,
      ],
    ];
    return sources.flatMap(([source, rows, key]) => {
      const row = rows?.find((item) => item.action === key);
      return row ? [{ source, ...row }] : [];
    });
  }
  const names = new Map(
    features
      .filter((f) => f && typeof f.label === 'string')
      .map((f) => [f.label, f.value]),
  );
  return [
    ['Local witnesses', `Collective ${groups[action]}`],
    ['General species knowledge', `Species action ${action}`],
    ['Context knowledge', `Consequence ${action}`],
  ].flatMap(([source, prefix]) => {
    const values = ['confidence', 'harm', 'feeding', 'birth'].map((part) =>
      names.get(`${prefix} ${part}`),
    );
    return values.every(Number.isFinite)
      ? [
          {
            source,
            ...Object.fromEntries(
              ['confidence', 'harm', 'feeding', 'birth'].map((part, i) => [
                part,
                values[i],
              ]),
            ),
          },
        ]
      : [];
  });
}

function comparisonChart(decision, focused, selectAction) {
  const height = 53 + decision.rows.length * 36;
  const chart = svg('svg', {
    viewBox: `0 0 690 ${height}`,
    // Interactive descendants must remain exposed in the accessibility tree.
    role: 'group',
    'aria-label': decision.policy
      ? 'Main-network logits, consequence markers, adjusted logits, and final probabilities'
      : 'Main-network Q values, consequence markers, adjusted Q values, and final returns',
  });
  chart.append(
    svg('text', { x: 5, y: 18 }, 'Action'),
    svg(
      'text',
      { x: 140, y: 18 },
      decision.policy ? 'Main-net logit' : 'Main-net Q',
    ),
    svg('text', { x: 365, y: 18, 'text-anchor': 'middle' }, 'Consequence'),
    svg(
      'text',
      { x: 525, y: 18, 'text-anchor': 'middle' },
      decision.policy ? 'Adjusted logit' : 'Adjusted Q',
    ),
    svg(
      'text',
      { x: 590, y: 18 },
      decision.policy ? 'Prediction' : 'Final return',
    ),
  );
  const rawExtent = Math.max(
    0.001,
    ...decision.rows.map((r) => Math.abs(r.mainScore)),
  );
  const finalExtent = Math.max(
    0.001,
    ...decision.rows.map((r) => Math.abs(r.after)),
  );
  const adjustmentExtent = Math.max(
    0.001,
    ...decision.rows.map((r) => Math.abs(r.adjustment)),
  );
  decision.rows.forEach((row, i) => {
    const y = 44 + i * 36;
    const group = svg('g', { opacity: row.valid ? 1 : 0.75 });
    if (row.action === focused)
      group.append(
        svg('rect', {
          x: 0,
          y: y - 17,
          width: 690,
          height: 34,
          rx: 5,
          fill: visualColor('#8ac8ff'),
          opacity: 0.09,
        }),
      );
    if (i === decision.beforeBest)
      group.append(
        svg('rect', {
          x: 132,
          y: y - 16,
          width: 132,
          height: 32,
          rx: 4,
          fill: 'none',
          stroke: visualColor('#8ac8ff'),
        }),
      );
    if (i === decision.afterBest)
      group.append(
        svg('rect', {
          x: 474,
          y: y - 16,
          width: 214,
          height: 32,
          rx: 4,
          fill: 'none',
          stroke: visualColor('#7de2bd'),
        }),
      );
    group.append(
      svg(
        'text',
        { x: 5, y },
        `${label(row.action)}${row.valid ? '' : ' · masked'}`,
      ),
    );
    const rawWidth = 48 * (Math.abs(row.mainScore) / rawExtent);
    group.append(
      svg('text', { x: 257, y, 'text-anchor': 'end' }, signed(row.mainScore)),
      svg('line', {
        x1: 195,
        x2: 195,
        y1: y + 3,
        y2: y + 13,
        stroke: visualColor('#61798f'),
      }),
      svg('rect', {
        x: row.mainScore < 0 ? 195 - rawWidth : 195,
        y: y + 5,
        width: rawWidth,
        height: 7,
        rx: 2,
        fill: visualColor('#8ac8ff'),
      }),
    );
    const marker = svg('g', {
      class: 'late-consequence-marker',
      role: 'button',
      tabindex: '0',
      'aria-label': `Inspect consequences for ${label(row.action)}: ${signed(row.adjustment)} ${decision.policy ? 'logit' : 'Q'} change`,
    });
    marker.append(
      svg('rect', {
        x: 296,
        y: y - 16,
        width: 140,
        height: 32,
        rx: 4,
        fill: 'transparent',
      }),
    );
    const increase = row.adjustment > 0,
      decrease = row.adjustment < 0;
    const markerColor = visualColor(
      increase ? '#7de2bd' : decrease ? '#ff9aab' : '#61798f',
    );
    if (increase || decrease)
      marker.append(
        svg('path', {
          d: increase
            ? `M300 ${y - 2} l5 -8 5 8 Z`
            : `M300 ${y - 9} l5 8 5 -8 Z`,
          fill: markerColor,
        }),
      );
    else
      marker.append(
        svg('circle', { cx: 305, cy: y - 5, r: 3, fill: markerColor }),
      );
    const deltaWidth = 48 * (Math.abs(row.adjustment) / adjustmentExtent);
    marker.append(
      svg(
        'text',
        { x: 365, y, 'text-anchor': 'middle' },
        signed(row.adjustment),
      ),
      svg('line', {
        x1: 365,
        x2: 365,
        y1: y + 3,
        y2: y + 13,
        stroke: visualColor('#61798f'),
      }),
      svg('rect', {
        x: decrease ? 365 - deltaWidth : 365,
        y: y + 5,
        width: deltaWidth,
        height: 7,
        rx: 2,
        fill: markerColor,
      }),
    );
    marker.onclick = () => selectAction?.(row.action);
    marker.onkeydown = (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault?.();
        selectAction?.(row.action);
      }
    };
    group.append(
      marker,
      svg(
        'text',
        { x: 550, y, 'text-anchor': 'end' },
        signed(row.adjustedScore),
      ),
    );
    const finalWidth = decision.policy
      ? 65 * row.after
      : 32 * (Math.abs(row.after) / finalExtent);
    const finalCenter = decision.policy ? 590 : 625;
    group.append(
      svg(
        'text',
        { x: 680, y, 'text-anchor': 'end' },
        numeric(row.after, decision.policy),
      ),
      svg('rect', {
        x: finalCenter + (row.after < 0 ? -finalWidth : 0),
        y: y + 5,
        width: finalWidth,
        height: 7,
        rx: 2,
        fill: visualColor('#7de2bd'),
      }),
    );
    group.append(
      svg(
        'title',
        {},
        `${label(row.action)}: main-net ${decision.policy ? 'logit' : 'Q'} ${signed(row.mainScore)}; consequence ${signed(row.adjustment)}; adjusted score ${signed(row.adjustedScore)}; final prediction ${numeric(row.after, decision.policy)}${row.valid ? '' : '; unavailable under the recorded mask'}`,
      ),
    );
    chart.append(group);
  });
  return chart;
}

function evidenceTable(action, options) {
  const root = el('div', undefined, 'late-evidence-detail');
  root.append(
    el(
      'h4',
      `${options.hypothetical ? 'What-if evidence' : 'Saved evidence'} for ${label(action)}`,
    ),
  );
  const rows = actionEvidence(action, options).filter((row) =>
    ['confidence', 'harm', 'feeding', 'birth'].every((key) =>
      Number.isFinite(row[key]),
    ),
  );
  if (!rows.length) {
    root.append(
      el(
        'p',
        'Source evidence is unavailable for this input; the score adjustment is shown above.',
        'muted',
      ),
    );
    return root;
  }
  const table = el('table', undefined, 'late-evidence-table');
  const head = el('tr');
  for (const title of ['Source', 'Confidence', 'Harm', 'Feeding', 'Birth'])
    head.append(el('th', title));
  const thead = el('thead');
  thead.append(head);
  table.append(thead);
  const body = el('tbody');
  for (const row of rows) {
    const tr = el('tr');
    tr.append(el('th', row.source));
    for (const part of ['confidence', 'harm', 'feeding', 'birth']) {
      const cell = el('td');
      if (!row.confidence && part !== 'confidence')
        cell.append(el('span', '—'));
      else {
        const gauge = el('span', undefined, 'late-evidence-gauge');
        gauge.setAttribute('role', 'meter');
        gauge.setAttribute('aria-label', `${row.source} ${part}`);
        gauge.setAttribute('aria-valuemin', '0');
        gauge.setAttribute('aria-valuemax', '1');
        gauge.setAttribute(
          'aria-valuenow',
          String(Math.max(0, Math.min(1, row[part]))),
        );
        gauge.setAttribute(
          'aria-valuetext',
          `${(100 * row[part]).toFixed(0)}%`,
        );
        const fill = el('span');
        fill.style.width = `${100 * Math.max(0, Math.min(1, row[part]))}%`;
        gauge.append(fill);
        cell.append(gauge, el('span', `${(100 * row[part]).toFixed(0)}%`));
      }
      tr.append(cell);
    }
    body.append(tr);
  }
  table.append(body);
  const scroll = el('div', undefined, 'late-evidence-scroll');
  scroll.setAttribute('tabindex', '0');
  scroll.setAttribute('role', 'region');
  scroll.setAttribute(
    'aria-label',
    'Saved consequence evidence, scroll horizontally',
  );
  scroll.append(table);
  root.append(scroll);
  root.append(
    el(
      'p',
      rows.every((r) => r.confidence === 0)
        ? 'No evidence yet. Zero confidence means unknown, not a harmful outcome.'
        : 'These are the saved outcome estimates, not separate causal contributions. Private weights combine them with hunger, health and readiness.',
      'muted',
    ),
  );
  return root;
}

export function lateConsequenceView(options) {
  const decision = lateDecision(options);
  if (!decision) return null;
  const root = el('section', undefined, 'late-consequence-view');
  root.append(el('h3', 'How consequences change the decision'));
  root.append(
    el(
      'p',
      `Top action: ${label(decision.rows[decision.beforeBest].action)} → ${label(decision.rows[decision.afterBest].action)}`,
      `late-decision-summary${decision.changed ? ' changed' : ''}`,
    ),
  );
  root.append(
    el(
      'p',
      decision.policy
        ? 'Main-net and adjusted logits are raw scores, not probabilities. The final prediction applies softmax with the recorded mask, if present.'
        : 'The main-net Q value receives an additive Q-value adjustment. Final returns stay on their real scale; no softmax is applied.',
      'muted',
    ),
  );
  const flow = el(
    'div',
    decision.policy
      ? 'Main-net logit + learned consequence change → adjusted logit → mask / softmax → prediction'
      : 'Main-net Q + learned consequence change → adjusted Q → final return',
    'late-decision-flow',
  );
  root.append(flow);
  const state = options.state ?? {};
  if (options.target !== state.lateTarget) {
    state.lateAction = options.target;
    state.lateTarget = options.target;
  }
  let focused = decision.rows.some((r) => r.action === state.lateAction)
    ? state.lateAction
    : decision.rows.some((r) => r.action === options.target)
      ? options.target
      : decision.rows[decision.afterBest].action;
  const controls = el('label', undefined, 'late-action-control');
  controls.append(el('span', 'Inspect evidence for'));
  const select = el('select');
  select.setAttribute('aria-label', 'Action evidence to inspect');
  for (const row of decision.rows) {
    const option = el(
      'option',
      `${label(row.action)}${row.valid ? '' : ' · masked'}`,
    );
    option.value = row.action;
    select.append(option);
  }
  select.value = focused;
  controls.append(select);
  root.append(controls);
  const content = el('div');
  const render = () => {
    const scroll = el('div', undefined, 'late-comparison-scroll');
    scroll.setAttribute('tabindex', '0');
    scroll.setAttribute('role', 'region');
    scroll.setAttribute(
      'aria-label',
      'Main-net scores, consequence markers and predictions, scroll horizontally',
    );
    scroll.append(
      comparisonChart(decision, focused, (action) => {
        focused = action;
        select.value = action;
        state.lateAction = action;
        render();
        select.focus?.({ preventScroll: true });
      }),
    );
    content.replaceChildren(scroll, evidenceTable(focused, options));
  };
  render();
  select.onchange = () => {
    focused = select.value;
    state.lateAction = focused;
    render();
  };
  root.append(
    content,
    el(
      'p',
      'Top action means the highest prediction; exploration can still choose another action. Evidence for masked actions remains inspectable.',
      'muted',
    ),
  );
  return root;
}
