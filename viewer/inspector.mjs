import { gepSceneLayout } from './input-layout.mjs';
import { lateConsequenceView } from './late-consequence-view.mjs';
import { collectivePanel } from './collective-view.mjs';
import { SCENT_OFFSETS, SCENT_SECTORS } from './tracking.mjs';
import { visualColor } from './theme.mjs';
import {
  observationView,
  predictionView,
  TARGET_COLORS,
} from './inspector-stats.mjs';
import {
  DEFAULT_NETWORK_RANK,
  observationRouting,
} from './network-structure.mjs';
import { activationPanel } from './brain-activations.mjs';
const NS = 'http://www.w3.org/2000/svg';
const label = (action) => action.replaceAll('_', ' ');
const el = (tag, value, cls) => {
  const n = document.createElement(tag);
  if (value !== undefined) n.textContent = value;
  if (cls) n.className = cls;
  return n;
};
const svg = (tag, attrs = {}, value) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (value !== undefined) n.textContent = value;
  return n;
};
const format = (value, policy) =>
  policy ? `${(value * 100).toFixed(1)}%` : value.toFixed(3);
function section(title) {
  const n = el('section', undefined, 'inspector-visual');
  n.append(el('h3', title));
  return n;
}
function gauge(name, value) {
  const n = el('div', undefined, 'input-gauge'),
    track = el('div', undefined, 'input-gauge-track'),
    fill = el('span');
  fill.style.width = `${100 * Math.max(0, Math.min(1, value))}%`;
  track.append(fill);
  n.append(el('span', `${name} ${(value * 100).toFixed(0)}%`), track);
  return n;
}
function radar(
  observation,
  baseFraction,
  fieldOfView = 360,
  sightFraction = 1,
) {
  const chart = svg('svg', {
    viewBox: '0 0 280 194',
    role: 'img',
    'aria-label':
      'Sampled observation radar. Targets are relative to the animal; north is up.',
    class: 'observation-radar',
  });
  const cx = 140,
    cy = 94,
    r = 76;
  chart.append(
    svg('circle', {
      cx,
      cy,
      r,
      fill: visualColor('#0b131c'),
      stroke: visualColor('#415569'),
    }),
  );
  const sightR = r * sightFraction;
  if (sightFraction < 1)
    chart.setAttribute('data-stranded-sight-fraction', String(sightFraction));
  if (sightFraction < 1 && fieldOfView === 360)
    chart.append(
      svg('circle', {
        cx,
        cy,
        r: sightR,
        fill: visualColor('#8ac8ff22'),
        stroke: visualColor('#8ac8ff88'),
      }),
    );
  if ([150, 180, 210].includes(fieldOfView)) {
    const angle = Math.atan2(observation.heading[1], observation.heading[0]);
    const half = (fieldOfView * Math.PI) / 360;
    const start = angle - half,
      end = angle + half;
    chart.append(
      svg('path', {
        d: `M ${cx} ${cy} L ${cx + sightR * Math.cos(start)} ${cy + sightR * Math.sin(start)} A ${sightR} ${sightR} 0 ${fieldOfView > 180 ? 1 : 0} 1 ${cx + sightR * Math.cos(end)} ${cy + sightR * Math.sin(end)} Z`,
        fill: visualColor('#8ac8ff22'),
        stroke: visualColor('#8ac8ff88'),
        'data-visual-field': String(fieldOfView),
      }),
    );
    chart.setAttribute(
      'aria-label',
      `Sampled observation radar: front ${fieldOfView}-degree visual field; north is up.`,
    );
  }
  for (const [x1, y1, x2, y2] of [
    [cx - r, cy, cx + r, cy],
    [cx, cy - r, cx, cy + r],
  ])
    chart.append(
      svg('line', { x1, y1, x2, y2, stroke: visualColor('#263341') }),
    );
  if (baseFraction < 1)
    chart.append(
      svg('circle', {
        cx,
        cy,
        r: r * baseFraction,
        fill: 'none',
        stroke: visualColor('#8ac8ff88'),
        'stroke-dasharray': '3 4',
      }),
    );
  chart.append(
    svg('text', { x: cx, y: 12, 'text-anchor': 'middle' }, 'N'),
    svg('text', { x: cx + r + 9, y: cy + 4 }, 'E'),
  );
  for (const target of observation.targets) {
    const x = cx + target.dx * r,
      y = cy + target.dy * r,
      color = TARGET_COLORS[target.category];
    const mark =
      target.category === 'food'
        ? svg('rect', {
            x: x - 3.5,
            y: y - 3.5,
            width: 7,
            height: 7,
            fill: color,
          })
        : target.category === 'predator'
          ? svg('path', {
              d: `M ${x} ${y - 5} L ${x + 4.5} ${y + 4} L ${x - 4.5} ${y + 4} Z`,
              fill: color,
            })
          : svg('circle', {
              cx: x,
              cy: y,
              r: 4,
              fill: target.category === 'mate' ? 'none' : color,
              stroke: color,
            });
    mark.append(
      svg(
        'title',
        {},
        `${observation.relationshipBased ? ({ prey: 'edible animal', predator: 'threat' }[target.category] ?? target.category) : target.category} slot ${target.slot}: relative (${target.dx.toFixed(3)}, ${target.dy.toFixed(3)}), distance ${target.distance.toFixed(3)}`,
      ),
    );
    chart.append(mark);
  }
  const [hx, hy] = observation.heading;
  chart.append(
    svg('line', {
      x1: cx,
      y1: cy,
      x2: cx + hx * 12,
      y2: cy + hy * 12,
      stroke: visualColor('#fff'),
      'stroke-width': 2,
    }),
    svg('circle', { cx, cy, r: 2.5, fill: visualColor('#fff') }),
  );
  chart.append(
    svg(
      'text',
      { x: cx, y: 190, 'text-anchor': 'middle' },
      [150, 180, 210].includes(fieldOfView)
        ? `Blue sector = front ${fieldOfView}° sight`
        : 'Heading shown · circle = maximum sight',
    ),
  );
  return chart;
}
function trackingPanel(tracking) {
  const panel = section('Movement memory & scent');
  panel.className += ' tracking-panel';
  if (tracking.steps) {
    panel.append(
      el(
        'p',
        `Visual memory · ${tracking.steps} steps`,
        'muted inspector-note',
      ),
    );
    const chart = svg('svg', {
      viewBox: '0 0 280 210',
      role: 'img',
      'aria-label':
        'Personal movement history. Gaps are unobserved, dashed lines estimate last observed velocity; no hidden movement is shown.',
      class: 'movement-history',
    });
    const extent = Math.max(
      1,
      ...tracking.tracks.flatMap((t) => [
        Math.abs(t.dx) + Math.abs(t.vx),
        Math.abs(t.dy) + Math.abs(t.vy),
        ...t.history
          .filter((p) => p.seen)
          .flatMap((p) => [Math.abs(p.dx), Math.abs(p.dy)]),
      ]),
    );
    const r = 76 / extent,
      x = (v) => 140 + v * r,
      y = (v) => 96 + v * r;
    chart.append(
      svg('circle', {
        cx: 140,
        cy: 96,
        r: 76,
        fill: visualColor('#0b131c'),
        stroke: visualColor('#415569'),
      }),
      svg('text', { x: 140, y: 12, 'text-anchor': 'middle' }, 'N'),
      svg('circle', { cx: 140, cy: 96, r: 3, fill: visualColor('#fff') }),
    );
    for (const t of tracking.tracks) {
      const color = TARGET_COLORS[t.category],
        group = svg('g', { opacity: Math.max(0.25, t.confidence) });
      const points = [
        ...t.history.filter((p) => p.seen).reverse(),
        { lag: t.age, dx: t.dx, dy: t.dy },
      ].sort((a, b) => b.lag - a.lag);
      for (let i = 0; i < points.length; i++) {
        const p = points[i],
          prior = points[i - 1];
        if (prior && prior.lag - p.lag === 1)
          group.append(
            svg('line', {
              x1: x(prior.dx),
              y1: y(prior.dy),
              x2: x(p.dx),
              y2: y(p.dy),
              stroke: color,
              'stroke-width': 2,
            }),
          );
        group.append(
          svg('circle', { cx: x(p.dx), cy: y(p.dy), r: 2, fill: color }),
        );
      }
      const current = svg('circle', {
        cx: x(t.dx),
        cy: y(t.dy),
        r: 5,
        stroke: color,
        'stroke-width': 2,
        fill: t.visible ? color : 'none',
      });
      current.append(
        svg(
          'title',
          {},
          `${t.category} track ${t.slot}: ${t.visible ? 'visible' : `${t.age} steps since seen`} · ${(t.confidence * 100).toFixed(0)}% confidence`,
        ),
      );
      group.append(current);
      if (t.vx || t.vy) {
        const ex = x(t.dx + t.vx),
          ey = y(t.dy + t.vy);
        group.append(
          svg('line', {
            x1: x(t.dx),
            y1: y(t.dy),
            x2: ex,
            y2: ey,
            stroke: color,
            'stroke-dasharray': '3 2',
            'stroke-width': 2,
          }),
        );
      }
      chart.append(group);
    }
    chart.append(
      svg(
        'text',
        { x: 140, y: 198, 'text-anchor': 'middle' },
        'Dots = sightings · dashed line = velocity estimate',
      ),
    );
    panel.append(chart);
    if (!tracking.tracks.length)
      panel.append(
        el('p', 'No recent animal sightings in this sample.', 'muted'),
      );
  }
  if (tracking.scent.length) {
    panel.append(el('p', `Local scent · radius ${tracking.radius}`, 'muted'));
    const grids = el('div', undefined, 'scent-grids');
    for (const channel of tracking.scent) {
      const label = channel.blended
        ? 'Blended scent'
        : `${channel.species} · ${channel.sex === 'any' ? 'all sexes' : channel.sex}`;
      const tile = el('div', undefined, 'scent-channel');
      tile.append(el('h4', label));
      const chart = svg('svg', {
        viewBox: '0 0 126 138',
        role: 'img',
        'aria-label': `${label} local scent pattern; north is up.`,
        class: 'scent-grid',
      });
      chart.append(svg('text', { x: 63, y: 11, 'text-anchor': 'middle' }, 'N'));
      channel.strengths.forEach((strength, i) => {
        const [dx, dy] = SCENT_OFFSETS[i],
          rx = 3 + (dx + 1) * 40,
          ry = 16 + (dy + 1) * 40,
          color = visualColor(channel.sex === 'male' ? '#c6a5ff' : '#7de2bd');
        chart.append(
          svg('rect', {
            x: rx,
            y: ry,
            width: 38,
            height: 38,
            rx: 3,
            fill: color,
            'fill-opacity': 0.05 + 0.5 * strength,
            stroke: visualColor('#415569'),
          }),
        );
        const number = svg(
          'text',
          {
            x: rx + 19,
            y: ry + 23,
            'text-anchor': 'middle',
            style: `fill:${visualColor('#fff')}`,
          },
          String(Math.round(strength * 100)),
        );
        number.append(
          svg(
            'title',
            {},
            `${SCENT_SECTORS[i]} · ${(strength * 100).toFixed(0)}% ${channel.blended ? 'blended strength' : 'freshness'}${i === 0 ? ' · own cell; own scent may be included' : ''}`,
          ),
        );
        chart.append(number);
      });
      tile.append(chart);
      grids.append(tile);
    }
    panel.append(grids);
  }
  return panel;
}

function savedDisclosure(node, key, sections) {
  node.open = Boolean(sections[key]);
  node.ontoggle = () => {
    sections[key] = node.open;
  };
  return node;
}
function inputDetails(observation, sections) {
  const fragment = el('div');
  const vitals = el('div', undefined, 'input-gauges');
  vitals.append(
    gauge('Energy', observation.energy),
    gauge('Health', observation.health),
  );
  fragment.append(vitals);
  const neighbors = el('div', undefined, 'blocked-inputs');
  observation.blocked.forEach((v, i) =>
    neighbors.append(
      el(
        'span',
        `${['Front', 'Right', 'Back', 'Left'][i]} ${v ? 'blocked' : 'open'}`,
        v ? 'blocked' : 'open',
      ),
    ),
  );
  fragment.append(neighbors);
  if (observation.semantic) {
    const details = el('details', undefined, 'feature-details');
    details.append(el('summary', 'V6 soft categories'));
    savedDisclosure(details, 'semantic', sections);
    const render = () => {
      if (details.children.length > 1) return;
      for (const row of observation.semantic)
        details.append(
          el(
            'p',
            row.members
              .map((m) => `${m.name}: ${(m.value * 100).toFixed(0)}%`)
              .join(' · '),
            'muted',
          ),
        );
      details.append(
        el(
          'p',
          'First 48 nonempty groups. Full semantic inputs remain in the raw vector and brain view.',
          'muted',
        ),
      );
    };
    details.ontoggle = () => {
      sections.semantic = details.open;
      if (details.open) render();
    };
    if (details.open) render();
    fragment.append(details);
  }
  if (observation.opportunities) {
    const opportunities = el('div', undefined, 'blocked-inputs');
    for (const [action, value] of Object.entries(observation.opportunities))
      opportunities.append(
        el(
          'span',
          `${action}: ${value ? 'possible' : 'unavailable'}`,
          value ? 'open' : 'blocked',
        ),
      );
    fragment.append(opportunities);
  }
  if (observation.terrain) {
    const t = observation.terrain,
      d = el('details', undefined, 'feature-details');
    d.append(el('summary', 'Sampled terrain inputs'));
    savedDisclosure(d, 'terrain', sections);
    d.append(
      el(
        'p',
        `Depth ${t.depth.toFixed(1)} · Elevation ${t.elevation.toFixed(1)} · Flow (${t.flow.map((v) => v.toFixed(2)).join(', ')})`,
        'muted',
      ),
    );
    d.append(
      el(
        'p',
        t.neighbors
          .map(
            (v, i) =>
              `${['Front', 'Right', 'Back', 'Left'][i]}: depth ${v.depth.toFixed(1)}, climb ${v.climb.toFixed(1)}`,
          )
          .join(' · '),
        'muted',
      ),
    );
    fragment.append(d);
  }
  if (observation.mating) {
    const m = observation.mating,
      d = el('details', undefined, 'feature-details');
    d.append(
      el(
        'summary',
        `Mating inputs · ${m.ready ? 'self ready' : 'self not ready'}`,
      ),
    );
    savedDisclosure(d, 'mating', sections);
    if (Number.isFinite(m.selfIntent)) {
      d.append(
        gauge('Own consent remaining', m.selfIntent),
        gauge('Visible mate consent remaining', m.mateIntent),
        el(
          'p',
          `Nearby consenting pair opportunity ${m.consentingPair ? 'yes' : 'no'}`,
        ),
      );
    }
    d.append(
      gauge('Maturity', m.maturity),
      gauge('Cooldown remaining', m.cooldown),
    );
    d.append(
      el(
        'p',
        `${m.sex} · Mate target ${m.present ? (m.mateReady ? 'ready' : 'not ready') : 'not seen'} · Pair opportunity ${m.pair ? 'yes' : 'no'}`,
        'muted',
      ),
    );
    fragment.append(d);
  }
  return fragment;
}
function predictions(diagnostic, heading) {
  const values = predictionView(diagnostic),
    root = section(
      heading ??
        (diagnostic.action_probabilities
          ? 'Action probabilities'
          : 'Estimated action returns'),
    );
  if (!values) {
    root.append(el('p', 'No recorded action predictions.', 'muted'));
    return root;
  }
  root.append(
    el(
      'p',
      values.policy
        ? 'Sampled next-decision probabilities; outlined = top prediction.'
        : diagnostic.algorithm === 'gep'
          ? 'Similarity-weighted expected returns, not probabilities. Exploration can choose another action.'
          : 'Q values, not probabilities. Exploration can choose another action.',
      'muted inspector-note',
    ),
  );
  for (const action of values.actions) {
    const row = el(
        'div',
        undefined,
        `prediction-row${action.best ? ' best' : ''}${action.masked ? ' masked' : ''}`,
      ),
      track = el('div', undefined, 'prediction-track'),
      fill = el('span', undefined, 'prediction-fill'),
      zero = el('i', undefined, 'prediction-zero');
    fill.style.left = `${action.left}%`;
    fill.style.width = `${action.width}%`;
    fill.style.backgroundColor = action.color;
    zero.style.left = `${values.zero}%`;
    track.append(fill, zero);
    row.append(
      el('span', label(action.action) + (action.masked ? ' · masked' : '')),
      track,
      el('strong', format(action.value, values.policy)),
    );
    root.append(row);
  }
  root.append(
    el(
      'p',
      values.policy
        ? 'Scale 0–100%'
        : `Scale ${values.min.toFixed(2)} to ${values.max.toFixed(2)} · vertical line = zero`,
      'muted inspector-scale',
    ),
  );
  return root;
}
function historyGraph(samples, policy, sections) {
  const d = el('details', undefined, 'prediction-history');
  d.append(el('summary', 'Recent prediction samples'));
  d.open = Boolean(sections.history);
  d.append(
    el(
      'p',
      'Up to 64 recorded samples · no future frames. Dots show recorded values; gaps are not filled.',
      'muted inspector-note',
    ),
  );
  let rendered = false;
  function render() {
    if (rendered) return;
    rendered = true;
    const points = [];
    for (const sample of samples) {
      const view = predictionView(sample.diagnostic);
      if (view?.policy === policy) points.push({ tick: sample.tick, view });
    }
    if (!points.length) {
      d.append(el('p', 'No samples in the loaded replay window.', 'muted'));
      return;
    }
    const chart = svg('svg', {
      viewBox: '0 0 280 146',
      role: 'img',
      'aria-label': policy
        ? 'Recorded action probabilities over time'
        : 'Recorded Q values over time',
      class: 'prediction-trend',
    });
    const first = points[0].tick,
      last = points.at(-1).tick,
      min = policy ? 0 : Math.min(...points.map((p) => p.view.min)),
      maximum = policy ? 1 : Math.max(...points.map((p) => p.view.max));
    const max = maximum === min ? min + 1 : maximum,
      span = max - min;
    for (const fraction of [0, 0.5, 1]) {
      const y = 10 + fraction * 105;
      chart.append(
        svg('line', {
          x1: 38,
          y1: y,
          x2: 272,
          y2: y,
          stroke: visualColor('#263341'),
        }),
        svg(
          'text',
          { x: 34, y: y + 4, 'text-anchor': 'end' },
          policy
            ? `${(1 - fraction) * 100}%`
            : (max - fraction * span).toFixed(1),
        ),
      );
    }
    for (const p of points)
      for (const a of p.view.actions) {
        const dot = svg('circle', {
          cx:
            first === last
              ? 155
              : 38 + ((p.tick - first) / (last - first)) * 234,
          cy: 10 + ((max - a.value) / span) * 105,
          r: 2.5,
          fill: a.color,
        });
        dot.append(
          svg(
            'title',
            {},
            `${label(a.action)} · step ${p.tick}: ${format(a.value, policy)}`,
          ),
        );
        chart.append(dot);
      }
    chart.append(
      svg('text', { x: 38, y: 137 }, String(first)),
      svg('text', { x: 272, y: 137, 'text-anchor': 'end' }, String(last)),
    );
    d.append(chart);
  }
  d.ontoggle = () => {
    sections.history = d.open;
    if (d.open) render();
  };
  if (d.open) render();
  return d;
}

function groupSenses(observation) {
  const root = el('div', undefined, 'inspector-visual');
  root.append(el('h4', 'Visible same-species group'));
  const [density, cf, cr, hf, hr, nf, nr, present] = observation.group;
  const chart = svg('svg', {
    viewBox: '0 0 160 150',
    role: 'img',
    'aria-label':
      'Visible group: square is local center, circle nearest peer, line mean heading; forward is up.',
    style: 'max-width:160px;display:block',
  });
  chart.append(
    svg('circle', {
      cx: 80,
      cy: 75,
      r: 52,
      fill: visualColor('#0b131c'),
      stroke: visualColor('#415569'),
    }),
    svg('text', { x: 80, y: 14, 'text-anchor': 'middle' }, 'Forward'),
    svg('circle', { cx: 80, cy: 75, r: 3, fill: visualColor('#fff') }),
  );
  if (present) {
    const color = visualColor('#79d6df'),
      x = 80 + cr * 52,
      y = 75 - cf * 52;
    chart.append(
      svg('rect', { x: x - 4, y: y - 4, width: 8, height: 8, fill: color }),
      svg('circle', {
        cx: 80 + nr * 52,
        cy: 75 - nf * 52,
        r: 5,
        fill: 'none',
        stroke: color,
        'stroke-width': 2,
      }),
      svg('line', {
        x1: x,
        y1: y,
        x2: x + hr * 18,
        y2: y - hf * 18,
        stroke: color,
        'stroke-width': 2,
      }),
    );
  }
  chart.append(
    svg(
      'text',
      { x: 80, y: 142, 'text-anchor': 'middle' },
      present
        ? `Sample ${Math.round(density * 100)}% full`
        : 'No visible peers',
    ),
  );
  root.append(chart);
  return root;
}

function compactSenses(observation) {
  const root = el('div', undefined, 'inspector-visual');
  for (const scent of observation.compactScents ?? []) {
    root.append(
      el(
        'h4',
        scent.species === 'blended'
          ? 'Blended scent'
          : `${scent.species} ${scent.sex}`,
      ),
    );
    const chart = svg('svg', {
      viewBox: '0 0 140 140',
      role: 'img',
      'aria-label': 'Scent bearing relative to the animal',
      class: 'compact-scent-bearing',
      style: 'max-width:96px;display:block',
    });
    chart.append(
      svg('circle', {
        cx: 70,
        cy: 70,
        r: 43,
        fill: visualColor('#0b131c'),
        stroke: visualColor('#415569'),
      }),
    );
    for (const [letter, x, y] of [
      ['F', 70, 18],
      ['R', 125, 75],
      ['B', 70, 132],
      ['L', 15, 75],
    ])
      chart.append(svg('text', { x, y, 'text-anchor': 'middle' }, letter));
    chart.append(
      svg('circle', { cx: 70, cy: 70, r: 3, fill: visualColor('#fff') }),
    );
    if (scent.strength > 0) {
      const x = 70 + scent.right * 38,
        y = 70 - scent.forward * 38,
        color = visualColor('#7de2bd');
      chart.append(
        svg('line', {
          x1: 70,
          y1: 70,
          x2: x,
          y2: y,
          stroke: color,
          'stroke-width': 2,
          opacity: 0.25 + 0.75 * scent.freshness,
        }),
        svg('circle', { cx: x, cy: y, r: 4, fill: color }),
      );
    }
    const row = el('div'),
      signals = el('div');
    row.style.display = 'grid';
    row.style.gridTemplateColumns = '96px minmax(0, 1fr)';
    row.style.alignItems = 'center';
    row.style.gap = '10px';
    signals.append(
      gauge('Strength', scent.strength),
      gauge('Freshness', scent.freshness),
    );
    row.append(chart, signals);
    root.append(row);
  }
  return root;
}

// Reuse the inspector's input decoder and graphics for a hypothetical vector.
// This draws beliefs only; it never queries a world or recalculates masks/LOS.
export function aggregateScenePanel(features, template) {
  const root = section('Aggregated fuzzy scene');
  const layout = gepSceneLayout(template);
  if (
    !layout ||
    !Array.isArray(features) ||
    features.length !== layout.width ||
    !features.every(Number.isFinite)
  ) {
    root.append(
      el(
        'p',
        'Fuzzy scene layout is unavailable or incompatible. No individual locations can be reconstructed.',
        'muted',
      ),
    );
    return root;
  }
  root.append(
    el(
      'p',
      `${layout.width} scene inputs · ${layout.directions} relative movement directions · ${layout.bands} distance bands · ${layout.species.length} species. These are aggregate pressures and soft densities, not individual animal locations.`,
      'muted',
    ),
  );
  root.append(
    el(
      'p',
      'Front/right/back/left are relative to the animal. Passable is physical eligibility; effort, danger, role pressure and abundance remain separate signals. Bands follow near-to-far order; density is not an exact animal count. Long sections scroll to retain every field.',
      'muted',
    ),
  );
  for (const group of layout.groups) {
    const block = el('section', undefined, 'collective-group');
    block.append(el('h4', group.title));
    const chart = svg('svg', {
      viewBox: `0 0 380 ${(group.end - group.start) * 23 + 12}`,
      role: 'img',
      'aria-label': `${group.title}: aggregate fuzzy inputs`,
    });
    for (let i = group.start; i < group.end; i++) {
      const label = layout.names[i],
        value = features[i],
        y = (i - group.start) * 23 + 14;
      const clipped = Math.max(-1, Math.min(1, value));
      const name = svg(
        'text',
        { x: 2, y, 'font-size': 10, fill: visualColor('#fff') },
        label.length > 35 ? `${label.slice(0, 34)}…` : label,
      );
      name.append(svg('title', {}, label));
      chart.append(name);
      chart.append(
        svg('rect', {
          x: 231,
          y: y - 9,
          width: 105,
          height: 9,
          rx: 2,
          fill: visualColor('#263341'),
        }),
      );
      const bar = svg('rect', {
        x: clipped < 0 ? 283 + 52 * clipped : 283,
        y: y - 9,
        width: 52 * Math.abs(clipped),
        height: 9,
        rx: 2,
        fill: visualColor(clipped < 0 ? '#ff9aab' : '#7de2bd'),
      });
      bar.append(svg('title', {}, `${label}: ${value.toPrecision(6)}`));
      chart.append(
        bar,
        svg(
          'text',
          {
            x: 377,
            y,
            'text-anchor': 'end',
            'font-size': 10,
            fill: visualColor('#fff'),
          },
          value.toFixed(3),
        ),
      );
    }
    const scroll = el('div', undefined, 'network-structure-scroll');
    scroll.style.maxHeight = '24rem';
    scroll.style.overflowY = 'auto';
    scroll.append(chart);
    block.append(scroll);
    root.append(block);
  }
  return root;
}

export function localObservationPreview(
  features,
  template,
  spec = {},
  sections = {},
) {
  if (template?.gep_scene) return aggregateScenePanel(features, template);
  const root = section('Edited local observation · schematic');
  root.children[0].className = 'visually-hidden';
  const observation = observationView(features, template);
  if (!observation) {
    root.append(
      el(
        'p',
        'Observation layout is unavailable or the edited values cannot be decoded. Inputs remain editable.',
        'muted',
      ),
    );
    return root;
  }
  const chart = radar(observation, 1, spec.body?.field_of_view_degrees ?? 360);
  chart.setAttribute(
    'aria-label',
    'Edited local observation radar. Hypothetical inputs; north is up.',
  );
  const legend = el('div', undefined, 'local-target-legend');
  for (const [category, name] of [
    ['food', '■ Food'],
    ['prey', observation.relationshipBased ? '● Edible animals' : '● Prey'],
    ['predator', observation.relationshipBased ? '▲ Threats' : '▲ Predator'],
    ['mate', '○ Mate'],
  ]) {
    const item = el('span', name);
    item.style.color = TARGET_COLORS[category];
    legend.append(item);
  }
  const gauges = el('div', undefined, 'local-body-gauges');
  gauges.append(
    gauge('Energy', observation.energy),
    gauge('Health', observation.health),
  );
  const blocks = el('div', undefined, 'local-blocks');
  observation.blocked.forEach((value, i) => {
    const name = ['Front', 'Right', 'Back', 'Left'][i];
    const item = el(
      'span',
      `${name}: ${value ? 'blocked' : 'open'}`,
      value ? 'blocked' : 'open',
    );
    blocks.append(item);
  });
  root.append(chart, legend, gauges, blocks);
  if (observation.group?.length) root.append(groupSenses(observation));
  if (observation.compactScents?.length) {
    const senses = el('div', undefined, 'local-senses');
    senses.append(compactSenses(observation));
    root.append(senses);
  }
  if (observation.tracking?.steps || observation.tracking?.scent?.length) {
    const memory = el('details', undefined, 'local-cue-details');
    memory.open = Boolean(sections.memory);
    memory.ontoggle = () => {
      sections.memory = memory.open;
    };
    memory.append(
      el('summary', 'Movement memory & scent details'),
      trackingPanel(observation.tracking),
    );
    root.append(memory);
  }
  if (observation.terrain || observation.mating || observation.opportunities) {
    const details = el('details', undefined, 'local-cue-details');
    details.open = Boolean(sections.terrain);
    details.ontoggle = () => {
      sections.terrain = details.open;
    };
    details.append(el('summary', 'Terrain, readiness & opportunity cues'));
    if (observation.terrain) {
      const t = observation.terrain;
      details.append(
        el(
          'p',
          `Local terrain inputs · depth ${t.depth.toFixed(3)} · elevation ${t.elevation.toFixed(3)} · flow (${t.flow.map((v) => v.toFixed(3)).join(', ')})`,
        ),
      );
      for (const [i, neighbor] of t.neighbors.entries())
        details.append(
          el(
            'p',
            `${['Front', 'Right', 'Back', 'Left'][i]} cue · water ${neighbor.depth.toFixed(3)} · climb ${neighbor.climb.toFixed(3)}`,
          ),
        );
    }
    if (observation.mating)
      details.append(
        el(
          'p',
          `Mating inputs · self ${observation.mating.ready ? 'ready' : 'not ready'} · mate ${observation.mating.present ? 'present' : 'absent'} · mate ${observation.mating.mateReady ? 'ready' : 'not ready'}`,
        ),
      );
    if (observation.opportunities)
      details.append(
        el(
          'p',
          'Opportunity inputs · ' +
            Object.entries(observation.opportunities)
              .map(([action, value]) => `${action}: ${value ? 'yes' : 'no'}`)
              .join(' · ') +
            '. Recorded action masks remain fixed.',
        ),
      );
    root.append(details);
  }
  return root;
}

export function inspectorGraphs({
  consequenceSchedule = 'continuous',
  collectiveAverages = null,
  diagnostic,
  template,
  spec,
  hasWater,
  samples = [],
  sections = {},
  rank = DEFAULT_NETWORK_RANK,
}) {
  const root = el('div', undefined, 'inspector-graphs'),
    observation = observationView(diagnostic.features, template);
  const inputs = section('Sampled observation');
  if (template?.gep_scene) {
    inputs.append(aggregateScenePanel(diagnostic.features, template));
  } else if (observation) {
    const routing = observationRouting(diagnostic, template);
    const inputCount = routing.late
      ? `${routing.recorded} recorded values · ${routing.main} main-network inputs · ${routing.evidence} late evidence`
      : `${observation.inputs} inputs`;
    const base = spec.body?.vision_radius ?? 1,
      bonus = hasWater ? (spec.body?.water_vision_bonus ?? 0) : 0;
    inputs.append(
      el(
        'p',
        `Step ${diagnostic.tick} · v${observation.version} · k=${observation.k} · ${inputCount}${observation.version >= 5 ? ' · forward/right inputs; diagrams face north' : ''}`,
        'muted inspector-note',
      ),
    );
    inputs.append(
      radar(
        observation,
        base / (base + bonus),
        spec.body?.field_of_view_degrees ?? 360,
        spec.habitat?.mode === 'aquatic' &&
          spec.habitat.vision &&
          observation.terrain &&
          observation.terrain.depth === 0
          ? Math.min(
              1,
              (spec.habitat.vision.stranded_radius ?? 2) / (base + bonus),
            )
          : 1,
      ),
    );
    const legend = el('div', undefined, 'observation-legend');
    for (const [category, title] of [
      ['food', '■ Food'],
      ['prey', observation.relationshipBased ? '● Edible animals' : '● Prey'],
      ['predator', observation.relationshipBased ? '▲ Threats' : '▲ Predators'],
      ...(observation.mating ? [['mate', '○ Mate']] : []),
    ]) {
      const count = observation.targets.filter(
          (t) => t.category === category,
        ).length,
        n = el(
          'span',
          `${title} ${count}/${category === 'mate' ? 1 : observation.k}`,
        );
      n.style.color = TARGET_COLORS[category];
      legend.append(n);
    }
    inputs.append(legend);
    if (bonus)
      inputs.append(
        el(
          'p',
          'Dashed ring = base range; board shading includes water and wall limits.',
          'muted inspector-note',
        ),
      );
    if (observation.version === 6)
      inputs.append(
        el(
          'p',
          'V6 semantic memberships · diagrams reconstruct category-derived positions. Out-of-band values saturate.',
          'muted inspector-note',
        ),
      );
    inputs.append(inputDetails(observation, sections));
  } else
    inputs.append(
      el(
        'p',
        'Observation layout is missing or unsupported. Raw inputs remain available below.',
        'muted',
      ),
    );
  const collective = observation?.social
    ? collectivePanel(
        observation.social,
        spec,
        diagnostic.tick,
        consequenceSchedule,
        collectiveAverages,
      )
    : null;
  root.collective = collective;
  const latePanel = lateConsequenceView({
    late: diagnostic.late_consequence,
    actions: Object.keys(
      diagnostic.action_probabilities ?? diagnostic.action_values ?? {},
    ),
    policy: diagnostic.action_probabilities != null,
    mask: diagnostic.action_mask,
    evidence: observation?.social,
    state: sections,
  });
  root.append(
    inputs,
    ...(observation?.tracking ? [trackingPanel(observation.tracking)] : []),
    ...(collective ? [collective] : []),
    ...(observation?.group?.length ? [groupSenses(observation)] : []),
    ...(observation?.compactScents?.length ? [compactSenses(observation)] : []),
    latePanel ?? predictions(diagnostic),
    activationPanel(diagnostic, template, { rank, sections }),
    historyGraph(samples, Boolean(diagnostic.action_probabilities), sections),
  );
  return root;
}
