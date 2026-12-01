// Portable documentation layout, not an interactive page or experiment result.
// Local-view SVGs and score/delta formatting come from the actual viewer.
export function playgroundIllustration({
  sheet,
  box,
  text,
  lines,
  component,
  walk,
  assert,
  compactLayout,
  localObservationPreview,
  outputComparison,
  controlSpec,
  darkSymbol,
  lightSymbol,
}) {
  const actions = [
    'rest',
    'eat',
    'move_forward',
    'move_backward',
    'reproduce',
    'swim',
  ];
  const template = {
    observation_version: 7,
    observation_top_k: 1,
    observation_actions: actions,
    scent_observation: { mode: 'blended', radius: 2 },
    consequence_observation: true,
    consequence_scope: 'species_action',
    late_consequence: {},
  };
  const layout = compactLayout(template),
    initial = Array(layout.width).fill(0);
  const put = (name, value) => {
    const index = layout.names.indexOf(name);
    assert(index >= 0, `Missing illustrated input: ${name}`);
    initial[index] = value;
  };
  for (const [name, value] of [
    ['Energy', 0.6],
    ['Health', 0.95],
    ['Heading x', 1],
    ['Blocked right', 1],
    ['Food 1 forward', 0.4],
    ['Food 1 right', 0.2],
    ['Food 1 present', 1],
    ['Prey 1 forward', 0.25],
    ['Prey 1 right', -0.3],
    ['Prey 1 present', 1],
    ['Predator 1 forward', 0.75],
    ['Predator 1 right', 0.4],
    ['Predator 1 present', 1],
  ])
    put(name, value);
  initial.splice(layout.scentStart, 4, 0.6, 0.8, 0.65, 0.8);
  const draft = initial.slice();
  draft[layout.names.indexOf('Energy')] = 0.35;
  draft[layout.names.indexOf('Food 1 forward')] = 0.7;
  assert.equal(draft.filter((value, i) => value !== initial[i]).length, 2);
  assert.equal(controlSpec({ label: 'Energy', value: 0.35 }).type, 'range');
  assert.equal(
    controlSpec({ label: 'Blocked front', value: 0 }).type,
    'checkbox',
  );
  const preview = localObservationPreview(draft, template, {
    body: { field_of_view_degrees: 150 },
  });
  const charts = walk(preview).filter((node) => node.tagName === 'svg');
  const radar = charts.find((node) =>
    node.attributes['aria-label']?.startsWith('Edited local observation radar'),
  );
  const scent = charts.find(
    (node) =>
      node.attributes['aria-label'] === 'Scent bearing relative to the animal',
  );
  assert(radar && scent, 'Actual playground sensory components missing');
  const before = [0.36, 0.22, 0.14, 0.12, 0.1, 0.06];
  const after = [0.19, 0.14, 0.1, 0.31, 0.17, 0.09];
  for (const scores of [before, after])
    assert(Math.abs(scores.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  const report = (scores) => ({
    policy: true,
    outputs: actions.map((action, i) => ({
      action,
      score: scores[i],
      masked: false,
    })),
  });
  const comparison = outputComparison(report(before), report(after));
  const rows = comparison.children.filter(
    (node) => node.className === 'playground-output',
  );
  assert.equal(rows.length, actions.length);
  assert.equal(rows[0].children[1].textContent, '36.00% → 19.00%');
  assert.equal(rows[0].children[2].textContent, 'Δ -17.00 pp');
  const rect = (x, y, w, h, fill = '#0b131c', stroke = '#415569', radius = 5) =>
    `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${radius}" fill="${fill}" stroke="${stroke}"/>`;
  const rule = (x, y, w) => `<path d="M${x} ${y}h${w}" stroke="#415569"/>`;
  const label = (x, y, value, size = 14, color = '#a9bacc', anchor = 'start') =>
    text(x, y, value, size, color, anchor);
  const badge = (x, y, w, value, color = '#a9bacc') =>
    rect(x, y - 17, w, 24) + label(x + w / 2, y, value, 12, color, 'middle');
  const panel = (x, w, title, badgeText, badgeWidth, note) =>
    box(x, 248, w, 568) +
    text(x + 18, 279, title, 18, '#e6edf3', 'start', true) +
    badge(x + w - badgeWidth - 16, 277, badgeWidth, badgeText) +
    label(x + 18, 306, note, 12) +
    rule(x + 1, 319, w - 2);
  const slider = (y, name, value, changed = false) => {
    const x = 48,
      fieldX = 278;
    // These sample controls have [0,1] values; the actual editor retains [-1,1].
    // Position each thumb on its actual signed control range.
    const thumb = x + (200 * (value + 1)) / 2;
    return (
      label(x, y, name, 15, changed ? '#7de2bd' : '#e6edf3') +
      rect(x, y + 17, 200, 5, '#263341', '#263341', 2) +
      rect(x, y + 17, thumb - x, 5, '#7de2bd', '#7de2bd', 2) +
      `<circle cx="${thumb}" cy="${y + 19.5}" r="6" fill="#7de2bd"/>` +
      rect(fieldX, y + 4, 82, 29) +
      text(fieldX + 12, y + 24, value.toFixed(2), 14)
    );
  };
  const checkbox = (y, name, checked) =>
    label(48, y, name, 15, '#e6edf3') +
    rect(341, y - 14, 17, 17, checked ? '#7de2bd' : '#0b131c') +
    (checked
      ? `<path d="M344 ${y - 6}l4 4 7-9" fill="none" stroke="#10271d" stroke-width="2"/>`
      : '');
  const innerSymbol = (source) =>
    source
      .replace(/^<svg[^>]*>/, '')
      .replace(/<\/svg>\s*$/, '')
      .replace(/<(title|desc)[^>]*>[\s\S]*?<\/\1>/g, '');
  const symbol = (kind, source) =>
    `<g class="playground-sheet-${kind}" transform="translate(46 111) scale(.065) translate(-321 -132)">${innerSymbol(source)}</g>`;
  const theme = `<style>.playground-sheet-light{display:none}.playground-run-label text{fill:#10271d}@media(prefers-color-scheme:light){.playground-sheet-dark{display:none}.playground-sheet-light{display:inline}.playground-run-label text{fill:#fff}}</style>`;
  const inputPanel =
    panel(
      28,
      352,
      '01  Observation inputs',
      '2 modified',
      86,
      'Selected controls shown · originals on hover/focus',
    ) +
    text(48, 348, '▾ Body and movement', 15, '#e6edf3', 'start', true) +
    label(356, 348, '8', 12, '#a9bacc', 'end') +
    slider(380, 'Energy', draft[0], true) +
    slider(452, 'Health', draft[1]) +
    checkbox(522, 'Blocked front', false) +
    rule(48, 544, 312) +
    text(48, 575, '▾ Visible targets', 15, '#e6edf3', 'start', true) +
    label(356, 575, '9', 12, '#a9bacc', 'end') +
    slider(607, 'Food 1 forward', 0.7, true) +
    checkbox(679, 'Food 1 present', true) +
    rule(48, 700, 312) +
    text(48, 730, '▸ Scent', 15) +
    label(356, 730, '4', 12, '#a9bacc', 'end') +
    text(48, 770, '▸ General consequences', 15) +
    label(356, 770, '24', 12, '#a9bacc', 'end');
  const gauge = (x, y, w, name, value) =>
    label(x, y, `${name} ${Math.round(value * 100)}%`, 13) +
    rect(x, y + 8, w, 4, '#263341', '#263341', 2) +
    rect(x, y + 8, w * value, 4, '#8ac8ff', '#8ac8ff', 2);
  const localPanel =
    panel(
      396,
      360,
      '02  Local view',
      'Live draft',
      76,
      'Immediate input schematic · north is up',
    ) +
    component(radar, 416, 329, 320, 222) +
    label(416, 569, '■ Food    ● Prey    ▲ Predator    ○ Mate', 13) +
    gauge(416, 596, 145, 'Energy', draft[0]) +
    gauge(591, 596, 145, 'Health', draft[1]) +
    badge(416, 645, 70, 'F: open') +
    badge(497, 645, 76, 'R: blocked', '#ff9a77') +
    badge(584, 645, 70, 'B: open') +
    badge(665, 645, 70, 'L: open') +
    rule(416, 669, 320) +
    label(416, 691, 'Blended scent', 13) +
    component(scent, 416, 704, 96, 96) +
    gauge(532, 730, 204, 'Strength', 0.65) +
    gauge(532, 772, 204, 'Freshness', 0.8);
  const outputRows = rows
    .map((row, i) => {
      const y = 371 + i * 61,
        bars = row.children[3].children;
      assert.equal(bars.length, 2);
      return (
        text(
          792,
          y,
          row.children[0].textContent,
          14,
          '#e6edf3',
          'start',
          true,
        ) +
        label(1152, y, row.children[1].textContent, 14, '#e6edf3', 'end') +
        label(1152, y + 23, row.children[2].textContent, 12, '#a9bacc', 'end') +
        bars
          .map((bar, j) =>
            rect(
              792,
              y + 11 + j * 8,
              (200 * parseFloat(bar.style.width)) / 100,
              4,
              j ? '#7de2bd' : '#8ac8ff',
              j ? '#7de2bd' : '#8ac8ff',
              2,
            ),
          )
          .join('') +
        rule(792, y + 40, 360)
      );
    })
    .join('');
  const outputPanel =
    panel(
      772,
      400,
      '03  Predictions',
      'Updated',
      70,
      '● Original (blue)       ● Edited (green)       Δ change',
    ) +
    label(792, 343, 'Action probabilities', 13) +
    outputRows +
    label(792, 792, '▸ Main net & consequence breakdown', 14);
  return sheet(
    'Saved-brain playground · three-panel workspace',
    'UI illustration · actual local-view SVG and comparison formatting · authored example inputs and scores',
    920,
    theme +
      box(28, 96, 1144, 80) +
      symbol('dark', darkSymbol) +
      symbol('light', lightSymbol) +
      label(100, 120, 'WTF · EXPLAINABILITY', 11) +
      text(100, 145, 'Brain playground', 24, '#e6edf3', 'start', true) +
      label(
        100,
        165,
        `Illustrative PPO · example prey · fixed archived weights · ${layout.width} inputs`,
        12,
      ) +
      rect(1030, 119, 122, 31) +
      `<g class="playground-sheet-dark">${label(1091, 140, 'Light mode', 13, '#e6edf3', 'middle')}</g>` +
      `<g class="playground-sheet-light">${label(1091, 140, 'Dark mode', 13, '#e6edf3', 'middle')}</g>` +
      label(48, 195, 'Saved champion', 12) +
      rect(48, 202, 180, 29) +
      label(60, 222, 'lifespan                              ▾', 14, '#e6edf3') +
      label(250, 221, 'Prediction updated · 2 modified inputs', 14) +
      rect(915, 202, 100, 29) +
      label(965, 222, 'Reset inputs', 13, '#e6edf3', 'middle') +
      rect(1028, 202, 124, 29, '#7de2bd', '#7de2bd') +
      `<g class="playground-run-label">${text(1090, 222, 'Run prediction', 13, '#10271d', 'middle', true)}</g>` +
      inputPanel +
      localPanel +
      outputPanel +
      lines(
        28,
        853,
        [
          'Illustration only: selected controls and authored probabilities, not measured model behavior.',
          'Edits redraw the schematic immediately. Run prediction compares the same saved-brain revision.',
        ],
        16,
      ),
  );
}
