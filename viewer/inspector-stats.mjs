import { decodeCompact } from './compact-observations.mjs';
import { semanticLayout, compactLayout } from './input-layout.mjs';
import { decodeSoft, semanticPreview } from './soft-observations.mjs';
import { BASE_WIDTHS, worldVector } from './observation-v5.mjs';
import { socialWidth, socialView } from './social.mjs';
import { trackingLayout, trackingView } from './tracking.mjs';
import { visualColor } from './theme.mjs';
import { circadianBody } from './day-night.mjs';
// Read recorded inputs only. No inference, model weights or simulation updates.
const WIDTHS = BASE_WIDTHS;
export const TARGET_COLORS = {
  food: visualColor('#a2c76b'),
  prey: visualColor('#7de2bd'),
  predator: visualColor('#ff9a77'),
  mate: visualColor('#c6a5ff'),
};
export const ACTION_COLORS = [
  visualColor('#8ac8ff'),
  visualColor('#c6a5ff'),
  visualColor('#ffbd75'),
  visualColor('#a1c8b0'),
  visualColor('#7de2bd'),
  visualColor('#ff9aab'),
  visualColor('#e1d17c'),
  visualColor('#79d6df'),
];

export function observationView(features, template) {
  // Aggregate scene values are not legacy target coordinates, even at equal widths.
  if (template?.gep_scene) return null;
  if (!Array.isArray(features) || !features.every(Number.isFinite)) return null;
  if (template?.observation_version >= 7) {
    try {
      const decoded = decodeCompact(
        features,
        compactLayout(template),
        template,
      );
      const view = observationView(decoded.features, {
        ...template,
        observation_version: 5,
      });
      if (!view) return null;
      if (view.tracking) {
        view.tracking.scent = [];
        view.tracking.summary = true;
      }
      return {
        ...view,
        version: template.observation_version,
        relationshipBased: template.observation_version >= 8,
        habitat: decoded.habitat,
        group: decoded.group,
        inputs: features.length,
        compactScents: decoded.scents,
        motionSummary: decoded.tracks,
      };
    } catch {
      return null;
    }
  }
  if (template?.observation_version === 6) {
    try {
      const layout = semanticLayout(template);
      if (
        features.length !== layout.width ||
        features.some((v) => Math.abs(v) > 1 + 1e-8)
      )
        return null;
      const view = observationView(decodeSoft(features, layout), {
        ...template,
        observation_version: 5,
      });
      return view
        ? {
            ...view,
            version: 6,
            inputs: features.length,
            semantic: semanticPreview(features, layout),
          }
        : null;
    } catch {
      return null;
    }
  }
  const version = template
    ? (template.observation_version ?? 1)
    : { 20: 1, 32: 2, 42: 3, 45: 4, 48: 5 }[features.length];
  const k = template?.observation_top_k ?? 1;
  const tracking = trackingLayout(template ?? {});
  const extra = socialWidth(template ?? {});
  if (
    !WIDTHS[version] ||
    !Number.isInteger(k) ||
    k < 1 ||
    k > 16 ||
    !tracking ||
    extra === null ||
    features.length !== WIDTHS[version] + 12 * (k - 1) + tracking.width + extra
  )
    return null;
  let offset = 8;
  const targets = [];
  for (const category of ['food', 'prey', 'predator'])
    for (let slot = 1; slot <= k; slot++) {
      let [dx, dy, distance, present] = features.slice(offset, offset + 4);
      offset += 4;
      if (version === 5) [dx, dy] = worldVector(dx, dy, features.slice(2, 4));
      if (present > 0) targets.push({ category, slot, dx, dy, distance });
    }
  const result = {
    version,
    k,
    inputs: features.length,
    energy: features[0],
    health: features[1],
    heading: features.slice(2, 4),
    blocked: features.slice(4, 8),
    targets,
  };
  if (version >= 2) {
    result.terrain = {
      depth: features[offset] * 10,
      flow: features.slice(offset + 1, offset + 3).map((v) => v * 4),
      elevation: features[offset + 3] * 100,
      neighbors: Array.from({ length: 4 }, (_, i) => ({
        depth: features[offset + 4 + 2 * i] * 10,
        climb: features[offset + 5 + 2 * i] * 100,
      })),
    };
    if (version === 5)
      result.terrain.flow = worldVector(...result.terrain.flow, result.heading);
    offset += 12;
  }
  if (version >= 3) {
    let [
      sex,
      maturity,
      cooldown,
      ready,
      dx,
      dy,
      distance,
      present,
      mateReady,
      pair,
    ] = features.slice(offset);
    result.mating = {
      sex: sex === 1 ? 'male' : sex === -1 ? 'female' : 'unknown',
      maturity,
      cooldown,
      ready,
      mateReady,
      pair,
      present,
    };
    if (version === 5) [dx, dy] = worldVector(dx, dy, result.heading);
    if (present > 0)
      targets.push({ category: 'mate', slot: 1, dx, dy, distance });
    if (version >= 4) {
      const [selfIntent, mateIntent, consentingPair] = features.slice(
        offset + 10,
      );
      Object.assign(result.mating, { selfIntent, mateIntent, consentingPair });
    }
  }
  if (version === 5) {
    const start = WIDTHS[4] + 12 * (k - 1);
    result.opportunities = Object.fromEntries(
      ['attack', 'eat', 'swim'].map((name, i) => [name, features[start + i]]),
    );
  }
  result.social = socialView(
    features,
    template ?? {},
    WIDTHS[version] + 12 * (k - 1) + tracking.width,
  );
  if (tracking.width)
    result.tracking = trackingView(
      features,
      template,
      WIDTHS[version] + 12 * (k - 1),
    );
  return result;
}

export function predictionView(diagnostic) {
  const policy = Boolean(diagnostic?.action_probabilities);
  const raw = policy
    ? diagnostic.action_probabilities
    : diagnostic?.action_values;
  const actions = Object.entries(raw ?? {})
    .filter(([, v]) => Number.isFinite(v))
    .map(([action, value], i) => ({
      action,
      value,
      color: ACTION_COLORS[i % ACTION_COLORS.length],
      masked: diagnostic.action_mask?.[action] === false,
    }));
  if (!actions.length) return null;
  const min = policy ? 0 : Math.min(0, ...actions.map((a) => a.value));
  const max = policy ? 1 : Math.max(0, ...actions.map((a) => a.value));
  const span = max - min || 1,
    zero = (100 * (0 - min)) / span,
    best =
      diagnostic?.algorithm === 'gep'
        ? actions.reduce(
            (value, action) =>
              action.masked ? value : Math.max(value, action.value),
            -Infinity,
          )
        : Math.max(...actions.map((a) => a.value));
  return {
    policy,
    min,
    max,
    zero,
    actions: actions.map((a) => ({
      ...a,
      best: a.value === best && (diagnostic?.algorithm !== 'gep' || !a.masked),
      left: (100 * (Math.min(0, a.value) - min)) / span,
      width: (100 * Math.abs(a.value)) / span,
    })),
  };
}

function hasPredictions(diagnostic) {
  const scores = diagnostic.action_probabilities || diagnostic.action_values;
  return Object.values(scores ?? {}).some(Number.isFinite);
}

export function predictionSamples(frames, local, animalId, limit = 64) {
  const samples = [];
  for (
    let i = Math.min(local, frames.length - 1);
    i >= 0 && samples.length < limit;
    i--
  ) {
    const frame = frames[i],
      diagnostic = frame.diagnostics?.[String(animalId)];
    if (
      diagnostic &&
      diagnostic.tick === frame.tick &&
      hasPredictions(diagnostic)
    )
      samples.push({ tick: frame.tick, diagnostic });
  }
  return samples.reverse();
}

function ray(start, end, blocked, water) {
  let [x, y] = start;
  const [tx, ty] = end,
    dx = Math.abs(tx - x),
    dy = -Math.abs(ty - y),
    sx = x < tx ? 1 : -1,
    sy = y < ty ? 1 : -1;
  let error = dx + dy,
    wet = 0;
  while (x !== tx || y !== ty) {
    const e2 = 2 * error;
    if (e2 >= dy) {
      error += dy;
      x += sx;
    }
    if (e2 <= dx) {
      error += dx;
      y += sy;
    }
    if (blocked.has(`${x},${y}`)) return { visible: false, wet };
    if ((x !== tx || y !== ty) && water(x, y)) wet++;
  }
  return { visible: true, wet };
}

export function visibilityCells(
  state,
  animal,
  terrain,
  body = circadianBody(
    state.species[animal.species],
    state.day_night,
    state.tick,
  ),
) {
  const base = body?.vision_radius;
  if (!Number.isFinite(base) || base < 1) return [];
  const bonus = terrain?.hasWater ? (body.water_vision_bonus ?? 0) : 0;
  const blocked = new Set((state.obstacles ?? []).map(([x, y]) => `${x},${y}`));
  const wet = (x, y) =>
    Boolean(terrain?.cells.get(y * terrain.width + x)?.depth);
  const habitat = state.species[animal.species]?.habitat;
  const stranded =
    habitat?.mode === 'aquatic' && habitat.vision && !wet(animal.x, animal.y);
  const cap = stranded ? (habitat.vision.stranded_radius ?? 2) : Infinity;
  const max = Math.min(base + bonus, cap);
  const cells = [];
  for (
    let y = Math.max(0, animal.y - max);
    y <= Math.min(state.height - 1, animal.y + max);
    y++
  )
    for (
      let x = Math.max(0, animal.x - max);
      x <= Math.min(state.width - 1, animal.x + max);
      x++
    ) {
      const dx = x - animal.x,
        dy = y - animal.y;
      const squared = dx ** 2 + dy ** 2;
      if (squared > max * max) continue;
      if (
        habitat?.mode === 'aquatic' &&
        habitat.vision?.land_radius !== undefined &&
        !wet(x, y) &&
        squared > habitat.vision.land_radius ** 2
      )
        continue;
      if (
        habitat?.mode === 'aquatic' &&
        habitat.water_only_vision &&
        !wet(x, y)
      )
        continue;
      if ([150, 180, 210].includes(body.field_of_view_degrees)) {
        const [hx, hy] = [
          [0, -1],
          [1, 0],
          [0, 1],
          [-1, 0],
        ][animal.heading];
        const dot = dx * hx + dy * hy;
        const cosineSquared =
          body.field_of_view_degrees === 180 ? 0 : (2 - Math.sqrt(3)) / 4;
        const inField =
          body.field_of_view_degrees === 210
            ? dot >= 0 || dot * dot <= squared * cosineSquared
            : dot >= 0 &&
              (!cosineSquared || dot * dot >= squared * cosineSquared);
        if (!inField) continue;
      }
      const sight = ray([animal.x, animal.y], [x, y], blocked, wet),
        allowed = Math.min(base + Math.min(bonus, sight.wet), cap);
      if (sight.visible && squared <= allowed * allowed) cells.push([x, y]);
    }
  return cells;
}

export class ObservationOverlay {
  draw(
    ctx,
    state,
    animal,
    terrain,
    cw,
    ch,
    light = false,
    body = animal
      ? circadianBody(
          state.species[animal.species],
          state.day_night,
          state.tick,
        )
      : null,
  ) {
    if (!animal) return;
    const key = [
      animal.id,
      animal.x,
      animal.y,
      body?.vision_radius,
      body?.water_vision_bonus,
      body?.field_of_view_degrees ?? 360,
      state.species[animal.species]?.habitat?.mode,
      state.species[animal.species]?.habitat?.water_only_vision,
      state.species[animal.species]?.habitat?.vision?.land_radius,
      state.species[animal.species]?.habitat?.vision?.stranded_radius,
      state.species[animal.species]?.habitat?.vision?.stranded_animal_limit,
      [150, 180, 210].includes(body?.field_of_view_degrees)
        ? animal.heading
        : null,
      state.width,
      state.height,
      state.obstacles,
      terrain,
    ];
    if (!this.key || key.some((v, i) => v !== this.key[i])) {
      this.cells = visibilityCells(state, animal, terrain, body);
      this.key = key;
    }
    ctx.fillStyle = light ? '#2d78b82e' : '#8ac8ff22';
    for (const [x, y] of this.cells)
      ctx.fillRect(
        x * cw + 1,
        y * ch + 1,
        Math.max(1, cw - 2),
        Math.max(1, ch - 2),
      );
  }
  clear() {
    this.key = null;
    this.cells = null;
  }
}

// Retain only one selected agent's tiny score vectors, never frames/features.
export class PredictionHistory {
  update(key, samples, tick) {
    if (key !== this.key) {
      this.clear();
      this.key = key;
    }
    const points = new Map(
      (this.samples ?? [])
        .filter((p) => p.tick <= tick)
        .map((p) => [p.tick, p]),
    );
    for (const sample of samples) {
      if (sample.tick > tick) continue;
      const d = sample.diagnostic,
        policy = Boolean(d.action_probabilities);
      const diagnostic = policy
        ? { action_probabilities: { ...d.action_probabilities } }
        : { action_values: { ...d.action_values } };
      points.set(sample.tick, { tick: sample.tick, diagnostic });
    }
    this.samples = [...points.values()]
      .sort((a, b) => a.tick - b.tick)
      .slice(-64);
    return this.samples;
  }
  clear() {
    this.samples = [];
    this.key = null;
  }
}

// Read-only derived potential damage for the selected animal; no replay fields.
export function ageCombat(animal, species, seed) {
  const aging = species?.aging;
  const rules = aging?.combat;
  if (!aging?.enabled || !rules || !animal) return null;
  if (
    !Number.isSafeInteger(animal.id) ||
    animal.id < 0 ||
    !Number.isSafeInteger(animal.age) ||
    animal.age < 0 ||
    !(
      Number.isSafeInteger(seed) ||
      (typeof seed === 'string' && /^-?\d+$/.test(seed))
    )
  )
    return null;
  const center = aging.onset_age_steps;
  const deviation = Math.floor(
    (center * aging.onset_deviation_pct) / 100 + 0.5,
  );
  let onset = center;
  if (deviation) {
    const u64 = (value) => BigInt.asUintN(64, value);
    let value = u64(
      u64(BigInt(seed)) ^ ((BigInt(animal.id) + 1n) * 0x9e3779b97f4a7c15n),
    );
    value = u64((value ^ (value >> 30n)) * 0xbf58476d1ce4e5b9n);
    value = u64((value ^ (value >> 27n)) * 0x94d049bb133111ebn);
    value ^= value >> 31n;
    const lower = Math.max(1, center - deviation);
    onset = lower + Number(value % BigInt(center + deviation - lower + 1));
  }
  const birth = rules.birth_damage_multiplier ?? 0.25;
  const growth =
    birth + (1 - birth) * Math.min(1, animal.age / rules.maturity_age_steps);
  const decline = Math.max(
    rules.minimum_damage_multiplier ?? 0.25,
    1 -
      (rules.senescent_decline_per_step ?? 0.001) *
        Math.max(0, animal.age - onset),
  );
  const multiplier = growth * decline;
  return {
    multiplier,
    attack:
      species.body.attack_damage === undefined
        ? null
        : species.body.attack_damage * multiplier,
    competition: species.competition?.enabled
      ? (species.competition.damage ?? 5) * multiplier
      : null,
  };
}
