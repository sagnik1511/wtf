import { buildCompactLayout } from './compact-observations.mjs';
import { OPPORTUNITY_NAMES } from './observation-v5.mjs';
import { socialLabels } from './social.mjs';
import { trackingLabels } from './tracking.mjs';
import { buildSoftLayout } from './soft-observations.mjs';
export function rawInputLabels(template = {}, length) {
  template ??= {};
  const names = [
    'Energy',
    'Health',
    'Heading x',
    'Heading y',
    'Blocked front',
    'Blocked right',
    'Blocked back',
    'Blocked left',
  ];
  for (const category of ['Food', 'Prey', 'Predator'])
    for (let i = 1; i <= (template.observation_top_k ?? 1); i++)
      for (const part of ['dx', 'dy', 'distance', 'present'])
        names.push(`${category} ${i} ${part}`);
  if ((template.observation_version ?? 1) >= 2) {
    names.push('Water depth', 'Flow x', 'Flow y', 'Elevation');
    for (const side of ['Front', 'Right', 'Back', 'Left'])
      names.push(`${side} water`, `${side} climb`);
  }
  if ((template.observation_version ?? 1) >= 3)
    names.push(
      'Sex',
      'Maturity',
      'Cooldown',
      'Self ready',
      'Mate dx',
      'Mate dy',
      'Mate distance',
      'Mate present',
      'Mate ready',
      'Pair opportunity',
    );
  if ((template.observation_version ?? 1) >= 4)
    names.push('Self consent', 'Mate consent', 'Consenting pair');
  if (template.observation_version === 5) {
    for (let i = 0; i < names.length; i++)
      names[i] = names[i]
        .replace(/ dx$/, ' forward')
        .replace(/ dy$/, ' right')
        .replace('Flow x', 'Flow forward')
        .replace('Flow y', 'Flow right');
    names.push(...OPPORTUNITY_NAMES);
  }
  names.push(...trackingLabels(template), ...socialLabels(template));
  return Array.from(
    { length: length ?? names.length },
    (_, i) => names[i] ?? `Input ${i}`,
  );
}
export function semanticLayout(template) {
  return buildSoftLayout(
    rawInputLabels({ ...template, observation_version: 5 }),
    template,
  );
}
export function compactLayout(template) {
  return buildCompactLayout(
    rawInputLabels({ ...template, observation_version: 5 }),
    template,
  );
}
export function inputLabels(template = {}, length = 20) {
  if (template?.gep_scene) {
    const names = gepSceneLayout(template)?.names ?? [];
    return Array.from({ length }, (_, i) => names[i] ?? `Input ${i}`);
  }
  if (template?.observation_version >= 7) {
    const names = compactLayout(template).names;
    return Array.from({ length }, (_, i) => names[i] ?? `Input ${i}`);
  }
  if (template?.observation_version !== 6)
    return rawInputLabels(template, length);
  const names = semanticLayout(template).names;
  return Array.from({ length }, (_, i) => names[i] ?? `Input ${i}`);
}

// Matches Python scene_names exactly. This is static metadata, never animal locations.
export function gepSceneLayout(template) {
  const scene = template?.gep_scene;
  if (!scene || typeof scene !== 'object' || Array.isArray(scene)) return null;
  const species = scene.species;
  const bands = scene.distance_bands ?? 2,
    directions = scene.movement_directions ?? 4;
  if (
    !Array.isArray(species) ||
    !species.length ||
    species.length > 4096 ||
    species.some((name) => typeof name !== 'string' || !name.length) ||
    new Set(species).size !== species.length ||
    !Number.isInteger(bands) ||
    bands < 1 ||
    bands > 4 ||
    ![4, 8].includes(directions)
  )
    return null;
  const scent = Object.hasOwn(template, 'scent_observation');
  const width =
    9 + 6 * directions + 18 + species.length * bands + (scent ? 4 : 0);
  if (width > 4096) return null;
  const names = [
    'Hunger',
    'Health',
    'Maturity',
    'Cooldown',
    'Self ready',
    'Water depth',
    'Flow forward',
    'Flow right',
    'Elevation',
  ];
  const sides =
    directions === 4
      ? ['front', 'right', 'back', 'left']
      : [
          'front',
          'front-right',
          'right',
          'back-right',
          'back',
          'back-left',
          'left',
          'front-left',
        ];
  for (const side of sides)
    for (const part of [
      'passable',
      'effort',
      'habitat danger',
      'peer blocker',
      'edible blocker',
      'threat blocker',
    ])
      names.push(`Move ${side} ${part}`);
  const movementEnd = names.length;
  for (const role of [
    'Food',
    'Edible animal',
    'Threat',
    'Peer',
    'Mate',
    'Competition',
  ])
    for (const part of ['forward', 'right', 'pressure'])
      names.push(`${role} role ${part}`);
  const rolesEnd = names.length;
  for (const name of species)
    for (let band = 1; band <= bands; band++)
      names.push(`Species ${name} band ${band} density`);
  const speciesEnd = names.length;
  if (scent)
    for (const part of [
      'direction forward',
      'direction right',
      'strength',
      'freshness',
    ])
      names.push(`Scent ${part}`);
  const groups = [
    { title: 'Body and needs', start: 0, end: 2 },
    { title: 'Maturity and readiness', start: 2, end: 5 },
    { title: 'Local geography', start: 5, end: 9 },
    { title: 'Movement affordances', start: 9, end: movementEnd },
    { title: 'Role pressure and bearing', start: movementEnd, end: rolesEnd },
    {
      title: 'Species abundance by distance band',
      start: rolesEnd,
      end: speciesEnd,
    },
    ...(scent
      ? [{ title: 'Scent', start: speciesEnd, end: names.length }]
      : []),
  ];
  return { names, groups, width, species: [...species], bands, directions };
}
