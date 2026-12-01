import { KILL_HOLD_FRAMES } from './kill-highlights.mjs';
const DIRECTIONS = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];

// Deaths are logged after bodies are removed. Previous positions plus recorded
// successful movement recover their final locations without simulating a step.
export function recentNaturalDeaths(
  frames,
  chunkStart,
  localIndex,
  carried = [],
  previousAgents = [],
  previousTick = null,
) {
  const currentIndex = chunkStart + localIndex,
    markers = [...carried];
  for (
    let i = Math.max(0, localIndex - KILL_HOLD_FRAMES + 1);
    i <= localIndex;
    i++
  ) {
    const frame = frames[i],
      events = frame.events ?? [];
    const killed = new Set(
      events.filter((e) => e.kind === 'kill').map((e) => e.target),
    );
    for (const event of events) {
      if (
        event.kind !== 'died' ||
        event.cause === 'predation' ||
        killed.has(event.actor)
      )
        continue;
      const current = frame.animals.find((a) => a.id === event.actor);
      const previous = (i > 0 ? frames[i - 1].animals : previousAgents).find(
        (a) => a.id === event.actor,
      );
      const animal = current ?? previous;
      const precedingTick = i > 0 ? frames[i - 1].tick : previousTick;
      const adjacent = precedingTick === frame.tick - 1;
      let position = current
        ? [current.x, current.y]
        : previous && adjacent
          ? [previous.x, previous.y]
          : null;
      if (
        !current &&
        previous &&
        adjacent &&
        events.some((e) => e.kind === 'moved' && e.actor === event.actor)
      ) {
        const [dx, dy] = DIRECTIONS[previous.heading];
        position = [previous.x + dx, previous.y + dy];
      }
      if (
        Array.isArray(event.position) &&
        event.position.length === 2 &&
        event.position.every(Number.isFinite)
      )
        position = event.position;
      markers.push({
        actor: event.actor,
        species: animal?.species,
        cause: event.cause || 'natural',
        tick: frame.tick,
        frame_index: chunkStart + i,
        position,
      });
    }
  }
  const unique = new Map();
  for (const marker of markers) {
    const age = currentIndex - marker.frame_index;
    if (age >= 0 && age < KILL_HOLD_FRAMES)
      unique.set(`${marker.frame_index}:${marker.actor}`, { ...marker, age });
  }
  return [...unique.values()].slice(-32);
}

const DEATH_LABELS = {
  starvation: ['STARVED', 'STARVATION DEATH'],
  competition: ['COMPETITION', 'COMPETITION DEATH'],
  drowning: ['DROWNED', 'DROWNING DEATH'],
  stranding: ['STRANDED', 'STRANDING DEATH'],
  aging: ['AGED', 'AGING DEATH'],
};
export function deathLabel(cause) {
  return DEATH_LABELS[cause]?.[0] ?? 'DIED';
}
export function deathTitle(cause) {
  return DEATH_LABELS[cause]?.[1] ?? 'NATURAL DEATH';
}

// Canvas labels never participate in DOM sizing or change the board dimensions.
export function drawEventBadge(ctx, label, x, y, width, background, color) {
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  const badgeWidth = Math.min(width, ctx.measureText(label).width + 16);
  const labelX = Math.max(badgeWidth / 2, Math.min(width - badgeWidth / 2, x));
  ctx.fillStyle = background;
  ctx.fillRect(labelX - badgeWidth / 2, y - 16, badgeWidth, 21);
  ctx.fillStyle = color;
  ctx.fillText(label, labelX, y, Math.max(1, badgeWidth - 12));
}

// Only confirmed current-frame harm counts. Energy zero alone is not evidence.
export function starvationDamage(events = []) {
  const damage = new Map();
  for (const event of events ?? [])
    if (
      event.kind === 'damage_taken' &&
      event.cause === 'starvation' &&
      Number.isFinite(event.amount) &&
      event.amount > 0
    )
      damage.set(event.actor, (damage.get(event.actor) ?? 0) + event.amount);
  return damage;
}

export function drawStarvation(
  ctx,
  animals,
  damage,
  cw,
  ch,
  { light = false } = {},
) {
  if (!damage.size) return;
  ctx.save();
  const r = Math.max(4, Math.min(cw, ch) * 0.23);
  ctx.font = `bold ${Math.max(9, r * 1.7)}px system-ui`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const animal of animals ?? []) {
    if (!damage.has(animal.id)) continue;
    const x = Math.max(
      r,
      Math.min((ctx.canvas?.width ?? Infinity) - r, (animal.x + 0.8) * cw),
    );
    const y = Math.max(
      r,
      Math.min((ctx.canvas?.height ?? Infinity) - r, (animal.y + 0.2) * ch),
    );
    ctx.fillStyle = light ? '#fff3d6' : '#2b2316';
    ctx.strokeStyle = light ? '#846118' : '#f1c36b';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = light ? '#6b4805' : '#fff0cb';
    ctx.fillText('!', x, y);
  }
  ctx.restore();
}
