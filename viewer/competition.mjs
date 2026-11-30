// Bounded, replay-only highlights; no additional recording data or playback pause.
export const CONTEST_HOLD_FRAMES = 12;
export function contestLabel(cause) {
  return (
    {
      food: 'Food priority',
      blocked_path: 'Path contest',
      aggression: 'Aggression',
    }[cause] ?? 'Contest'
  );
}
export function recentContests(frames, chunkStart, localIndex, carried = []) {
  const markers = [...carried];
  for (
    let i = Math.max(0, localIndex - CONTEST_HOLD_FRAMES + 1);
    i <= localIndex;
    i++
  ) {
    const frame = frames[i];
    for (const event of frame.events ?? []) {
      if (event.kind !== 'contest_won') continue;
      const lost = frame.events.find(
        (e) =>
          e.kind === 'contest_lost' &&
          e.actor === event.target &&
          e.target === event.actor,
      );
      markers.push({
        ...event,
        loser_position: lost?.position,
        tick: frame.tick,
        frame_index: chunkStart + i,
      });
    }
  }
  const unique = new Map();
  for (const marker of markers) {
    const age = chunkStart + localIndex - marker.frame_index;
    if (age >= 0 && age < CONTEST_HOLD_FRAMES)
      unique.set(`${marker.frame_index}:${marker.actor}:${marker.target}`, {
        ...marker,
        age,
      });
  }
  return [...unique.values()].slice(-32);
}
export function drawContests(
  ctx,
  markers,
  cw,
  ch,
  dark,
  { reducedMotion = false } = {},
) {
  for (const marker of markers ?? []) {
    if (
      !Array.isArray(marker.position) ||
      !Array.isArray(marker.loser_position)
    )
      continue;
    const [x, y] = marker.position.map((v, i) => (v + 0.5) * (i ? ch : cw));
    const [tx, ty] = marker.loser_position.map(
      (v, i) => (v + 0.5) * (i ? ch : cw),
    );
    const phase = reducedMotion
      ? 0
      : Math.max(0, Math.min(1, (marker.age ?? 0) / CONTEST_HOLD_FRAMES));
    const cell = Math.min(cw, ch);
    ctx.save();
    ctx.globalAlpha = reducedMotion ? 1 : Math.max(0.25, 1 - phase);
    ctx.strokeStyle = dark ? '#ffd08a' : '#9a4100';
    ctx.lineWidth = Math.max(2, cell * 0.09);
    ctx.setLineDash([Math.max(2, cell * 0.15), Math.max(2, cell * 0.1)]);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(tx, ty);
    ctx.stroke();
    ctx.setLineDash([]);
    // Recorded positions remain fixed: only the outcome halos animate.
    ctx.beginPath();
    ctx.arc(x, y, cell * (0.48 + phase * 0.32), 0, Math.PI * 2);
    ctx.stroke();
    ctx.lineWidth = Math.max(1, cell * 0.045);
    ctx.beginPath();
    ctx.arc(x, y, cell * (0.64 + phase * 0.32), 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = dark ? '#ff8c9a' : '#ad2440';
    ctx.lineWidth = Math.max(2, cell * 0.08);
    ctx.setLineDash([Math.max(2, cell * 0.12), Math.max(2, cell * 0.16)]);
    ctx.beginPath();
    ctx.arc(tx, ty, cell * (0.62 - phase * 0.26), 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
}

// Scalar prefixes for one loaded chunk only; no retained frames or replay history.
export class ContestCounts {
  constructor() {
    this.reset();
  }
  reset() {
    this.request = (this.request ?? 0) + 1;
    this.start = null;
    this.revision = null;
    this.frameIndex = -1;
    this.value = { competitions: 0, gaps: 0, tick: null };
    this.prefix = [];
  }
  async move(frames, start, index, loadPrefix, revision = 0) {
    const token = ++this.request;
    let prefix = this.prefix;
    if (start !== this.start || revision !== this.revision) {
      const base =
        start === this.start
          ? this.prefix[0]
          : start === this.frameIndex + 1
            ? this.value
            : start === 0
              ? { competitions: 0, gaps: 0, tick: null }
              : await loadPrefix(start - 1);
      if (token !== this.request) return false;
      if (base.frame_index !== undefined && base.frame_index !== start - 1)
        throw new Error('Invalid event count prefix frame');
      if (
        !Number.isSafeInteger(base.competitions) ||
        base.competitions < 0 ||
        !Number.isSafeInteger(base.gaps) ||
        base.gaps < 0 ||
        (base.tick !== null && !Number.isSafeInteger(base.tick))
      )
        throw new Error('Invalid event count prefix');
      prefix = [base];
    }
    const local = index - start;
    if (!frames[local]) throw new Error('Recorded event frame unavailable');
    for (let i = prefix.length - 1; i <= local; i++) {
      const prior = prefix[i],
        frame = frames[i];
      const competitions =
        prior.competitions +
        (frame.events ?? []).filter((e) => e.kind === 'contest_won').length;
      const gaps =
        prior.gaps + Math.max(0, frame.tick - (prior.tick ?? -1) - 1);
      prefix.push({ competitions, gaps, tick: frame.tick });
    }
    this.prefix = prefix;
    this.start = start;
    this.revision = revision;
    this.value = prefix[local + 1];
    this.frameIndex = index;
    return true;
  }
}
