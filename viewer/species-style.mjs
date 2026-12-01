// Presentation only: species identifiers remain arbitrary configuration keys.
export function speciesStyles(species) {
  const roles = new Set();
  let extraIndex = 2;
  return new Map(
    Object.entries(species).map(([name, spec]) => {
      const index = roles.has(spec.diet)
        ? extraIndex++
        : spec.diet === 'prey'
          ? 1
          : 0;
      roles.add(spec.diet);
      const hue = (index * 137.508 + 25) % 360;
      const defaults =
        index === 0
          ? ['#7de2bd', '#60a5fa']
          : index === 1
            ? ['#ff9a77', '#f6d365']
            : [
                `hsl(${hue.toFixed(2)}, 72%, 72%)`,
                `hsl(${((hue + 45) % 360).toFixed(2)}, 76%, 60%)`,
              ];
      const female = spec.display?.color ?? defaults[0];
      const male = spec.display?.male_color ?? defaults[1];
      return [
        name,
        {
          name,
          female,
          male,
          color: female,
          symbol:
            spec.habitat?.mode === 'aquatic'
              ? '◆'
              : spec.habitat?.mode === 'flying'
                ? '⌃'
                : spec.diet === 'omnivore'
                  ? '⬢'
                  : spec.diet === 'prey'
                    ? '▲'
                    : '●',
          habitat: spec.habitat?.mode ?? 'land',
        },
      ];
    }),
  );
}

// Points face forward (up); null retains the legacy resource-eater circle.
export function animalPolygon(spec, radius) {
  const mode = spec.habitat?.mode ?? 'land';
  const points =
    mode === 'aquatic'
      ? [
          [0, -1.2],
          [0.65, 0],
          [0, 1.2],
          [-0.65, 0],
        ]
      : mode === 'flying'
        ? [
            [0, -1.2],
            [1.3, 0.8],
            [0, 0.25],
            [-1.3, 0.8],
          ]
        : spec.diet === 'omnivore'
          ? [
              [0, -1.15],
              [1, -0.5],
              [1, 0.5],
              [0, 1.15],
              [-1, 0.5],
              [-1, -0.5],
            ]
          : spec.diet === 'prey'
            ? [
                [0, -1.2],
                [1, 1],
                [-1, 1],
              ]
            : null;
  return points?.map(([x, y]) => [x * radius, y * radius]) ?? null;
}
