// Presentation-only camera in grid cells; one previous view, no replay history.
export const FOLLOW_ZOOM = 2;
export const FOLLOW_DEAD_ZONE = 0.4;

export function reuseCamera(previous, current) {
  return (
    !!previous &&
    previous.recording === current.recording &&
    previous.run === current.run &&
    previous.selected === current.selected &&
    Number.isInteger(current.frame) &&
    Number.isInteger(previous.frame) &&
    current.frame >= previous.frame &&
    current.frame <= previous.frame + 1
  );
}

export function agentCamera(
  width,
  height,
  animal,
  follow = false,
  previous = null,
) {
  const active =
    follow &&
    Number.isFinite(animal?.x) &&
    Number.isFinite(animal?.y) &&
    animal.x >= 0 &&
    animal.y >= 0 &&
    animal.x < width &&
    animal.y < height;
  const zoom = active ? FOLLOW_ZOOM : 1,
    viewWidth = width / zoom,
    viewHeight = height / zoom;
  let left = active ? animal.x + 0.5 - viewWidth / 2 : 0,
    top = active ? animal.y + 0.5 - viewHeight / 2 : 0;
  if (
    active &&
    previous?.zoom === zoom &&
    previous.width === viewWidth &&
    previous.height === viewHeight &&
    Number.isFinite(previous.left) &&
    Number.isFinite(previous.top)
  ) {
    const margin = (1 - FOLLOW_DEAD_ZONE) / 2;
    // Move only enough to return the animal to the nearest central-box boundary.
    left = Math.max(
      animal.x + 0.5 - viewWidth * (1 - margin),
      Math.min(previous.left, animal.x + 0.5 - viewWidth * margin),
    );
    top = Math.max(
      animal.y + 0.5 - viewHeight * (1 - margin),
      Math.min(previous.top, animal.y + 0.5 - viewHeight * margin),
    );
  }
  return {
    zoom,
    // Outside-map background keeps even an edge animal in the central box.
    left,
    top,
    width: viewWidth,
    height: viewHeight,
  };
}

export function cameraCell(clientX, clientY, rect, camera) {
  if (!camera) return null;
  const x = (clientX - rect.left) / rect.width,
    y = (clientY - rect.top) / rect.height;
  if (
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    x < 0 ||
    y < 0 ||
    x >= 1 ||
    y >= 1
  )
    return null;
  return {
    x: Math.floor(camera.left + x * camera.width),
    y: Math.floor(camera.top + y * camera.height),
  };
}

export function applyCamera(ctx, canvas, camera, worldWidth, worldHeight) {
  const sx = canvas.width / worldWidth,
    sy = canvas.height / worldHeight;
  ctx.setTransform(
    sx * camera.zoom,
    0,
    0,
    sy * camera.zoom,
    (-camera.left * canvas.width) / camera.width,
    (-camera.top * canvas.height) / camera.height,
  );
}
