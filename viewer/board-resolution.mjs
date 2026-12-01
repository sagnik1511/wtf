const LIMITS = {
  auto: [3840, 2160],
  '1080p': [1920, 1080],
  '4k': [3840, 2160],
};

// These are bounding boxes, not forced aspect ratios. Auto follows screen
// density up to 4K; explicit modes also supersample smaller display surfaces.
export function boardResolution(mode, width, height, density = 1) {
  const limits = LIMITS[mode] ?? LIMITS.auto;
  width = Number.isFinite(width) && width > 0 ? width : 1;
  height = Number.isFinite(height) && height > 0 ? height : 1;
  density = Number.isFinite(density) && density > 0 ? density : 1;
  const maximum = Math.min(limits[0] / width, limits[1] / height);
  const scale =
    mode === '1080p' || mode === '4k' ? maximum : Math.min(density, maximum);
  return {
    width: Math.max(1, Math.min(limits[0], Math.round(width * scale))),
    height: Math.max(1, Math.min(limits[1], Math.round(height * scale))),
  };
}

export function sizeBoardCanvas(canvas, mode, width, height, density = 1) {
  const pixels = boardResolution(mode, width, height, density);
  // Setting either dimension clears the canvas and reallocates its bitmap.
  // Leave both untouched during ordinary playback when the target is unchanged.
  const widthChanged = canvas.width !== pixels.width,
    heightChanged = canvas.height !== pixels.height;
  // Both setters reset the bitmap. Choose the smaller mixed-size surface
  // first, rather than temporarily combining the widest and tallest sizes.
  if (
    widthChanged &&
    heightChanged &&
    canvas.width * pixels.height < pixels.width * canvas.height
  ) {
    canvas.height = pixels.height;
    canvas.width = pixels.width;
  } else {
    if (widthChanged) canvas.width = pixels.width;
    if (heightChanged) canvas.height = pixels.height;
  }
}
