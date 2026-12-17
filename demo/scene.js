// Match the PIC/FLIP dam break. The grid rounds each axis up to whole cells.
export function damBreak(density) {
  const cellSize = 2 / Math.cbrt(density)
  const spacing = 1 / Math.cbrt(4 * density)
  return {
    origin: [-0.8, -0.5, -0.5],
    size: [1.6, 1, 1].map(length => Math.ceil(length / cellSize)),
    cellSize,
    cacheBins: true,
    particleVolume: spacing ** 3,
    particles: {
      min: [-0.6, -0.4, -0.4],
      max: [0, 0.4, 0.4],
      spacing
    }
  }
}

