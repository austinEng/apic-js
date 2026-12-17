// Scalar, double-precision checks independent of the GPU binning, packed
// corner sums and factored interpolation. Coordinates are in world units.
const axes = [0, 1, 2]
export const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

export function scatter(particles, face, axis, h) {
  let mass = 0
  let momentum = 0
  for (let i = 0; i < particles.length; i += 16) {
    const delta = axes.map(d => face[d] - particles[i+d])
    const weight = delta.reduce((w, dx) => w * Math.max(0, 1 - Math.abs(dx) / h), 1)
    const r = i + 4 * (axis + 1)
    momentum += weight * (particles[r+3] + dot(delta, particles.subarray(r, r+3)))
    mass += weight
  }
  return mass === 0 ? 0 : momentum / mass
}

export function sample(grid, sim, position, axis) {
  const q = axes.map(d => (position[d] - sim.origin[d]) / sim.cellSize - (axis === d ? 0 : 0.5))
  let value = 0
  const gradient = [0, 0, 0]
  for (let corner = 0; corner < 8; ++corner) {
    const face = q.map((v, d) => Math.floor(v) + ((corner >> d) & 1))
    const i = dot(face.map(v => v + 1), grid.stride)
    const velocity = grid.velocity[4*i + axis]
    const w = q.map((v, d) => 1 - Math.abs(v - face[d]))
    value += velocity * w[0] * w[1] * w[2]
    for (const d of axes) {
      const sign = (corner >> d) & 1 ? 1 : -1
      gradient[d] += velocity * sign * w[(d+1)%3] * w[(d+2)%3] / sim.cellSize
    }
  }
  return [...gradient, value]
}

export function divergence({ velocity, stride, fluid }, h) {
  let squareSum = 0, count = 0
  for (let i = 0; i < fluid.length; ++i) {
    if (!fluid[i]) continue
    let div = 0
    for (const a of axes) div += (velocity[4*(i+stride[a])+a] - velocity[4*i+a]) / h
    squareSum += div * div
    count++
  }
  return Math.sqrt(squareSum / count)
}

