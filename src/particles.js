// Four vec4s per equal-mass marker. Each component stores [gradient, value].
// This is also the public storage/vertex buffer layout, in native float32.
export const PARTICLE_STRIDE = 16
const zero = [0, 0, 0]
const noGradient = [zero, zero, zero]

function isFloat(value) {
  return Number.isFinite(value) && Number.isFinite(Math.fround(value))
}

export function checkVector(v, label) {
  if (v?.length !== 3 || !isFloat(v[0]) || !isFloat(v[1]) || !isFloat(v[2])) {
    throw new TypeError(`${label} must contain three finite numbers`)
  }
}

function checkMotion(velocity, affine, radius) {
  checkVector(velocity, 'velocity')
  if (affine?.length !== 3) throw new TypeError('affine must have three rows')
  for (const row of affine) checkVector(row, 'affine row')
  if (!isFloat(radius) || radius < 0) throw new RangeError('radius must be nonnegative')
}

export function writeMotion(data, i, velocity, rows, radius) {
  data[i + 3] = radius
  for (let axis = 0; axis < 3; ++axis) {
    i += 4
    data[i] = rows[axis][0]
    data[i + 1] = rows[axis][1]
    data[i + 2] = rows[axis][2]
    data[i + 3] = velocity[axis]
  }
}

/** Pack arbitrary initial positions, velocities and 3×3 velocity gradients. */
export function packParticles(markers) {
  const data = new Float32Array(markers.length * PARTICLE_STRIDE)
  for (let n = 0; n < markers.length; ++n) {
    const { position, velocity = zero, affine = noGradient, radius = 0 } = markers[n]
    checkVector(position, 'position')
    checkMotion(velocity, affine, radius)
    const i = n * PARTICLE_STRIDE
    data.set(position, i)
    writeMotion(data, i, velocity, affine, radius)
  }
  return data
}

export function boxLayout({ min, max, spacing, velocity = zero, affine = noGradient, radius = spacing / 2 }) {
  checkVector(min, 'min')
  checkVector(max, 'max')
  if (!isFloat(spacing) || Math.fround(spacing) <= 0) throw new RangeError('spacing must be positive')
  checkMotion(velocity, affine, radius)
  const [nx, ny, nz] = [0, 1, 2].map(axis => Math.ceil((max[axis] - min[axis]) / spacing))
  if (Math.min(nx, ny, nz) < 1) throw new RangeError('max must exceed min on every axis')
  return { shape: [nx, ny, nz], count: nx * ny * nz, min, spacing, velocity, affine, radius }
}

/** Size a lattice without materializing its particle records. */
export function boxParticleCount(options) {
  return boxLayout(options).count
}

/** Seed the half-open box [min, max) on a regular lattice, starting at min. */
export function boxParticles(options) {
  const { shape: [nx, ny, nz], count, min, spacing, velocity, affine, radius } = boxLayout(options)
  const data = new Float32Array(count * PARTICLE_STRIDE)
  let i = 0
  for (let z = 0; z < nz; ++z) {
    for (let y = 0; y < ny; ++y) {
      for (let x = 0; x < nx; ++x) {
        data[i] = min[0] + x * spacing
        data[i + 1] = min[1] + y * spacing
        data[i + 2] = min[2] + z * spacing
        writeMotion(data, i, velocity, affine, radius)
        i += PARTICLE_STRIDE
      }
    }
  }
  return data
}

export function concatParticles(...sets) {
  const result = new Float32Array(sets.reduce((n, s) => n + s.length, 0))
  let offset = 0
  for (const set of sets) {
    if (!(set instanceof Float32Array) || set.length % PARTICLE_STRIDE) throw new TypeError('Invalid particle data')
    result.set(set, offset)
    offset += set.length
  }
  return result
}

