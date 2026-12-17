import { checkVector, PARTICLE_STRIDE } from './particles.js'
import { prepareSeed, uploadSeed } from './seed.js'
import { createSolver, pressureDispatch } from './solver.js'

function integer(value, name, min = 1) {
  if (!Number.isSafeInteger(value) || value < min) throw new RangeError(`${name} must be an integer ≥ ${min}`)
}

function validateParticles(seed, { origin, max, count }) {
  if (seed.count !== count) throw new TypeError(`Expected ${count} packed particles`)
  const { data } = seed
  if (!data) {
    const { shape, min, spacing, radius } = seed
    for (let a = 0; a < 3; ++a) {
      const last = Math.fround(min[a] + (shape[a] - 1) * spacing)
      if (Math.fround(min[a]) < origin[a] || last > max[a]) throw new RangeError('Particle box outside the grid')
      if (2 * Math.fround(radius) > max[a] - origin[a]) throw new RangeError('Invalid particle radius')
    }
    return
  }
  for (let i = 0; i < data.length; i += PARTICLE_STRIDE) {
    for (let j = 0; j < PARTICLE_STRIDE; ++j) {
      if (!Number.isFinite(data[i + j])) throw new RangeError('Non-finite particle data')
    }
    const radius = data[i + 3]
    for (let a = 0; a < 3; ++a) {
      if (data[i+a] < origin[a] || data[i+a] > max[a]) throw new RangeError('Particle outside the grid')
      if (radius < 0 || 2 * radius > max[a] - origin[a]) throw new RangeError('Invalid particle radius')
    }
  }
}

function configuration(device, options, seed) {
  const { size, cellSize, origin = [0, 0, 0], gravity = [0, -9.81, 0],
    solverIterations = 100, particleVolume = 0, cacheBins = false } = options
  if (typeof cacheBins !== 'boolean') throw new TypeError('cacheBins must be a boolean')
  checkVector(size, 'size')
  checkVector(origin, 'origin')
  checkVector(gravity, 'gravity')
  for (const n of size) integer(n, 'grid dimension', 2)
  integer(solverIterations, 'solverIterations', 0)
  const h = Math.fround(cellSize)
  if (!Number.isFinite(cellSize) || !Number.isFinite(h) || h <= 0) {
    throw new RangeError('cellSize must be positive and representable in float32')
  }
  const volumeRatio = Math.fround(particleVolume / h ** 3)
  if (!Number.isFinite(particleVolume) || particleVolume < 0 || !Number.isFinite(volumeRatio) ||
      (particleVolume > 0 && volumeRatio === 0)) {
    throw new RangeError('particleVolume must be nonnegative and representable in grid units')
  }
  const { count } = seed
  integer(count, 'particle count')
  const [nx, ny, nz] = size
  const volume = (nx + 2) * (ny + 2) * (nz + 2)
  const stride = [1, nx + 2, (nx + 2) * (ny + 2)]
  const limit = device.limits.maxComputeWorkgroupsPerDimension
  if (Math.ceil(count / 256) > limit || Math.ceil(volume / 32) > limit ||
      pressureDispatch(size).some(n => n > limit)) {
    throw new RangeError('Grid or particle dispatch exceeds the device limit')
  }
  const min = Array.from(origin, Math.fround)
  const max = Array.from(size, (n, i) => Math.fround(min[i] + Math.fround(h * n)))
  if (max.some((v, a) => !Number.isFinite(v) || v <= min[a])) {
    throw new RangeError('Grid bounds exceed float32 precision')
  }
  const config = {
    size: Array.from(size), origin: min, cellSize: h, max,
    gravity: Array.from(gravity), count, volume, stride, solverIterations, volumeRatio, cacheBins
  }
  validateParticles(seed, config)
  return config
}

function uniforms(config) {
  const { size, count, origin, cellSize, gravity, stride, volume } = config
  const data = new Float32Array(20)
  const ints = new Uint32Array(data.buffer)
  ints.set([...size, count])
  data.set([...origin, cellSize], 4)
  data.set(gravity, 8)
  ints.set([...stride, volume], 12)
  // Conservative SOR parameter for changing free surfaces. A full sweep is
  // one red and one black dispatch. Stay below 2 even on very large grids.
  const diameter = Math.min(96, Math.max(...size))
  data[16] = 2 / (1 + Math.sin(Math.PI / diameter))
  data[17] = config.volumeRatio
  ints[18] = Number(config.cacheBins)
  return data
}

async function readBuffer(device, buffer, ArrayType, size = buffer.size) {
  const staging = device.createBuffer({
    label: 'APIC readback', size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
  })
  try {
    const encoder = device.createCommandEncoder()
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, size)
    device.queue.submit([encoder.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const copy = new ArrayType(staging.getMappedRange().slice(0))
    staging.unmap()
    return copy
  } finally {
    staging.destroy()
  }
}

function allocate(device, c, buffers) {
  const { count, volume } = c
  const { STORAGE, COPY_DST, COPY_SRC, UNIFORM, VERTEX } = GPUBufferUsage
  const specs = {
    params: [80, UNIFORM | COPY_DST],
    particles: [count * PARTICLE_STRIDE * 4, STORAGE | COPY_DST | COPY_SRC | VERTEX],
    // Occupancy, 12 list heads per cell, permutation counter, then one
    // bit per cell for the pressure sweeps. A single clear resets them all.
    heads: [52 * volume + 4 + 4 * Math.ceil(volume / 32), STORAGE | COPY_DST],
    links: [16 * count, STORAGE],
    bins: [3 * 64 * volume, STORAGE],
    velocity: [16 * volume, STORAGE | COPY_SRC],
    scratch: [16 * volume, STORAGE],
    cells: [4 * volume, STORAGE | COPY_SRC],
    pressure: [4 * volume, STORAGE | COPY_SRC]
  }
  for (const [name, [size, usage]] of Object.entries(specs)) {
    if (size > device.limits.maxStorageBufferBindingSize || size > device.limits.maxBufferSize) {
      throw new RangeError(`${name} requires ${size} bytes, exceeding the device buffer limit`)
    }
    buffers[name] = device.createBuffer({ label: `APIC ${name}`, size, usage })
  }
}

/** Create a renderer-independent, GPU-resident simulation. The caller owns the device. */
export async function createSimulation(device, options) {
  const seed = prepareSeed(options.particles)
  const config = configuration(device, options, seed)
  const buffers = {}
  const params = uniforms(config)
  let substepIndex = 0
  let destroyed = false
  const destroy = () => {
    if (destroyed) return
    destroyed = true
    for (const buffer of Object.values(buffers)) buffer.destroy()
  }
  function checkAlive() {
    if (destroyed) throw new Error('Simulation has been destroyed')
  }

  // Pop both scopes before awaiting, so concurrent creations cannot interfere.
  let encode, failure
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  try {
    allocate(device, config, buffers)
    encode = createSolver(device, buffers, config)
    device.queue.writeBuffer(buffers.params, 0, params)
    uploadSeed(device, buffers.particles, seed)
  } catch (error) {
    failure = error
  }
  const [validation, oom] = await Promise.all([device.popErrorScope(), device.popErrorScope()])
  if (failure || validation || oom) {
    destroy()
    if (failure) throw failure
    if (oom) throw new RangeError(oom.message || 'Insufficient GPU memory')
    throw new Error(validation.message)
  }

  return Object.freeze({
    count: config.count,
    size: Object.freeze(config.size),
    origin: Object.freeze(config.origin),
    max: Object.freeze(config.max),
    cellSize: config.cellSize,
    particleBuffer: buffers.particles,

    /** Advance dt seconds. No mapping, GPU waits or new GPU buffers on this path. */
    step(dt = 1 / 60, { substeps = 1, solverIterations = config.solverIterations } = {}) {
      checkAlive()
      if (!Number.isFinite(dt) || dt < 0) throw new RangeError('dt must be finite and nonnegative')
      integer(substeps, 'substeps')
      integer(solverIterations, 'solverIterations', 0)
      const delta = Math.fround(dt / substeps)
      if (!Number.isFinite(delta) || (dt > 0 && delta === 0)) {
        throw new RangeError('Substep duration must be representable in float32')
      }
      if (params[11] !== delta) {
        params[11] = delta
        device.queue.writeBuffer(buffers.params, 44, params, 11, 1)
      }
      const encoder = device.createCommandEncoder({ label: 'APIC step' })
      for (let i = 0; i < substeps; ++i) encode(encoder, solverIterations, substepIndex++)
      device.queue.submit([encoder.finish()])
    },

    setGravity(gravity) {
      checkAlive()
      checkVector(gravity, 'gravity')
      params.set(gravity, 8)
      device.queue.writeBuffer(buffers.params, 32, params, 8, 3)
    },

    reset(particles) {
      checkAlive()
      const next = prepareSeed(particles)
      validateParticles(next, config)
      uploadSeed(device, buffers.particles, next)
      substepIndex = 0
    },

    readParticles() {
      checkAlive()
      return readBuffer(device, buffers.particles, Float32Array)
    },

    async readGrid() {
      checkAlive()
      const [velocity, pressure, cells] = await Promise.all([
        readBuffer(device, buffers.velocity, Float32Array),
        readBuffer(device, buffers.pressure, Float32Array),
        readBuffer(device, buffers.cells, Uint32Array)
      ])
      const fluid = new Uint8Array(cells)
      return { velocity, pressure, fluid, stride: [...config.stride] }
    },

    destroy
  })
}

