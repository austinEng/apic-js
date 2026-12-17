import { after, before, test } from 'node:test'
import assert from 'node:assert/strict'
import { boxParticles, createSimulation, packParticles } from 'apic-js'
import { damBreak } from '../demo/scene.js'
import { releaseDevice, testDevice } from './device.js'
import { divergence, dot, sample, scatter } from './reference.js'

let device
before(async () => { device = await testDevice() })
after(async () => {
  if (device) await releaseDevice(device, { readback: true })
  device = null
})
const axes = [0, 1, 2]
const close = (actual, expected, tolerance = 2e-5) => {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected} within ${tolerance}`)
}
async function setup(t, options) {
  const sim = await createSimulation(device, options)
  t.after(() => sim.destroy())
  return sim
}

test('staggered scatter, gradient and midpoint advection agree with a scalar reference', async t => {
  const size = [9, 8, 7], origin = [-1, -1, -0.5], cellSize = 0.25
  const particles = boxParticles({ min: [-0.55, -0.54, -0.17], max: [0.71, 0.53, 0.82], spacing: 0.17 })
  // Different velocity fields and affine rows exercise all three lattices.
  for (let i = 0; i < particles.length; i += 16) {
    for (let j = 4; j < 16; ++j) particles[i+j] = Math.sin(i + j * 0.51)
  }
  const sim = await setup(t, { size, origin, cellSize, particles, gravity: [0, 0, 0], solverIterations: 0 })
  await checkTransfer(sim, particles)
  // Repeat with the spatial index active. Restore the same inputs directly
  // on the GPU because reset() would restart the indexing schedule.
  sim.step(0, { substeps: 8 })
  device.queue.writeBuffer(sim.particleBuffer, 0, particles)
  await checkTransfer(sim, particles)
})

async function checkTransfer(sim, particles) {
  const { size, origin, cellSize } = sim
  const dt = 0.014
  sim.step(dt)
  const grid = await sim.readGrid()
  const moved = await sim.readParticles()
  let checked = 0
  for (let z = 0; z < size[2]; ++z) {
    for (let y = 0; y < size[1]; ++y) {
      for (let x = 0; x < size[0]; ++x) {
        const c = [x, y, z]
        const i = dot([x+1, y+1, z+1], grid.stride)
        for (const a of axes) {
          if (!grid.fluid[i] && !grid.fluid[i-grid.stride[a]]) continue
          const face = axes.map(d => origin[d] + cellSize * (c[d] + (a === d ? 0 : 0.5)))
          close(grid.velocity[4*i+a], scatter(particles, face, a, cellSize))
          checked++
        }
      }
    }
  }
  assert.ok(checked > 300)
  for (let i = 0; i < particles.length; i += 16) {
    const x = Array.from(particles.subarray(i, i+3))
    const rows = axes.map(a => sample(grid, sim, x, a))
    const mid = axes.map(a => x[a] + dt * 0.5 * rows[a][3])
    for (const a of axes) {
      for (let j = 0; j < 4; ++j) close(moved[i+4*(a+1)+j], rows[a][j])
      close(moved[i+a], x[a] + dt * sample(grid, sim, mid, a)[3], 1e-6)
    }
  }
}

test('APIC reproduces rigid rotation and its full affine matrix in the interior', async t => {
  const affine = [[0, -2, 1], [2, 0, -0.4], [-1, 0.4, 0]]
  const particles = boxParticles({ min: [1.25, 1.25, 1.25], max: [7, 7, 7], spacing: 0.5, affine })
  for (let i = 0; i < particles.length; i += 16) {
    for (const a of axes) particles[i+7+4*a] = dot(affine[a], particles.subarray(i, i+3)) + 0.3
  }
  const sim = await setup(t, { size: [8, 8, 8], cellSize: 1, particles })
  sim.step(0)
  const result = await sim.readParticles()
  for (let i = 0; i < particles.length; i += 16) {
    if (axes.some(a => particles[i+a] < 2 || particles[i+a] > 6)) continue
    for (let j = 0; j < 16; ++j) close(result[i+j], particles[i+j])
  }
})

test('pressure removes divergence and all six walls have zero normal flux', async t => {
  const scene = damBreak(15_000)
  const sim = await setup(t, scene)
  for (let i = 0; i < 12; ++i) sim.step()
  const seed = await sim.readParticles()
  sim.step(0, { solverIterations: 0 })
  const initial = divergence(await sim.readGrid(), scene.cellSize)
  sim.reset(seed)
  sim.step(0)
  const grid = await sim.readGrid()
  const projected = divergence(grid, scene.cellSize)
  t.diagnostic(`RMS divergence ${initial.toPrecision(4)} → ${projected.toPrecision(4)} s⁻¹`)
  assert.ok(initial > 0.1 && projected < 0.001 * initial)
  for (const a of axes) {
    const b = (a+1)%3, c = (a+2)%3
    for (let y = 1; y <= sim.size[b]; ++y) {
      for (let z = 1; z <= sim.size[c]; ++z) {
        const lo = y * grid.stride[b] + z * grid.stride[c] + grid.stride[a]
        const hi = lo + sim.size[a] * grid.stride[a]
        assert.equal(grid.velocity[4*lo+a], 0)
        assert.equal(grid.velocity[4*hi+a], 0)
      }
    }
  }
})

test('pressure uses the same face masses on both sides of a cell boundary', async t => {
  // Two liquid cells in air. One unit mass moves toward three at rest.
  // X-face masses are 1/2, 2 and 3/2, velocities are 1, 1/4 and 0.
  const particles = packParticles([
    { position: [1.5, 1.5, 1.5], velocity: [1, 0, 0] },
    ...Array.from({ length: 3 }, () => ({ position: [2.5, 1.5, 1.5] }))
  ])
  const sim = await setup(t, { size: [5, 3, 3], cellSize: 1, particles })
  sim.step(0)
  const grid = await sim.readGrid()
  const i = dot([2, 2, 2], grid.stride)
  // Solve the two rows directly. Each cell has five faces open to air
  // and one shared face. Allow for rounding the weights to binary16.
  const a = 5 * 2 + 0.5, b = 5 * (2 / 3) + 0.5
  const det = a * b - 0.25
  const left = (0.75 * b + 0.25 * 0.5) / det
  const right = (0.25 * a + 0.75 * 0.5) / det
  close(grid.pressure[i], left, 5e-5)
  close(grid.pressure[i+1], right, 5e-5)
  close(grid.velocity[4*i], 1 - 2 * left, 5e-5)
  close(grid.velocity[4*(i+1)], 0.25 + 0.5 * (left - right), 5e-5)
  close(grid.velocity[4*(i+2)], (2 / 3) * right, 5e-5)
  close(divergence(grid, 1), 0)
})

test('sparse pressure rows survive mask word boundaries and changing occupancy', async t => {
  // Alternate isolated wet cells across two 32-bit words on an odd grid.
  // Each has unit compression and six faces with mass 1/2, so p = 1/12.
  const row = offset => packParticles(Array.from({ length: 32 }, (_, i) => ({
    position: [1.5 + 2 * i + offset, 1.5, 1.5],
    affine: [[-1, 0, 0], [0, 0, 0], [0, 0, 0]]
  })))
  const sim = await setup(t, { size: [67, 3, 3], cellSize: 1, particles: row(0), cacheBins: true })
  for (const offset of [0, 1]) {
    if (offset) sim.reset(row(offset))
    sim.step(0)
    const { pressure, stride } = await sim.readGrid()
    for (let x = 1; x <= 64; ++x) {
      const wet = (x - 1) % 2 === offset
      close(pressure[dot([x+1, 2, 2], stride)], wet ? 1 / 12 : 0)
    }
  }
})

test('projecting unevenly sampled liquid cannot accelerate a dense cluster for free', async t => {
  // A single descending marker and 31 stationary ones near the opposite
  // face. The uniform-mass projection raised kinetic energy from 0.5 to 0.71.
  const particles = packParticles(Array.from({ length: 32 }, (_, i) => ({
    position: [1.5 + (i % 8 - 3.5) / 9, i === 0 ? 1.996 : 1.004, 1.5 + (Math.floor(i / 8) - 1.5) / 5],
    velocity: [0, i === 0 ? -1 : 0, 0]
  })))
  for (const particleVolume of [0, 1 / 32]) {
    const sim = await setup(t, {
      size: [3, 3, 3], cellSize: 1, particles, gravity: [0, 0, 0], particleVolume
    })
    sim.step(0) // Fixed positions, no gravity or density feedback.
    const data = await sim.readParticles()
    let energy = 0
    for (let i = 0; i < data.length; i += 16) {
      for (const a of axes) {
        const row = i + 4 * (a + 1)
        energy += 0.5 * data[row+3] ** 2
        // The second moment of a linear stencil is f(1-f) in grid units.
        for (const d of axes) {
          const q = data[i+d] - (a === d ? 0 : 0.5)
          const f = q - Math.floor(q)
          energy += 0.5 * data[row+d] ** 2 * f * (1 - f)
        }
      }
    }
    assert.ok(energy <= 0.5, `APIC kinetic energy grew to ${energy}`)
    close(divergence(await sim.readGrid(), 1), 0)
  }
})

test('free fall, gravity changes, substeps, reset and disposal', async t => {
  const particles = packParticles([{ position: [4.3, 5.1, 3.7], radius: 0.1 }])
  const sim = await setup(t, { size: [8, 8, 8], cellSize: 1, particles })
  sim.setGravity([0, -10, 0])
  sim.step(0.1, { substeps: 2 })
  const result = await sim.readParticles()
  close(result[11], -1)
  close(result[1], 5.1 - 0.025 - 0.05)
  sim.reset(particles)
  assert.deepEqual(await sim.readParticles(), particles)
  assert.throws(() => sim.step(-1), /dt/)
  assert.throws(() => sim.step(1, { substeps: 0 }), /substeps/)
  assert.throws(() => sim.reset(particles.subarray(1)), /packed/)
  sim.destroy()
  assert.throws(() => sim.step(), /destroyed/)
})

test('a marker in contact with the ceiling can fall away under gravity', async t => {
  const particles = packParticles([{ position: [2.4, 3.95, 1.7], radius: 0.05 }])
  const sim = await setup(t, { size: [4, 4, 4], cellSize: 1, particles })
  for (let i = 0; i < 60; ++i) sim.step()
  const data = await sim.readParticles()
  assert.ok(data[1] < 3.5, `Marker y=${data[1]}`)
})

test('dam break remains finite and bounded through impact and return', async t => {
  const scene = damBreak(15_000)
  const sim = await setup(t, scene)
  function energy(data) {
    let sum = 0
    for (let i = 0; i < data.length; i += 16) {
      sum += 9.81 * (data[i+1] - sim.origin[1])
      for (const a of axes) sum += 0.5 * data[i+7+4*a] ** 2
    }
    return sum / sim.count
  }
  const initial = energy(boxParticles(scene.particles))
  for (let n = 0; n < 5; ++n) {
    for (let i = 0; i < 24; ++i) sim.step()
    const data = await sim.readParticles()
    assert.ok(data.every(Number.isFinite))
    assert.ok(energy(data) <= initial * 1.01)
    let right = -Infinity
    for (let i = 0; i < data.length; i += 16) {
      right = Math.max(right, data[i])
      for (const a of axes) {
        assert.ok(data[i+a] >= sim.origin[a] + data[i+3] - 1e-6)
        assert.ok(data[i+a] <= sim.max[a] - data[i+3] + 1e-6)
      }
    }
    assert.ok(right > 0.5)
  }
})


test('velocity extrapolation respects mirror symmetry at opposite walls', async t => {
  const seed = sign => packParticles([{
    position: [3 - 1.8 * sign, 2.2, 2.3], velocity: [0.8 * sign, 0.2, -0.1]
  }])
  const sim = await setup(t, { size: [6, 6, 6], cellSize: 1, particles: seed(1) })
  sim.step()
  const left = await sim.readParticles()
  sim.reset(seed(-1))
  sim.step()
  const right = await sim.readParticles()
  close(left[0] + right[0], 6)
  for (const a of axes) {
    const sign = a === 0 ? -1 : 1
    close(left[7+4*a], sign * right[7+4*a])
    for (const d of axes) close(left[4+4*a+d], sign * (d === 0 ? -1 : 1) * right[4+4*a+d])
  }
})

test('invalid grid, device limits and out-of-bounds inputs fail before submitting', async t => {
  const particles = packParticles([{ position: [1, 1, 1] }])
  const scene = { size: [4, 4, 4], cellSize: 1, particles }
  for (const [overrides, reason] of [
    [{ size: [1, 4, 4] }, /dimension/],
    [{ size: [1024, 1024, 1024] }, /device limit/],
    [{ cellSize: 1e-60 }, /cellSize/],
    [{ origin: [2, 0, 0] }, /outside/],
    [{ gravity: [0, -1e50, 0] }, /gravity/],
    [{ particleVolume: -1 }, /particleVolume/],
    [{ particleVolume: Infinity }, /particleVolume/],
    [{ cacheBins: 1 }, /cacheBins/],
    [{ solverIterations: 3.5 }, /solverIterations/]
  ]) await assert.rejects(createSimulation(device, { ...scene, ...overrides }), reason)
  const sim = await setup(t, scene)
  assert.throws(() => sim.step(1e100), /float32/)
  assert.throws(() => sim.reset(particles.fill(NaN)), /finite/)
  assert.throws(() => sim.setGravity([0, -Infinity, 0]), /gravity/)
})

test('two simulations on one device keep independent data and parameters', async t => {
  const particles = packParticles([{ position: [3.7, 4.1, 3.4] }])
  const scene = { size: [8, 8, 8], cellSize: 1, particles }
  const [a, b] = await Promise.all([setup(t, scene), setup(t, { ...scene, gravity: [1, 0, 0] })])
  a.step(0.01)
  b.step(0.02)
  a.setGravity([0, 0, 0])
  a.step(0.02)
  const [first, second] = await Promise.all([a.readParticles(), b.readParticles()])
  close(first[7], 0)
  close(first[11], -0.0981)
  close(second[7], 0.02)
  close(second[11], 0)
})

test('GPU box initialization and reset exactly match the packed CPU lattice', async t => {
  const box = {
    min: [-0.9, -0.65, -0.44], max: [0.6, 0.4, 0.8], spacing: 0.079,
    velocity: [0.17, -0.29, 0.43], radius: 0.018,
    affine: [[0.1, 1, 2], [3, 4, -3], [0, 0.5, 0.005]]
  }
  const expected = boxParticles(box)
  const sim = await setup(t, { size: [20, 20, 20], cellSize: 0.1, origin: [-1, -1, -1], particles: box })
  assert.deepEqual(await sim.readParticles(), expected)
  sim.step()
  sim.reset(box)
  assert.deepEqual(await sim.readParticles(), expected)
  assert.throws(() => sim.reset({ ...box, radius: 2 }), /radius/)
  await assert.rejects(createSimulation(device, { size: [5, 5, 5], cellSize: 1, particles: box }), /outside/)
})

test('four transfer lanes retain every contribution in a crowded bin', async t => {
  const position = [3.21, 2.37, 1.57]
  const markers = Array.from({ length: 2051 }, (_, i) => ({
    position, velocity: [Math.cos(i), i % 5, 0.3]
  }))
  const particles = packParticles(markers)
  const sim = await setup(t, { size: [7, 5, 4], cellSize: 1, particles, solverIterations: 0 })
  sim.step(0)
  const { velocity, stride } = await sim.readGrid()
  const i = dot([4, 3, 2], stride)
  for (const a of axes) {
    const expected = markers.reduce((sum, p) => sum + p.velocity[a], 0) / markers.length
    close(velocity[4*i+a], expected)
    close(velocity[4*(i+stride[a])+a], expected)
  }
})

test('a fast isolated droplet keeps its falling velocity across empty air', async t => {
  // At 1/60 s the first midpoint is over six cells away, beyond the four
  // extrapolation layers. Sampling there used to erase the initial speed.
  const particles = packParticles([{ position: [0.065, 0.805, 0.065], velocity: [0, -7.2, 0] }])
  const sim = await setup(t, { size: [12, 100, 12], cellSize: 0.01, particles })
  let y = particles[1], vy = particles[11]
  for (let n = 0; n < 4; n++) {
    sim.step()
    const data = await sim.readParticles()
    vy -= 9.81 / 60
    y += vy / 60
    close(data[11], vy)
    close(data[1], y)
  }
})

test('density correction leaves a resting lattice and partially filled surface still', async t => {
  const scene = damBreak(100_000)
  const sim = await setup(t, { ...scene, gravity: [0, 0, 0] })
  const initial = await sim.readParticles()
  for (let i = 0; i < 8; i++) sim.step()
  const state = await sim.readParticles()
  let drift = 0
  for (let i = 0; i < state.length; i += 16) {
    for (const a of axes) drift = Math.max(drift, Math.abs(state[i+a] - initial[i+a]))
  }
  assert.ok(drift < 1e-6, `resting lattice drifted by ${drift}`)
})

test('pressure corrects both signs of density error only when a rest volume is supplied', async t => {
  const particles = { min: [2.25, 2.25, 2.25], max: [10, 10, 10], spacing: 0.5 }
  // Eight particles per cell. The center has exactly full trilinear support.
  for (const ratio of [0, 0.75, 1, 1.25]) {
    const sim = await setup(t, {
      size: [12, 12, 12], cellSize: 1, particles, gravity: [0, 0, 0], particleVolume: ratio / 8
    })
    sim.step(0)
    close(divergence(await sim.readGrid(), 1), 0)
    sim.step()
    const { velocity, stride } = await sim.readGrid()
    const i = dot([6, 6, 6], stride)
    let div = 0
    for (const a of axes) div += velocity[4*(i+stride[a])+a] - velocity[4*i+a]
    const expected = ratio === 0 || ratio === 1 ? 0 : Math.sign(ratio - 1) * 0.84
    close(div, expected, 1e-4)
  }
})

test('dam-break bulk volume stays near the seeded volume after the waves return', async t => {
  const scene = damBreak(100_000)
  const sim = await setup(t, scene)
  for (let i = 0; i < 213; i++) sim.step()
  const data = await sim.readParticles()
  const [nx, ny, nz] = sim.size
  const counts = new Uint32Array(nx * ny * nz)
  for (let i = 0; i < data.length; i += 16) {
    const x = Math.floor((data[i] - sim.origin[0]) / sim.cellSize)
    const y = Math.floor((data[i+1] - sim.origin[1]) / sim.cellSize)
    const z = Math.floor((data[i+2] - sim.origin[2]) / sim.cellSize)
    counts[x + nx*(y + ny*z)]++
  }
  // Estimate the interface at half the nominal marker density. Counting
  // every cell with a single spray particle overstates the liquid volume.
  const cellVolume = sim.cellSize ** 3
  const full = counts.reduce((n, count) => n + (count * scene.particleVolume >= 0.5 * cellVolume), 0)
  const ratio = full * cellVolume / (sim.count * scene.particleVolume)
  t.diagnostic(`bulk volume / seed volume = ${ratio.toFixed(3)}`)
  assert.ok(Math.abs(1 - ratio) < 0.08)
})

test('cached bins follow moving markers while readGrid keeps pre-advection occupancy', async t => {
  const box = { min: [4.125, 2.125, 2.125], max: [8, 6, 5], spacing: 0.5, velocity: [1, 0, 0] }
  const sim = await setup(t, {
    size: [21, 9, 7], cellSize: 1, particles: box, gravity: [0, 0, 0], cacheBins: true
  })
  for (const start of [4.125, 2.125]) {
    if (start !== box.min[0]) sim.reset({ ...box, min: [start, 2.125, 2.125], max: [start + 3.875, 6, 5] })
    for (const n of [5, 10, 15, 20]) {
      sim.step(2.5, { substeps: 5 })
      const grid = await sim.readGrid()
      const position = start + (n - 1) * 0.5
      const first = Math.floor(position), last = Math.floor(position + 3.5)
      for (let x = 0; x < sim.size[0]; x++) {
        const i = dot([x+1, 4, 4], grid.stride)
        assert.equal(grid.fluid[i], Number(x >= first && x <= last))
      }
      const data = await sim.readParticles()
      close(data[0], start + 0.5 * n)
      close(data[7], 1)
    }
  }
})

test('spatial indexing preserves every marker across reindexing, substeps and reset', async t => {
  // An odd grid, a partial final workgroup, empty bins, and a long chain in
  // one bin exercise the complete permutation, including its last entry.
  const markers = Array.from({ length: 5317 }, (_, i) => ({
    position: i % 3 === 0 ? [8.3, 7.4, 6.7] :
      [2.3 + (i * 17) % 23, 2.4 + (i * 11) % 15, 2.7 + (i * 7) % 13],
    radius: (i + 1) * 1e-6
  }))
  const seed = packParticles(markers)
  const shuffled = packParticles(markers.reverse())
  for (const cacheBins of [false, true]) {
    const sim = await setup(t, {
      size: [27, 19, 17], cellSize: 1, gravity: [0, -1, 0], particles: seed, cacheBins
    })
    await check(sim, seed)
    sim.reset(shuffled)
    await check(sim, shuffled)
  }

  // All markers should move exactly once per substep with identical gravity.
  // The unique clearance tags and original positions must stay in input order.
  async function check(sim, initial) {
    const dt = 1 / 128
    for (let batch = 1; batch <= 4; ++batch) {
      sim.step(5 * dt, { substeps: 5 })
      const state = await sim.readParticles()
      const steps = 5 * batch
      const drop = steps * (steps + 1) * 0.5 * dt * dt
      for (let i = 0; i < state.length; i += 16) {
        assert.equal(state[i+3], initial[i+3])
        close(state[i], initial[i])
        close(state[i+1], initial[i+1] - drop)
        close(state[i+2], initial[i+2])
        close(state[i+11], -steps * dt)
      }
    }
  }
})
