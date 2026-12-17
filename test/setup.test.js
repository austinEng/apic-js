import { test } from 'node:test'
import assert from 'node:assert/strict'
import { boxParticles, concatParticles, packParticles, PARTICLE_STRIDE } from 'apic-js'
import { calibrate, densities, targetFPS, availableDensities, demoLimits } from '../demo/calibration.js'

test('particle layout matches a four-vec4 vertex and storage record', () => {
  const data = packParticles([{
    position: [1, 2, 3], radius: 0.5, velocity: [-1, -2, -3],
    affine: [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
  }])
  assert.deepEqual([...data], [1, 2, 3, 0.5, 1, 2, 3, -1, 4, 5, 6, -2, 7, 8, 9, -3])
  const box = boxParticles({ min: [1, 2, 3], max: [2, 4, 6], spacing: 0.5 })
  assert.equal(box.length, 2 * 4 * 6 * PARTICLE_STRIDE)
  assert.deepEqual([...box.slice(-16, -12)], [1.5, 3.5, 5.5, 0.25])
  assert.deepEqual([...concatParticles(box, data).slice(-16)], [...data])
})

test('malformed seeds are rejected', () => {
  assert.throws(() => packParticles([{ position: [1, 2, NaN] }]), /position/)
  assert.throws(() => packParticles([{ position: [1, 2, 3], radius: -1 }]), /radius/)
  assert.throws(() => boxParticles({ min: [1, 1, 1], max: [2, 1, 2], spacing: 1 }), /max/)
  assert.throws(() => concatParticles(new Float32Array(17)), /particle data/)
})

test('calibration selects the highest passing tier including the exact 30 FPS boundary', async () => {
  assert.equal(targetFPS, 30)
  for (const limit of densities) {
    const probes = []
    const value = await calibrate(density => {
      probes.push(density)
      return density <= limit ? 1000 / 30 : 34
    })
    assert.equal(probes[0], 100_000)
    assert.equal(value, limit)
    assert.ok(probes.length <= 9)
  }
  assert.equal(await calibrate(() => 100), densities[0])
  assert.equal(await calibrate(d => d > 30_000 ? Infinity : 20), 30_000)
  await assert.rejects(calibrate(() => Infinity), /memory/)
})


test('higher calibration tiers respect both adapter buffer limits', async () => {
  const MiB = 1024 * 1024
  const limits = (storage, buffer) => ({
    maxStorageBufferBindingSize: storage * MiB, maxBufferSize: buffer * MiB
  })
  for (const [adapter, highest] of [
    [limits(128, 256), 1_250_000], [limits(1024, 256), 2_500_000],
    [limits(512, 1024), 5_000_000], [limits(1024, 1024), 8_000_000]
  ]) {
    const required = demoLimits(adapter)
    assert.ok(required.maxStorageBufferBindingSize <= adapter.maxStorageBufferBindingSize)
    assert.ok(required.maxBufferSize <= adapter.maxBufferSize)
    const tiers = availableDensities(required)
    assert.equal(tiers.at(-1), highest)
    const selected = await calibrate(density => {
      assert.ok(density <= highest)
      return 15
    }, tiers)
    assert.equal(selected, highest)
  }
  assert.throws(() => demoLimits(limits(0, 0)), /capacity/)
})
