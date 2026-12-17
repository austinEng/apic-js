import { boxParticleCount, PARTICLE_STRIDE } from '../src/index.js'
import { damBreak } from './scene.js'

export const targetFPS = 30
export const densities = [
  5_000, 15_000, 30_000, 50_000, 75_000, 100_000, 150_000,
  200_000, 300_000, 400_000, 600_000, 800_000, 1_000_000,
  1_250_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000,
  4_000_000, 5_000_000, 6_000_000, 7_000_000, 8_000_000
]
const budget = 1000 / targetFPS

// The marker buffer is the largest binding in this preset. Request only
// the largest supported tier, leaving other device limits at their defaults.
function markerBytes(density) {
  return boxParticleCount(damBreak(density).particles) * PARTICLE_STRIDE * Float32Array.BYTES_PER_ELEMENT
}

export function availableDensities({ maxBufferSize, maxStorageBufferBindingSize }) {
  const limit = Math.min(maxBufferSize, maxStorageBufferBindingSize)
  return densities.filter(value => markerBytes(value) <= limit)
}

export function demoLimits(limits) {
  const largest = availableDensities(limits).at(-1)
  if (!largest) throw new RangeError('Insufficient GPU buffer capacity.')
  const bytes = markerBytes(largest)
  return { maxStorageBufferBindingSize: bytes, maxBufferSize: bytes }
}

// Double on success until we find a bracket, then bisect. Infinity means
// the tier could not be allocated. A slow but usable minimum is still valid.
export async function calibrate(measure, tiers = densities) {
  let pass = -1
  let fail = tiers.length
  let index = Math.max(0, tiers.indexOf(100_000))
  while (fail - pass > 1) {
    const ms = await measure(tiers[index])
    if (index === 0 && !Number.isFinite(ms)) throw new Error('Insufficient memory for the smallest grid.')
    if (ms <= budget) pass = index
    else fail = index
    if (fail === tiers.length) {
      const doubled = tiers[index] * 2
      while (index + 1 < fail && tiers[index] < doubled) index++
    } else {
      index = Math.floor((pass + fail) / 2)
    }
  }
  return tiers[Math.max(0, pass)]
}

export const nextFrame = () => new Promise(resolve => requestAnimationFrame(resolve))

// Exclude first-use pipeline work. Measure at display cadence, draining the
// queue at the boundaries so the result includes simulation and rendering.
export async function measureFrames(draw, queue) {
  let interrupted
  const invalidate = () => { interrupted = true }
  document.addEventListener('visibilitychange', invalidate)
  try {
    do {
      do { await nextFrame() } while (document.hidden)
      interrupted = false
      draw()
      await queue.onSubmittedWorkDone()
      await nextFrame()
      const start = performance.now()
      let count = 0
      let pending = 0
      while (!interrupted && count < 8) {
        // Match the two frames in flight allowed by the playback loop.
        if (pending < 2) {
          draw()
          pending++
          queue.onSubmittedWorkDone().then(() => { pending-- })
          count++
        }
        if (count === 8 || performance.now() - start > 8 * budget) break
        await nextFrame()
      }
      await queue.onSubmittedWorkDone()
      if (!interrupted) return (performance.now() - start) / count
    } while (interrupted)
  } finally {
    document.removeEventListener('visibilitychange', invalidate)
  }
}

