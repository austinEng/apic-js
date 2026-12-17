export const targetFPS = 30
export const densities = [
  5_000, 15_000, 30_000, 50_000, 75_000, 100_000, 150_000,
  200_000, 300_000, 400_000, 600_000, 800_000, 1_000_000
]
const budget = 1000 / targetFPS

// Double on success until we find a bracket, then bisect. Infinity means
// the tier could not be allocated. A slow but usable minimum is still valid.
export async function calibrate(measure) {
  let pass = -1
  let fail = densities.length
  let index = densities.indexOf(100_000)
  while (fail - pass > 1) {
    const ms = await measure(densities[index])
    if (index === 0 && !Number.isFinite(ms)) throw new Error('Insufficient memory for the smallest grid.')
    if (ms <= budget) pass = index
    else fail = index
    index = fail === densities.length ? Math.min(index + 2, fail - 1) : Math.floor((pass + fail) / 2)
  }
  return densities[Math.max(0, pass)]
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
      while (!interrupted && count < 8) {
        draw()
        count++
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

