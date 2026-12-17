import { testDevice, releaseDevice } from './device.js'
import { demoLimits } from '../demo/calibration.js'
import { damBreak } from '../demo/scene.js'
import { createSimulation } from '../src/index.js'

const device = await testDevice(demoLimits)
const densities = process.argv.slice(2).map(Number)
const iterations = Number(process.env.ITERATIONS ?? 100)
try {
  for (const density of densities.length ? densities : [100000, 300000, 600000]) {
    const sim = await createSimulation(device, { ...damBreak(density), solverIterations: iterations })
    for (let i = 0; i < 4; ++i) sim.step()
    await device.queue.onSubmittedWorkDone()
    const ms = []
    for (let batch = 0; batch < 12; ++batch) {
      const start = performance.now()
      for (let i = 0; i < 5; ++i) sim.step()
      await device.queue.onSubmittedWorkDone()
      ms.push((performance.now() - start) / 5)
    }
    ms.sort((a, b) => a - b)
    const median = (ms[5] + ms[6]) / 2
    console.log(`${density} · ${sim.count} particles · ${sim.size.join('×')} · ${iterations} sweeps · ${median.toFixed(2)} ms/step (median of 12 batches of 5)`)
    sim.destroy()
  }
} finally {
  await releaseDevice(device)
}

