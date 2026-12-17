import { createSimulation } from '../src/index.js'
import { calibrate, densities, targetFPS, measureFrames, nextFrame } from './calibration.js'
import { createRenderer } from './renderer.js'
import { damBreak } from './scene.js'

const $ = id => document.getElementById(id)
const status = $('status')
const density = $('density')
const iterations = $('iterations')
const play = $('play')
const settings = { solverIterations: iterations.valueAsNumber }
let stopped = false

function fail(error) {
  if (stopped) return
  stopped = true
  $('title').textContent = 'Couldn’t start WebGPU simulation'
  $('detail').textContent = error.message
  document.querySelector('.loader').hidden = true
  $('controls').hidden = $('stats').hidden = true
  status.hidden = false
  console.error(error)
}

async function main() {
  if (!window.isSecureContext) throw new Error('Open this demo on localhost or over HTTPS.')
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw new Error('Use a browser with WebGPU and hardware acceleration enabled.')
  const device = await adapter.requestDevice()
  device.lost.then(info => fail(new Error(info.message || 'GPU device lost. Reload to try again.')))
  device.addEventListener('uncapturederror', event => fail(event.error))
  const renderer = await createRenderer(device, document.querySelector('canvas'))
  const unavailable = new Set()
  $('title').textContent = `Calibrating for ${targetFPS} FPS`
  const selected = await calibrate(async value => {
    $('detail').textContent = `Testing density ${value.toLocaleString()}`
    await nextFrame()
    let probe
    try {
      probe = await createSimulation(device, damBreak(value))
      return await measureFrames(() => {
        probe.step(1 / 60, settings)
        renderer.draw(probe)
      }, device.queue)
    } catch (error) {
      if (!(error instanceof RangeError)) throw error
      unavailable.add(value)
      return Infinity
    } finally {
      probe?.destroy()
    }
  })

  for (const value of densities) {
    const option = new Option(value.toLocaleString(), value)
    option.disabled = unavailable.has(value)
    density.add(option)
  }
  density.value = selected
  let simulation, busy = false, running = true, pending = 0
  let frames = 0, start = 0
  function pause(paused) {
    running = !paused
    play.classList.toggle('paused', paused)
    const action = paused ? 'Play' : 'Pause'
    play.title = `${action} (Space)`
    play.setAttribute('aria-label', action)
    $('fps').textContent = paused ? 'Paused' : '— FPS'
    frames = 0
    start = performance.now()
  }

  async function restart() {
    if (busy || stopped) return
    busy = density.disabled = true
    try {
      await device.queue.onSubmittedWorkDone()
      simulation?.destroy()
      simulation = await createSimulation(device, damBreak(Number(density.value)))
      renderer.draw(simulation)
      $('count').textContent = simulation.count.toLocaleString()
      pause(!running)
    } finally {
      busy = density.disabled = false
    }
  }

  function advance() {
    simulation.step(1 / 60, settings)
    renderer.draw(simulation)
  }

  function tick(now) {
    if (stopped) return
    requestAnimationFrame(tick)
    if (busy || document.hidden || pending >= 2) return
    if (!running) {
      if (renderer.dirty) renderer.draw(simulation)
      return
    }
    advance()
    // Bound queue latency on slow GPUs without synchronizing every frame.
    pending++
    device.queue.onSubmittedWorkDone().then(() => { pending-- }, fail)
    frames++
    if (now - start >= 500) {
      $('fps').textContent = `${Math.round(1000 * frames / (now - start))} FPS`
      start = now
      frames = 0
    }
  }

  await restart()
  if (stopped) return
  status.hidden = true
  $('controls').hidden = $('stats').hidden = false
  play.onclick = () => pause(running)
  $('restart').onclick = density.onchange = () => restart().catch(fail)
  $('step').onclick = () => {
    if (busy) return
    pause(true)
    advance()
  }
  iterations.onchange = () => {
    if (iterations.validity.valid && iterations.value) settings.solverIterations = iterations.valueAsNumber
    iterations.value = settings.solverIterations
  }
  document.addEventListener('visibilitychange', () => {
    start = performance.now()
    frames = 0
  })
  document.addEventListener('keydown', event => {
    if (event.target !== document.body || event.ctrlKey || event.metaKey || event.altKey) return
    if (event.code === 'Space') play.click()
    else if (event.code === 'KeyR') $('restart').click()
    else if (event.code === 'ArrowRight') $('step').click()
    else return
    event.preventDefault()
  })
  requestAnimationFrame(tick)
}

main().catch(fail)

