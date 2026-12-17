import { scatter } from './shaders/scatter.js'
import { pressure, extend } from './shaders/pressure.js'
import { gather } from './shaders/gather.js'

// Pipelines are independent of grid dimensions. Share them across simulations
// (including calibration runs) without keeping old devices alive.
const cache = new WeakMap()

function buildKernels(device, code, names, bindings) {
  const module = device.createShaderModule({ label: names.join(', '), code })
  const layout = device.createBindGroupLayout({
    entries: bindings.map((type, binding) => ({
      binding, visibility: GPUShaderStage.COMPUTE, buffer: { type }
    }))
  })
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
  const kernels = {}
  for (const entryPoint of names) {
    kernels[entryPoint] = device.createComputePipeline({
      label: entryPoint, layout: pipelineLayout, compute: { module, entryPoint }
    })
  }
  kernels.bind = (...buffers) => device.createBindGroup({
    layout,
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } }))
  })
  return kernels
}

function pipelines(device) {
  if (cache.has(device)) return cache.get(device)
  const u = 'uniform', r = 'read-only-storage', w = 'storage'
  const result = {
    transfer: buildKernels(device, scatter,
      ['binInOrder', 'binParticles', 'sumBins', 'sumInOrder', 'sumAndIndex', 'normalizeGrid'], [u, r, w, w, w, w, w]),
    solve: buildKernels(device, pressure, ['buildSystem', 'red', 'black', 'project'], [u, r, w, w, w, r]),
    extend: buildKernels(device, extend, ['extrapolate'], [u, r, w]),
    move: buildKernels(device, gather, ['moveParticles', 'moveInOrder'], [u, r, w, r, r])
  }
  cache.set(device, result)
  return result
}

export function createSolver(device, buffers, { size, volume, count }) {
  const { transfer, solve, extend, move } = pipelines(device)
  const { params, particles, heads, links, bins, velocity, scratch, equation, pressure } = buffers
  // Face masses are consumed while building the pressure system. Extrapolation
  // can then reuse the same scratch buffer for velocities.
  const transferGroup = transfer.bind(params, particles, heads, links, bins, velocity, scratch)
  const pressureGroup = solve.bind(params, heads, velocity, equation, pressure, scratch)
  const forward = extend.bind(params, velocity, scratch)
  const backward = extend.bind(params, scratch, velocity)
  const moveGroup = move.bind(params, velocity, particles, heads, links)

  const particleGroups = Math.ceil(count / 256)
  const gridGroups = Math.ceil(volume / 128)
  const binGroups = Math.ceil(volume / 32)
  const [x, y, z] = size.map((n, i) => Math.ceil(n / (i === 0 ? 16 : 4)))

  // A box starts in spatial order. Let it evolve before building the first
  // index. A stale index affects locality only, since we always re-bin.
  const refreshInterval = 8
  const initial = [transfer.binInOrder, transfer.sumInOrder, move.moveInOrder]
  const rebuild = [transfer.binInOrder, transfer.sumAndIndex, move.moveParticles]
  const indexed = [transfer.binParticles, transfer.sumBins, move.moveParticles]
  return (encoder, iterations, substep) => {
    const [bin, sum, advect] = substep < refreshInterval ? initial
      : substep % refreshInterval === 0 ? rebuild : indexed
    encoder.clearBuffer(heads)
    const pass = encoder.beginComputePass({ label: 'APIC substep' })
    pass.setBindGroup(0, transferGroup)
    pass.setPipeline(bin)
    pass.dispatchWorkgroups(particleGroups)
    pass.setPipeline(sum)
    pass.dispatchWorkgroups(binGroups, 3)
    pass.setPipeline(transfer.normalizeGrid)
    pass.dispatchWorkgroups(gridGroups)

    pass.setBindGroup(0, pressureGroup)
    pass.setPipeline(solve.buildSystem)
    pass.dispatchWorkgroups(gridGroups)
    for (let i = 0; i < iterations; ++i) {
      pass.setPipeline(solve.red)
      pass.dispatchWorkgroups(x, y, z)
      pass.setPipeline(solve.black)
      pass.dispatchWorkgroups(x, y, z)
    }
    pass.setPipeline(solve.project)
    pass.dispatchWorkgroups(gridGroups)

    // Two transverse layers cover trilinear samples, two more support RK2.
    pass.setPipeline(extend.extrapolate)
    for (let i = 0; i < 2; ++i) {
      pass.setBindGroup(0, forward)
      pass.dispatchWorkgroups(gridGroups)
      pass.setBindGroup(0, backward)
      pass.dispatchWorkgroups(gridGroups)
    }
    pass.setPipeline(advect)
    pass.setBindGroup(0, moveGroup)
    pass.dispatchWorkgroups(particleGroups)
    pass.end()
  }
}

