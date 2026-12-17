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
      ['binInOrder', 'binParticles', 'sumBins', 'sumInOrder', 'sumAndIndex', 'normalizeGrid'], [u, r, w, w, w, w, w, w]),
    solve: buildKernels(device, pressure, ['buildSystem', 'red', 'black', 'project'], [u, r, w, w, w, r, r]),
    extend: buildKernels(device, extend, ['extrapolate'], [u, r, w]),
    move: buildKernels(device, gather, ['moveParticles', 'moveInOrder', 'moveBeforeReindex'], [u, r, w, r, w, w])
  }
  cache.set(device, result)
  return result
}

// One invocation per pair of X cells in a 16 x 4 x 2 workgroup.
export function pressureDispatch(size) {
  return [Math.ceil(size[0] / 32), Math.ceil(size[1] / 4), Math.ceil(size[2] / 2)]
}

export function createSolver(device, buffers, { size, volume, count, cacheBins }) {
  const { transfer, solve, extend, move } = pipelines(device)
  const { params, particles, heads, links, bins, velocity, scratch, cells, pressure } = buffers
  // The pressure rows reuse the much larger transfer buffer after normalization.
  // Extrapolation can reuse the mass buffer once the pressure gradient is applied.
  const transferGroup = transfer.bind(params, particles, heads, links, bins, velocity, scratch, cells)
  const pressureGroup = solve.bind(params, cells, velocity, bins, pressure, scratch, heads)
  const forward = extend.bind(params, velocity, scratch)
  const backward = extend.bind(params, scratch, velocity)
  const moveGroup = move.bind(params, velocity, particles, cells, links, heads)

  const particleGroups = Math.ceil(count / 256)
  const gridGroups = Math.ceil(volume / 128)
  const binGroups = Math.ceil(volume / 32)
  const [x, y, z] = pressureDispatch(size)

  // Rebuild the spatial work order every eight substeps. A rebuild consumes
  // lists in ID order and produces a new permutation for the same step's move.
  const interval = 8
  return (encoder, iterations, substep) => {
    const initial = substep < interval
    const rebuild = !initial && substep % interval === 0
    const needBins = !cacheBins || substep === 0
    if (needBins) encoder.clearBuffer(heads)
    let pass = encoder.beginComputePass({ label: 'APIC substep' })
    pass.setBindGroup(0, transferGroup)
    if (needBins) {
      pass.setPipeline(initial || rebuild ? transfer.binInOrder : transfer.binParticles)
      pass.dispatchWorkgroups(particleGroups)
    }
    pass.setPipeline(initial ? transfer.sumInOrder : rebuild ? transfer.sumAndIndex : transfer.sumBins)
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
    if (cacheBins) {
      // The current grid is complete. Start fresh lists while the next
      // positions are still in registers, saving a full read of the markers.
      pass.end()
      encoder.clearBuffer(heads)
      pass = encoder.beginComputePass({ label: 'APIC advection and binning' })
    }
    const beforeReindex = cacheBins && (substep + 1) % interval === 0
    pass.setPipeline(initial ? move.moveInOrder : beforeReindex ? move.moveBeforeReindex : move.moveParticles)
    pass.setBindGroup(0, moveGroup)
    pass.dispatchWorkgroups(particleGroups)
    pass.end()
  }
}

