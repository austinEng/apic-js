import { create, globals } from 'webgpu'

// Retain Dawn while native callbacks may still poll the instance.
let gpu
export async function testDevice(limits) {
  Object.assign(globalThis, globals)
  gpu = create([])
  const adapter = await gpu.requestAdapter()
  if (!adapter) throw new Error('No WebGPU adapter available for the tests')
  return adapter.requestDevice(limits ? { requiredLimits: limits(adapter.limits) } : {})
}

export async function releaseDevice(device, { readback = false } = {}) {
  await device.queue.onSubmittedWorkDone()
  device.destroy()
  await device.lost
  // Dawn 0.2 keeps polling after mapAsync. The test runner owns shutdown
  // for readback tests (--test-force-exit), after every assertion and hook.
  if (!readback) gpu = null
}
