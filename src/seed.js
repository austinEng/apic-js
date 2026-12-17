import { boxLayout, PARTICLE_STRIDE, writeMotion } from './particles.js'

// A separable lattice only needs nx + ny + nz coordinates. Rounding them on
// the CPU matches boxParticles exactly, even for positions on cell boundaries.
const code = /* wgsl */ `
struct Seed {
  shape: vec3u, count: u32,
  position: vec4f,
  u: vec4f, v: vec4f, w: vec4f,
  coords: array<f32>,
}
@group(0) @binding(0) var<storage, read> seed: Seed;
@group(0) @binding(1) var<storage, read_write> markers: array<vec4f>;

@compute @workgroup_size(256)
fn seedBox(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= seed.count) { return; }
  let nx = seed.shape.x;
  let ny = seed.shape.y;
  let x = seed.coords[i % nx];
  let y = seed.coords[nx + (i / nx) % ny];
  let z = seed.coords[nx + ny + i / (nx * ny)];
  markers[4u*i] = vec4f(x, y, z, seed.position.w);
  markers[4u*i+1u] = seed.u;
  markers[4u*i+2u] = seed.v;
  markers[4u*i+3u] = seed.w;
}
`

const pipelines = new WeakMap()

export function prepareSeed(input) {
  if (input instanceof Float32Array) return { count: input.length / PARTICLE_STRIDE, data: input }
  if (!input?.min) throw new TypeError('Expected packed particles or a particle box')
  return boxLayout(input)
}

export function uploadSeed(device, buffer, seed) {
  if (seed.data) {
    device.queue.writeBuffer(buffer, 0, seed.data)
    return
  }
  let pipeline = pipelines.get(device)
  if (!pipeline) {
    pipeline = device.createComputePipeline({
      label: 'APIC box seed', layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'seedBox' }
    })
    pipelines.set(device, pipeline)
  }
  const { shape, count, min, spacing, velocity, affine, radius } = seed
  const table = device.createBuffer({
    label: 'APIC lattice', size: (20 + shape[0] + shape[1] + shape[2]) * 4,
    usage: GPUBufferUsage.STORAGE, mappedAtCreation: true
  })
  try {
    const data = new Float32Array(table.getMappedRange())
    new Uint32Array(data.buffer).set([...shape, count])
    writeMotion(data, 4, velocity, affine, radius)
    let index = 20
    for (let a = 0; a < 3; ++a) {
      for (let j = 0; j < shape[a]; ++j) data[index++] = min[a] + j * spacing
    }
    table.unmap()
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: table } }, { binding: 1, resource: { buffer } }]
    }))
    pass.dispatchWorkgroups(Math.ceil(count / 256))
    pass.end()
    device.queue.submit([encoder.finish()])
  } finally {
    table.destroy()
  }
}

