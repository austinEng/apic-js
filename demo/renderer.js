import { PARTICLE_STRIDE } from '../src/index.js'
import { visibility, createVisibility } from './visibility.js'
import { orbitCamera } from './camera.js'

const particles = /* wgsl */ `
struct Camera {
  right: vec4f, up: vec4f, back: vec4f, point: vec4f
}
@group(0) @binding(0) var<uniform> camera: Camera;

struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) offset: vec2f,
  @location(1) @interpolate(flat) color: vec3f,
}

fn project(position: vec3f) -> vec3f {
  let x = dot(camera.right.xyz, position) * camera.right.w;
  let y = dot(camera.up.xyz, position) * camera.up.w;
  let z = camera.back.w - dot(camera.back.xyz, position);
  return vec3f(x, y, z);
}

fn shade(velocity: vec3f, id: u32) -> vec3f {
  let hash = id * 2654435761u;
  let tint = f32(hash >> 24u) / 255.0;
  let speed = min(length(velocity) * 0.25, 1.0);
  let blue = vec3f(0.025, 0.14 + tint * 0.21, 1.0);
  return min(blue + vec3f(speed, speed, 0), vec3f(1));
}

fn billboard(p: vec3f, color: vec3f, vertex: u32) -> Vertex {
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  // Reversed depth gives nearly coincident particles distinct depths
  // even when compaction changes their draw order.
  let clip = vec4f(p.xy + corner * camera.point.xy * p.z, 0.1, p.z);
  return Vertex(clip, corner, color);
}

@vertex fn compacted(@location(0) p: vec4f, @builtin(vertex_index) vertex: u32) -> Vertex {
  return billboard(p.xyz, vec3f(unpack4x8unorm(u32(p.w)).xy, 1), vertex);
}

@vertex fn direct(@location(0) position: vec3f, @location(1) vx: f32,
                  @location(2) vy: f32, @location(3) vz: f32,
                  @builtin(instance_index) id: u32, @builtin(vertex_index) vertex: u32) -> Vertex {
  return billboard(project(position), shade(vec3f(vx, vy, vz), id), vertex);
}

@fragment fn fs(v: Vertex) -> @location(0) vec4f {
  if (dot(v.offset, v.offset) > 1.0) { discard; }
  return vec4f(v.color, 1);
}
`

export async function createRenderer(device, canvas) {
  const context = canvas.getContext('webgpu')
  const format = navigator.gpu.getPreferredCanvasFormat()
  context.configure({ device, format, alphaMode: 'opaque' })
  const module = device.createShaderModule({ label: 'Particle billboards', code: particles + visibility })
  const cameraLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }]
  })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [cameraLayout] })
  const pipeline = (entryPoint, arrayStride, attributes) => device.createRenderPipelineAsync({
    layout,
    vertex: { module, entryPoint, buffers: [{ arrayStride, stepMode: 'instance', attributes }] },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-strip' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' }
  })
  const [direct, compacted] = await Promise.all([
    pipeline('direct', PARTICLE_STRIDE * 4, [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      ...[7, 11, 15].map((n, i) => ({ shaderLocation: i+1, offset: n * 4, format: 'float32' }))
    ]),
    pipeline('compacted', 16, [{ shaderLocation: 0, offset: 0, format: 'float32x4' }])
  ])
  const uniform = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const group = device.createBindGroup({
    layout: cameraLayout, entries: [{ binding: 0, resource: { buffer: uniform } }]
  })

  const cull = createVisibility(device, module, uniform)
  let dirty = true, depth, tileWidth, tileHeight
  const invalidate = () => { dirty = true }
  const camera = orbitCamera(canvas, invalidate)
  new ResizeObserver(invalidate).observe(canvas)
  window.addEventListener('resize', invalidate)
  function update() {
    const max = device.limits.maxTextureDimension2D
    const scale = Math.min(2, devicePixelRatio, max / Math.max(canvas.clientWidth, canvas.clientHeight, 1))
    const w = Math.max(1, Math.round(canvas.clientWidth * scale))
    const h = Math.max(1, Math.round(canvas.clientHeight * scale))
    if (!depth || canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
      depth?.destroy()
      depth = device.createTexture({
        size: [w, h], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT
      })
    }
    const params = camera(w, h, scale)
    tileWidth = Math.ceil(w / scale) + 4
    tileHeight = Math.ceil(h / scale) + 4
    params.set([tileWidth, tileHeight], 14)
    device.queue.writeBuffer(uniform, 0, params)
    dirty = false
  }

  function prepare(simulation) {
    if (dirty) update()
    // Below the crossover, drawing directly costs less than binning.
    if (simulation.count < 350_000 || tileWidth * tileHeight * 4 > device.limits.maxStorageBufferBindingSize) {
      return false
    }
    cull.prepare(simulation, tileWidth, tileHeight)
    return true
  }

  return {
    get dirty() { return dirty },
    releaseScene: cull.release,
    async prepareScene(simulation) {
      // Include the visible-instance buffer in the allocation probe, before
      // rendering starts. It can exceed 180 MiB at the top tier.
      device.pushErrorScope('out-of-memory')
      try {
        prepare(simulation)
      } finally {
        const error = await device.popErrorScope()
        if (error) throw new RangeError(error.message || 'Insufficient GPU memory')
      }
    },
    draw(simulation) {
      const compact = prepare(simulation)
      const encoder = device.createCommandEncoder()
      if (compact) cull.encode(encoder, simulation.count, tileWidth, tileHeight)
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store',
          clearValue: [0.073, 0.081, 0.103, 1]
        }],
        depthStencilAttachment: {
          view: depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard'
        }
      })
      pass.setPipeline(compact ? compacted : direct)
      pass.setBindGroup(0, group)
      if (compact) {
        cull.draw(pass)
      } else {
        pass.setVertexBuffer(0, simulation.particleBuffer)
        pass.draw(4, simulation.count)
      }
      pass.end()
      device.queue.submit([encoder.finish()])
    }
  }
}

