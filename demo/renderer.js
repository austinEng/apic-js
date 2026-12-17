import { PARTICLE_STRIDE } from '../src/index.js'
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

@vertex fn vs(@location(0) position: vec3f, @location(1) vx: f32,
              @location(2) vy: f32, @location(3) vz: f32,
              @builtin(instance_index) id: u32, @builtin(vertex_index) vertex: u32) -> Vertex {
  let x = dot(camera.right.xyz, position) * camera.right.w;
  let y = dot(camera.up.xyz, position) * camera.up.w;
  let z = camera.back.w - dot(camera.back.xyz, position);
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  let clip = vec4f(vec2f(x, y) + corner * camera.point.xy * z, z - 0.1, z);
  // Stable per-particle tint. Fast spray approaches white.
  let hash = id * 2654435761u;
  let tint = f32(hash >> 24u) / 255.0;
  let speed = min(length(vec3f(vx, vy, vz)) * 0.25, 1.0);
  let blue = vec3f(0.025, 0.14 + tint * 0.21, 1.0);
  return Vertex(clip, corner, min(blue + vec3f(speed, speed, 0), vec3f(1)));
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
  const module = device.createShaderModule({ label: 'Particle billboards', code: particles })
  const pipeline = await device.createRenderPipelineAsync({
    layout: 'auto',
    vertex: {
      module, entryPoint: 'vs',
      buffers: [{
        arrayStride: PARTICLE_STRIDE * 4, stepMode: 'instance',
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          ...[7, 11, 15].map((n, i) => ({ shaderLocation: i+1, offset: n * 4, format: 'float32' }))
        ]
      }]
    },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-strip' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }
  })
  const uniform = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }]
  })

  let dirty = true, depth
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
        size: [w, h], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT
      })
    }
    device.queue.writeBuffer(uniform, 0, camera(w, h, scale))
    dirty = false
  }

  return {
    get dirty() { return dirty },
    draw(simulation) {
      if (dirty) update()
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store',
          clearValue: [0.073, 0.081, 0.103, 1]
        }],
        depthStencilAttachment: {
          view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard'
        }
      })
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.setVertexBuffer(0, simulation.particleBuffer)
      pass.draw(4, simulation.count)
      pass.end()
      device.queue.submit([encoder.finish()])
    }
  }
}

