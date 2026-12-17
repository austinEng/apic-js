// Each tile is one third of a billboard's diameter on a side. Its diagonal
// fits inside the radius, so a particle anywhere in a tile covers the entire
// tile. Cull only when every tile touching the far particle has a closer one.
export const visibility = /* wgsl */ `
struct Marker { pos: vec4f, u: vec4f, v: vec4f, w: vec4f }
struct Draw { vertices: u32, instances: atomic<u32>, first: u32, base: u32 }
@group(0) @binding(1) var<storage, read> markers: array<Marker>;
@group(0) @binding(2) var<storage, read_write> nearest: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> visible: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> draw: Draw;
@group(0) @binding(5) var<storage, read_write> coverage: array<u32>;

fn tile(p: vec3f) -> vec2f {
  return (p.xy / p.z + 1.0) * (1.5 / camera.point.xy) + 2.0;
}

@compute @workgroup_size(256)
fn findNearest(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= arrayLength(&markers)) { return; }
  let p = project(markers[id].pos.xyz);
  if (any(abs(p.xy) > vec2f(p.z))) { return; }
  let t = vec2u(tile(p));
  atomicMax(&nearest[t.x + t.y * u32(camera.point.z)], bitcast<u32>(1.0/p.z));
}

// A diameter of three tiles spans at most four tile indices on each
// axis. Compute the farthest of their front depths once per footprint.
@compute @workgroup_size(16, 16)
fn resolveCoverage(@builtin(global_invocation_id) gid: vec3u) {
  let dims = vec2u(camera.point.zw);
  if (any(gid.xy + 3u >= dims)) { return; }
  let stride = dims.x;
  let base = gid.x + gid.y * stride;
  var closest = vec4u(0xffffffffu);
  for (var row = 0u; row < 4u; row++) {
    let i = base + stride * row;
    let d = vec4u(atomicLoad(&nearest[i]), atomicLoad(&nearest[i+1u]),
                  atomicLoad(&nearest[i+2u]), atomicLoad(&nearest[i+3u]));
    closest = min(closest, d);
  }
  coverage[base] = min(min(closest.x, closest.y), min(closest.z, closest.w));
}

fn hidden(p: vec3f) -> bool {
  let lo = tile(p) - 1.5;
  if (any(lo < vec2f(0)) || any(lo + 3.0 >= camera.point.zw)) { return false; }
  let t = vec2u(lo);
  return coverage[t.x + t.y * u32(camera.point.z)] > bitcast<u32>(1.0 / p.z);
}

var<workgroup> groupCount: atomic<u32>;
var<workgroup> groupBase: u32;
@compute @workgroup_size(256)
fn compact(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
  let id = gid.x;
  var keep = false;
  var p: vec3f;
  var slot = 0u;
  if (id < arrayLength(&markers)) {
    p = project(markers[id].pos.xyz);
    keep = all(abs(p.xy) <= (1.0 + camera.point.xy) * p.z) && !hidden(p);
    if (keep) { slot = atomicAdd(&groupCount, 1u); }
  }
  workgroupBarrier();
  if (lane == 0u) {
    let n = atomicLoad(&groupCount);
    if (n != 0u) { groupBase = atomicAdd(&draw.instances, n); }
  }
  workgroupBarrier();
  if (keep) {
    let v = vec3f(markers[id].u.w, markers[id].v.w, markers[id].w.w);
    let rgb = shade(v, id);
    visible[groupBase + slot] = vec4f(p, f32(pack4x8unorm(vec4f(rgb.xy, 0, 0))));
  }
}
`

export function createVisibility(device, module, uniform) {
  const layout = device.createBindGroupLayout({
    entries: ['uniform', 'read-only-storage', 'storage', 'storage', 'storage', 'storage'].map((type, binding) =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } }))
  })
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
  const kernel = entryPoint => device.createComputePipeline({
    layout: pipelineLayout, compute: { module, entryPoint }, label: entryPoint
  })
  const nearest = kernel('findNearest')
  const resolve = kernel('resolveCoverage')
  const compact = kernel('compact')
  const { STORAGE, INDIRECT, VERTEX, COPY_DST } = GPUBufferUsage
  const args = device.createBuffer({ size: 16, usage: STORAGE | INDIRECT | COPY_DST })
  device.queue.writeBuffer(args, 0, new Uint32Array([4, 0, 0, 0]))
  let tiles, coverage, instances, bound, group

  return {
    release() {
      instances?.destroy()
      instances = bound = group = null
    },
    prepare({ particleBuffer, count }, width, height) {
      const tileCount = width * height
      if (tiles?.size !== tileCount * 4) {
        tiles?.destroy()
        coverage?.destroy()
        coverage = device.createBuffer({ size: tileCount * 4, usage: STORAGE })
        tiles = device.createBuffer({ size: tileCount * 4, usage: STORAGE | COPY_DST })
        bound = null
      }
      if (bound !== particleBuffer) {
        if (instances?.size !== count * 16) {
          instances?.destroy()
          instances = device.createBuffer({ size: count * 16, usage: STORAGE | VERTEX })
        }
        bound = particleBuffer
        group = device.createBindGroup({
          layout, entries: [uniform, particleBuffer, tiles, instances, args, coverage].map((buffer, binding) =>
            ({ binding, resource: { buffer } }))
        })
      }
    },
    encode(encoder, count, width, height) {
      encoder.clearBuffer(tiles)
      encoder.clearBuffer(args, 4, 4)
      const pass = encoder.beginComputePass({ label: 'Particle visibility' })
      pass.setBindGroup(0, group)
      pass.setPipeline(nearest)
      pass.dispatchWorkgroups(Math.ceil(count / 256))
      pass.setPipeline(resolve)
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16))
      pass.setPipeline(compact)
      pass.dispatchWorkgroups(Math.ceil(count / 256))
      pass.end()
    },
    draw(pass) {
      pass.setVertexBuffer(0, instances)
      pass.drawIndirect(args, 0)
    }
  }
}

