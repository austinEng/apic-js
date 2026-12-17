import { common } from './common.js'

// Differentiate the same trilinear interpolant used for the value. Unlike
// inverting the moment matrix, this stays defined at integer coordinates.
export const gather = common + /* wgsl */ `
@group(0) @binding(1) var<storage, read> field: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> markers: array<Particle>;

fn sampleRow(q: vec3f, axis: vec3u, a: u32) -> vec4f {
  let s = stencil(q, axis);
  let i = cellIndex(s.base);
  let j = i + sim.stride.y;
  let k = sim.stride.z;
  let tx = s.fraction.x;
  let ty = s.fraction.y;
  let tz = s.fraction.z;
  let left = vec4f(field[i][a], field[j][a], field[i+k][a], field[j+k][a]);
  let right = vec4f(field[i+1u][a], field[j+1u][a], field[i+k+1u][a], field[j+k+1u][a]);
  let yz = mix(left, right, vec4f(tx));
  let z = mix(yz.xz, yz.yw, vec2f(ty));
  let dx = right - left;
  let gx = mix(mix(dx.x, dx.y, ty), mix(dx.z, dx.w, ty), tz);
  let gy = mix(yz.y - yz.x, yz.w - yz.z, tz);
  let grad = vec3f(gx, gy, z.y - z.x) / sim.h;
  let edge = 0.5 * vec3f(vec3u(1) - axis);
  let valid = (q >= edge) & (q <= vec3f(sim.size) - edge);
  return vec4f(select(vec3f(0), grad, valid), mix(z.x, z.y, tz));
}

fn velocityAt(q: vec3f) -> vec3f {
  return vec3f(sampleRow(q, vec3u(1,0,0), 0u).w,
               sampleRow(q, vec3u(0,1,0), 1u).w,
               sampleRow(q, vec3u(0,0,1), 2u).w);
}

@compute @workgroup_size(256)
fn moveParticles(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= sim.count) { return; }
  let x = markers[id].position;
  let radius = markers[id].radius;
  let q = (x - sim.origin) / sim.h;
  let u = sampleRow(q, vec3u(1,0,0), 0u);
  let v = sampleRow(q, vec3u(0,1,0), 1u);
  let w = sampleRow(q, vec3u(0,0,1), 2u);
  var next = x;
  if (sim.dt > 0.0) {
    // Midpoint advection uses the same projected grid. APIC velocity and
    // gradients are transferred at the original marker location.
    let lo = sim.origin + radius;
    let hi = sim.origin + vec3f(sim.size) * sim.h - radius;
    let mid = clamp(x + 0.5 * sim.dt * vec3f(u.w, v.w, w.w), lo, hi);
    next = clamp(x + sim.dt * velocityAt((mid - sim.origin) / sim.h), lo, hi);
  }
  markers[id] = Particle(next, radius, u, v, w);
}
`

