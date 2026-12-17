import { binning, common } from './common.js'

// Differentiate the same trilinear interpolant used for the value. Unlike
// inverting the moment matrix, this stays defined at integer coordinates.
export const gather = common + /* wgsl */ `
@group(0) @binding(1) var<storage, read> field: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> markers: array<Particle>;
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> links: array<BinLink>;
@group(0) @binding(5) var<storage, read_write> heads: array<atomic<u32>>;
` + binning + /* wgsl */ `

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

fn wet(q: vec3f) -> bool {
  return cells[cellIndex(min(vec3u(q), sim.size - 1u))] != 0u;
}

// Subdivide fast trajectories on the projected grid. A long midpoint jump
// can leave the extrapolation band or sample an unrelated pool below a drop.
fn advect(x: vec3f, velocity: vec3f, radius: f32) -> vec3f {
  let lo = sim.origin + radius;
  let hi = sim.origin + vec3f(sim.size) * sim.h - radius;
  var pos = x;
  var v = velocity;
  var remaining = sim.dt;
  for (var i = 0u; i < 8u; i++) {
    let delta = remaining * v;
    let distance2 = dot(delta, delta);
    let h2 = sim.h * sim.h;
    var dt = remaining;
    if (distance2 > 4.0 * h2) {
      dt *= 2.0 * sim.h * inverseSqrt(distance2);
    }
    let mid = clamp(pos + (0.5 * dt) * v, lo, hi);
    let qm = (mid - sim.origin) / sim.h;
    // Short steps have full interpolation support from extrapolation.
    // For longer paths, carry the last liquid velocity through free flight.
    if (distance2 > h2 && !wet(qm)) { break; }
    v = velocityAt(qm);
    pos = clamp(pos + dt * v, lo, hi);
    remaining -= dt;
    if (remaining <= 0.0) { return pos; }
    let q = (pos - sim.origin) / sim.h;
    if (!wet(q)) { break; }
    v = velocityAt(q);
  }
  return clamp(pos + remaining * v, lo, hi);
}

@compute @workgroup_size(256)
fn moveParticles(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= sim.count) { return; }
  // Nearby invocations sample nearby faces. Public marker order stays fixed.
  moveMarker(links[gid.x].particle, gid.x);
}

// The next reduction will rebuild the spatial order. Link particles by ID
// so it can overwrite the old permutation without reading it concurrently.
@compute @workgroup_size(256)
fn moveBeforeReindex(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= sim.count) { return; }
  let id = links[gid.x].particle;
  moveMarker(id, id);
}

@compute @workgroup_size(256)
fn moveInOrder(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < sim.count) { moveMarker(gid.x, gid.x); }
}

fn moveMarker(id: u32, slot: u32) {
  let x = markers[id].position;
  let radius = markers[id].radius;
  let q = (x - sim.origin) / sim.h;
  let u = sampleRow(q, vec3u(1,0,0), 0u);
  let v = sampleRow(q, vec3u(0,1,0), 1u);
  let w = sampleRow(q, vec3u(0,0,1), 2u);
  var next = x;
  if (sim.dt > 0.0) {
    // Only integrate the path here. Transfer APIC rows once at the starting
    // position so gravity and pressure are not applied again on each segment.
    next = advect(x, vec3f(u.w, v.w, w.w), radius);
  }
  markers[id] = Particle(next, radius, u, v, w);
  if (sim.cacheBins != 0u) { bin(slot, next); }
}
`

