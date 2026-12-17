import { common } from './common.js'

export const pressure = common + /* wgsl */ `
@group(0) @binding(1) var<storage, read> cells: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> velocity: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> equation: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> p: array<f32>;

@compute @workgroup_size(128)
fn buildSystem(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= sim.volume) { return; }
  p[i] = 0;
  if (cells[i].w == 0u) {
    equation[i] = vec2f(0);
    return;
  }
  let c = paddedCoord(i);
  let s = sim.stride;
  let hi = vec3f(velocity[i+1u].x, velocity[i+s.y].y, velocity[i+s.z].z);
  let rhs = dot(velocity[i].xyz - hi, vec3f(1));
  // Pressure is scaled by dt/(rho*h), so the matrix is dimensionless.
  // Solid neighbors remove a diagonal term; air has Dirichlet pressure 0.
  let neighbors = vec3f(c > vec3u(1)) + vec3f(c < sim.size);
  let inv = 1.0 / dot(neighbors, vec3f(1));
  equation[i] = vec2f(rhs * inv, inv);
}

// A color only reads the opposite color. Dispatch boundaries synchronize
// the grid globally, including neighbors in other workgroups.
fn relax(gid: vec3u, color: u32) {
  let x = 2u * gid.x + ((gid.y + gid.z + color) & 1u);
  let c = vec3u(x, gid.yz);
  if (any(c >= sim.size)) { return; }
  let i = cellIndex(c);
  let row = equation[i];
  if (row.y == 0.0) { return; }
  let s = sim.stride;
  let sum = p[i-1u] + p[i+1u] + p[i-s.y] + p[i+s.y] + p[i-s.z] + p[i+s.z];
  let old = p[i];
  p[i] = old + sim.omega * (row.x + row.y * sum - old);
}

@compute @workgroup_size(8, 4, 4)
fn red(@builtin(global_invocation_id) gid: vec3u) { relax(gid, 0u); }
@compute @workgroup_size(8, 4, 4)
fn black(@builtin(global_invocation_id) gid: vec3u) { relax(gid, 1u); }

@compute @workgroup_size(128)
fn project(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= sim.volume) { return; }
  let c = paddedCoord(i);
  if (!inside(c)) { return; }
  let s = sim.stride;
  let lower = vec3f(p[i-1u], p[i-s.y], p[i-s.z]);
  let v = velocity[i].xyz - (vec3f(p[i]) - lower);
  let wall = c == vec3u(1);
  let adjacent = vec3u(cells[i-1u].w, cells[i-s.y].w, cells[i-s.z].w);
  let known = adjacent | vec3u(cells[i].w);
  let mask = dot(known, vec3u(1, 2, 4));
  velocity[i] = vec4f(select(v, vec3f(0), wall), f32(mask));
}
`

export const extend = common + /* wgsl */ `
@group(0) @binding(1) var<storage, read> source: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dest: array<vec4f>;

fn validity(face: vec4f) -> vec3f {
  return vec3f((vec3u(u32(face.w)) >> vec3u(0, 1, 2)) & vec3u(1));
}

// Extend air velocities one layer per dispatch, independently per face.
// A projected face is never changed. The halo only contributes at normal wall faces.
@compute @workgroup_size(128)
fn extrapolate(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= sim.volume) { return; }
  let center = source[i];
  let c = paddedCoord(i);
  if (center.w == 7.0 || !inside(c)) {
    dest[i] = center;
    return;
  }
  var sum = vec3f(0);
  var weight = vec3f(0);
  for (var a = 0u; a < 3u; a++) {
    let step = sim.stride[a];
    let lo = source[i-step];
    let hi = source[i+step];
    let vl = validity(lo);
    let vh = validity(hi);
    sum += vl * lo.xyz + vh * hi.xyz;
    weight += vl + vh;
  }
  // Keep a dry wall at zero without mixing its velocity into free-falling
  // fluid nearby. A wet wall already has a known projected face.
  let take = (c > vec3u(1)) & (validity(center) == vec3f(0)) & (weight > vec3f(0));
  let v = select(center.xyz, sum / max(vec3f(1), weight), take);
  dest[i] = vec4f(v, center.w + dot(vec3f(take), vec3f(1, 2, 4)));
}
`

