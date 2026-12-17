import { common } from './common.js'

export const pressure = common + /* wgsl */ `
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<storage, read_write> velocity: array<vec4f>;
// One float32 right-hand side and six packed, symmetric face weights.
// Only storage uses half precision. No shader-f16 device feature is needed.
struct Row { rhs: f32, x: u32, y: u32, z: u32 }
@group(0) @binding(3) var<storage, read_write> equation: array<Row>;
@group(0) @binding(4) var<storage, read_write> p: array<f32>;
@group(0) @binding(5) var<storage, read> faceMass: array<vec4f>;
@group(0) @binding(6) var<storage, read> heads: array<u32>;

// Weight squared velocity corrections by the mass deposited on each
// face during transfer. A quarter-marker floor regularizes barely sampled
// faces, including an isolated drop grazing a wall. Keep the reciprocal
// representable as a normal half and round identically in both passes.
fn inverseMass(mass: vec3f) -> vec3f {
  let scale = select(1.0, sim.volumeRatio, sim.volumeRatio > 0.0);
  let relative = max(mass, vec3f(0.25)) * scale;
  return quantizeToF16(1.0 / clamp(relative, vec3f(0.001), vec3f(16384)));
}

// Adjacent interior X cells have opposite colors. Padding separates rows,
// so halving the linear index is unique within each color even on odd grids.
fn rowIndex(i: u32, color: u32) -> u32 {
  return color * (sim.volume / 2u) + i / 2u;
}

// Average the six staggered mass samples to estimate density at the center.
// A positive source asks the projection to expand a compressed region.
// The pressure equation uses h * divergence, in velocity units.
fn densitySource(i: u32, c: vec3u, mass: vec3f) -> f32 {
  if (sim.volumeRatio == 0.0 || sim.dt == 0.0) { return 0.0; }
  let s = sim.stride;
  let ratio = dot(mass, vec3f(sim.volumeRatio / 6.0));
  // Ignore small fluctuations from sampling a regular lattice on the MAC grid.
  let error = ratio - clamp(ratio, 0.96, 1.04);
  if (error < 0.0) {
    // A face stencil reaches into the next cell, which can itself be partly
    // filled. Never pull liquid toward air to compensate for missing samples.
    for (var a = 0u; a < 3u; a++) {
      for (var d = 1u; d <= 2u; d++) {
        if (c[a] > d && cells[i - d*s[a]] == 0u) { return 0.0; }
        if (c[a] + d <= sim.size[a] && cells[i + d*s[a]] == 0u) { return 0.0; }
      }
    }
  }
  // Relax over 0.25 seconds, with at most 6% local dilation per substep.
  let rate = min(4.0, 0.12 / sim.dt);
  return sim.h * rate * clamp(error, -0.5, 0.5);
}

@compute @workgroup_size(128)
fn buildSystem(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= sim.volume) { return; }
  p[i] = 0;
  if (cells[i] == 0u) { return; } // Includes the halo.
  let c = paddedCoord(i);
  // paddedCoord adds one on each axis, flipping the checkerboard color.
  let j = rowIndex(i, (c.x + c.y + c.z + 1u) & 1u);
  let s = sim.stride;
  let loMass = faceMass[i].xyz;
  let hiMass = vec3f(faceMass[i+1u].x, faceMass[i+s.y].y, faceMass[i+s.z].z);
  let hi = vec3f(velocity[i+1u].x, velocity[i+s.y].y, velocity[i+s.z].z);
  let rhs = dot(velocity[i].xyz - hi, vec3f(1)) + densitySource(i, c, loMass + hiMass);
  // D M^-1 D^T p = target - D v. Air has zero pressure. A solid face
  // contributes neither a neighbor nor a term on the diagonal.
  let minus = inverseMass(loMass) * vec3f(c > vec3u(1));
  let plus = inverseMass(hiMass) * vec3f(c < sim.size);
  equation[j] = Row(rhs,
    pack2x16float(vec2f(minus.x, plus.x)),
    pack2x16float(vec2f(minus.y, plus.y)),
    pack2x16float(vec2f(minus.z, plus.z)));
}

// A color only reads the opposite color. Dispatch boundaries synchronize
// the grid globally, including neighbors in other workgroups.
fn relax(gid: vec3u, color: u32) {
  let x = 2u * gid.x + ((gid.y + gid.z + color) & 1u);
  let c = vec3u(x, gid.yz);
  if (any(c >= sim.size)) { return; }
  let i = cellIndex(c);
  // Test one bit before fetching the 16-byte row on every sweep. Air
  // rows share storage with the earlier transfer and are never initialized.
  if ((heads[maskWord(i)] & (1u << (i & 31u))) == 0u) { return; }
  let row = equation[rowIndex(i, color)];
  let s = sim.stride;
  let wx = unpack2x16float(row.x);
  let wy = unpack2x16float(row.y);
  let wz = unpack2x16float(row.z);
  let minus = vec3f(wx.x, wy.x, wz.x);
  let plus = vec3f(wx.y, wy.y, wz.y);
  let lower = vec3f(p[i-1u], p[i-s.y], p[i-s.z]);
  let upper = vec3f(p[i+1u], p[i+s.y], p[i+s.z]);
  let diagonal = dot(minus + plus, vec3f(1));
  let sum = dot(minus, lower) + dot(plus, upper);
  let old = p[i];
  p[i] = old + sim.omega * ((row.rhs + sum) / diagonal - old);
}

@compute @workgroup_size(16, 4, 2)
fn red(@builtin(global_invocation_id) gid: vec3u) { relax(gid, 0u); }
@compute @workgroup_size(16, 4, 2)
fn black(@builtin(global_invocation_id) gid: vec3u) { relax(gid, 1u); }

@compute @workgroup_size(128)
fn project(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= sim.volume) { return; }
  let c = paddedCoord(i);
  if (!inside(c)) { return; }
  let s = sim.stride;
  let lower = vec3f(p[i-1u], p[i-s.y], p[i-s.z]);
  let v = velocity[i].xyz - inverseMass(faceMass[i].xyz) * (vec3f(p[i]) - lower);
  let wall = c == vec3u(1);
  let adjacent = vec3u(cells[i-1u], cells[i-s.y], cells[i-s.z]);
  let known = adjacent | vec3u(cells[i]);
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

