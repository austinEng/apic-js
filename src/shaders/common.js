// WGSL shared across compute stages. A one-cell zero halo avoids conditionals
// on the six neighbors in the pressure solve. Coordinates here are unpadded.
export const common = /* wgsl */ `
struct Params {
  size: vec3u, count: u32,
  origin: vec3f, h: f32,
  gravity: vec3f, dt: f32,
  stride: vec3u, volume: u32,
  omega: f32, volumeRatio: f32,
}
// Three one-based next pointers, followed by the stable particle ID for this
// work slot. Only the next pointers are rebuilt every substep.
struct BinLink {
  next: array<u32, 3>,
  particle: u32,
}
struct Particle {
  position: vec3f, radius: f32,
  u: vec4f, v: vec4f, w: vec4f,
}
@group(0) @binding(0) var<uniform> sim: Params;

fn cellIndex(c: vec3u) -> u32 {
  return dot(c + 1u, sim.stride);
}

fn paddedCoord(i: u32) -> vec3u {
  return vec3u(i % sim.stride.y, (i % sim.stride.z) / sim.stride.y, i / sim.stride.z);
}

fn inside(c: vec3u) -> bool {
  return all(c > vec3u(0)) && all(c <= sim.size);
}

// Face a has integer coordinates on its normal axis, half-integer coordinates
// on the two transverse axes. Choose a valid pair even on a high boundary.
struct Stencil {
  base: vec3u,
  fraction: vec3f,
}
fn stencil(q: vec3f, axis: vec3u) -> Stencil {
  let upper = sim.size - 1u + axis;
  let local = clamp(q - 0.5 * vec3f(vec3u(1) - axis), vec3f(0), vec3f(upper));
  let base = min(vec3u(local), upper - 1u);
  return Stencil(base, local - vec3f(base));
}
`

