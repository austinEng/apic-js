import { common } from './common.js'

// Each component has its own staggered lattice. Bin by lower stencil corner,
// so four lanes can sum contributions to the same eight faces in float32.
// Neighboring bins are combined in the next dispatch without float atomics.
export const scatter = common + /* wgsl */ `
@group(0) @binding(1) var<storage, read> markers: array<Particle>;
// The first volume words mark fluid cells. Each staggered bin then has
// four 1-based list heads. The last word counts slots in the new work order.
@group(0) @binding(2) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> links: array<BinLink>;

struct Contributions {
  massLow: vec4f, massHigh: vec4f,
  momentumLow: vec4f, momentumHigh: vec4f,
}
@group(0) @binding(4) var<storage, read_write> bins: array<Contributions>;
@group(0) @binding(5) var<storage, read_write> velocity: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> faceMass: array<vec4f>;

fn insert(slot: u32, a: u32, s: Stencil) {
  let head = sim.volume + 4u * (a * sim.volume + cellIndex(s.base)) + (slot & 3u);
  links[slot].next[a] = atomicExchange(&heads[head], slot + 1u);
}

fn bin(slot: u32, id: u32) {
  let q = (markers[id].position - sim.origin) / sim.h;
  let c = min(vec3u(q), sim.size - 1u);
  atomicStore(&heads[cellIndex(c)], 1u);
  insert(slot, 0u, stencil(q, vec3u(1, 0, 0)));
  insert(slot, 1u, stencil(q, vec3u(0, 1, 0)));
  insert(slot, 2u, stencil(q, vec3u(0, 0, 1)));
}

@compute @workgroup_size(256)
fn binInOrder(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= sim.count) { return; }
  bin(gid.x, gid.x);
}

@compute @workgroup_size(256)
fn binParticles(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= sim.count) { return; }
  bin(gid.x, links[gid.x].particle);
}

var<workgroup> partial: array<Contributions, 128>;
var<workgroup> groupCount: atomic<u32>;
var<workgroup> groupStart: u32;

@compute @workgroup_size(128)
fn sumBins(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
  reduceBin(gid, lane, true, false);
}

@compute @workgroup_size(128)
fn sumAndIndex(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
  reduceBin(gid, lane, false, true);
}

@compute @workgroup_size(128)
fn sumInOrder(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
  reduceBin(gid, lane, false, false);
}

fn reduceBin(gid: vec3u, lane: u32, indexed: bool, rebuild: bool) {
  let i = gid.x / 4u;
  let part = gid.x & 3u;
  let a = gid.y;
  let index = a * sim.volume + i;
  var head = 0u;
  if (i < sim.volume) { head = atomicLoad(&heads[sim.volume + 4u * index + part]); }
  let first = head;
  var count = 0u;
  var sum: Contributions;
  if (head != 0u) {
    let axis = vec3u(vec3u(a) == vec3u(0, 1, 2));
    let base = vec3f(paddedCoord(i) - 1u) + 0.5 * vec3f(vec3u(1) - axis);
    while (head != 0u) {
      let slot = head - 1u;
      head = links[slot].next[a];
      // When rebuilding, binInOrder made slots equal to IDs. No workgroup
      // reads the particle field while other groups are overwriting it.
      var id = slot;
      if (indexed) { id = links[slot].particle; }
      count++;
      let q = (markers[id].position - sim.origin) / sim.h;
      let t = clamp(q - base, vec3f(0), vec3f(1));
      let xy = vec4f(1.0-t.x, t.x, 1.0-t.x, t.x) * vec4f(1.0-t.y, 1.0-t.y, t.y, t.y);
      let lo = xy * (1.0 - t.z);
      let hi = xy * t.z;
      var row: vec4f;
      switch a {
        case 0u: { row = markers[id].u; }
        case 1u: { row = markers[id].v; }
        default: { row = markers[id].w; }
      }
      // APIC: v_p[a] + C_p[a] dot (x_face - x_p). The clamped transverse
      // stencil is constant outside the first and last face centers.
      let slope = row.xyz * sim.h;
      let v0 = row.w - dot(slope, t);
      let v = v0 + vec4f(0, slope.x, slope.y, slope.x + slope.y);
      sum.massLow += lo;
      sum.massHigh += hi;
      sum.momentumLow += lo * v;
      sum.momentumHigh += hi * (v + slope.z);
    }
  }
  if (part != 0u) { partial[lane] = sum; }
  // Every particle is in exactly one X list. Reserve a contiguous range
  // for each list with just one global atomic per nonempty workgroup.
  var localStart = 0u;
  if (rebuild && a == 0u && count != 0u) {
    localStart = atomicAdd(&groupCount, count);
  }
  workgroupBarrier();
  if (rebuild && a == 0u && lane == 0u) {
    let total = atomicLoad(&groupCount);
    if (total != 0u) { groupStart = atomicAdd(&heads[13u * sim.volume], total); }
  }
  if (part == 0u && i < sim.volume) {
    for (var j = 1u; j < 4u; j++) {
      sum.massLow += partial[lane+j].massLow;
      sum.massHigh += partial[lane+j].massHigh;
      sum.momentumLow += partial[lane+j].momentumLow;
      sum.momentumHigh += partial[lane+j].momentumHigh;
    }
    bins[index] = sum;
  }
  if (!rebuild) { return; }
  workgroupBarrier();
  if (a == 0u) {
    var cursor = first;
    var out = groupStart + localStart;
    while (cursor != 0u) {
      let id = cursor - 1u;
      cursor = links[id].next[0];
      links[out].particle = id;
      out++;
    }
  }
}

// Each lane of a partial sum represents a different XY corner.
fn collect(i: u32) -> vec2f {
  let y = sim.stride.y;
  let j = i - sim.stride.z;
  let mass = bins[i].massLow.x + bins[i-1u].massLow.y +
             bins[i-y].massLow.z + bins[i-y-1u].massLow.w +
             bins[j].massHigh.x + bins[j-1u].massHigh.y +
             bins[j-y].massHigh.z + bins[j-y-1u].massHigh.w;
  let momentum = bins[i].momentumLow.x + bins[i-1u].momentumLow.y +
                 bins[i-y].momentumLow.z + bins[i-y-1u].momentumLow.w +
                 bins[j].momentumHigh.x + bins[j-1u].momentumHigh.y +
                 bins[j-y].momentumHigh.z + bins[j-y-1u].momentumHigh.w;
  return vec2f(mass, momentum);
}

@compute @workgroup_size(128)
fn normalizeGrid(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= sim.volume) { return; }
  let c = paddedCoord(i);
  if (!inside(c)) {
    // Only fluid-adjacent faces seed extrapolation. The high wall
    // lives in the halo, so mark its fluid contacts explicitly.
    let high = vec3u(c == sim.size + 1u);
    var mask = 0u;
    if (all(c > vec3u(0)) && dot(high, vec3u(1)) == 1u) {
      let neighbor = i - dot(high, sim.stride);
      mask = atomicLoad(&heads[neighbor]) * dot(high, vec3u(1, 2, 4));
      if (sim.volumeRatio > 0.0 && mask != 0u) {
        // Only the normal component of a high-wall halo face is read.
        let axis = dot(high, vec3u(0, 1, 2));
        faceMass[i] = vec4f(2.0 * collect(i + axis * sim.volume).x);
      }
    }
    velocity[i] = vec4f(0, 0, 0, f32(mask));
    return;
  }
  // An air face is overwritten by extrapolation. Beyond that band the
  // original transfer has no support and only the body force remains.
  let s = sim.stride;
  if ((atomicLoad(&heads[i]) | atomicLoad(&heads[i-1u]) |
       atomicLoad(&heads[i-s.y]) | atomicLoad(&heads[i-s.z])) == 0u) {
    velocity[i] = vec4f(select(vec3f(0), sim.gravity * sim.dt, c > vec3u(1)), 0);
    return;
  }
  let x = collect(i);
  let y = collect(i + sim.volume);
  let z = collect(i + 2u * sim.volume);
  let mass = vec3f(x.x, y.x, z.x);
  if (sim.volumeRatio > 0.0) {
    // A wall truncates the normal basis function to half its support.
    // Mirror the missing half for density estimation only.
    faceMass[i] = vec4f(select(mass, 2.0 * mass, c == vec3u(1)), 0);
  }
  let v = vec3f(x.y, y.y, z.y) / max(mass, vec3f(1e-20));
  // The outside halo supplies high wall faces. Lower wall faces live in
  // the first interior cells. A static free-slip wall has no normal flux.
  velocity[i] = vec4f(select(vec3f(0), v + sim.gravity * sim.dt, c > vec3u(1)), 0);
}
`

