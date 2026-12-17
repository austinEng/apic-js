# apic-js

A 3D free-surface liquid simulator for WebGPU. The library takes a `GPUDevice`, a uniform grid and equal-mass particles. It submits APIC transfers, pressure projection and advection to the GPU. A stable particle buffer lets a renderer consume the result directly.

The ES modules in `src/` have no runtime dependencies or DOM access. The browser viewer, orbit camera, calibration and dam-break preset live in `demo/`. TypeScript declarations are included.

## Run the demo

[Open the live dam break](https://austineng.github.io/apic-js/demo/) in a WebGPU browser. To run it locally, use

```sh
npm start
```

Open [the local viewer](http://127.0.0.1:8790/demo/) in a browser with WebGPU enabled. The server uses Node's standard library. Set `PORT` to change the port. For hosting elsewhere, serve `demo/` and `src/` together over HTTPS.

The viewer recreates the [WebGL dam break](https://austineng.github.io/WebGL-PIC-FLIP-Fluid/demo/). A block spanning `[-0.6, -0.4, -0.4]` to `[0, 0.4, 0.4]` drops into a 1.6 × 1 × 1 tank, rounded up to whole grid cells. Blue particles brighten with speed. Each displayed simulation step advances 1/60 second, so playback speed depends on the display and GPU.

- Drag to orbit, scroll or pinch to zoom, and double-click to reset the camera.
- Use the playback buttons to restart, pause, resume or advance one frame. With focus on the scene, press **R**, **Space** or **Right arrow**.
- **Density** changes resolution and restarts the scene. With density `d`, grid spacing is `2 / cbrt(d)` and particle spacing is `1 / cbrt(4d)`. The header shows the actual count.
- **Solver steps** sets the number of red-black pressure sweeps per simulation step. Changes apply on the next step.

Startup calibration begins at density 100,000 and searches tiers from 5,000 to 8,000,000 (up to 12,322,556 particles) for the highest meeting the 30 FPS target. Each probe warms up, then times up to eight opening frames including drawing and GPU completion. Only the opening frames are timed. Hardware buffer limits and allocation failures rule out tiers the GPU cannot hold. The visible run starts fresh. The selected resolution stays fixed until you change it. Later waves can run below 30 FPS as the particles spread out. The device may also miss the target at the minimum tier.

## Use the library

Import the source directly, or install the local directory with `npm install /path/to/apic-js` and import from `'apic-js'`.

```js
import { createSimulation } from './src/index.js'

const adapter = await navigator.gpu?.requestAdapter()
if (!adapter) throw new Error('WebGPU unavailable')
const device = await adapter.requestDevice()

const seed = {
  min: [0.1, 0.15, 0.1],
  max: [0.7, 0.9, 0.9],
  spacing: 0.0125
}

const sim = await createSimulation(device, {
  size: [64, 40, 40],
  cellSize: 0.025,
  particles: seed,
  cacheBins: true,
  particleVolume: seed.spacing ** 3,
  gravity: [0, -9.81, 0],
  solverIterations: 100
})

sim.step(1 / 60, { substeps: 2 })
// Render sim.count instances from sim.particleBuffer on the same device.
const state = await sim.readParticles() // optional snapshot for analysis
console.log(state.slice(0, 3))          // first marker's world position

sim.reset(seed)
sim.setGravity([1, -9.81, 0])
sim.step()
sim.destroy()
```

### Setup and stepping

`createSimulation(device, options)` returns a promise for a simulation. The caller owns the device. Simulations on one device share compute pipelines and have independent buffers and parameters.

| Option | Meaning |
| --- | --- |
| `size` | Cell counts `[nx, ny, nz]`. Each must be an integer of at least two. |
| `cellSize` | Positive edge length of a cubic cell, in world units. |
| `origin` | Lower corner, default `[0, 0, 0]`. The upper corner is `origin + size * cellSize`. |
| `particles` | A box descriptor or a nonempty packed `Float32Array` of markers within the domain. |
| `particleVolume` | Rest volume of one marker in world units cubed. Use `spacing ** 3` for a densely sampled cubic lattice. Defaults to zero, which disables density correction. |
| `cacheBins` | Build the next substep’s particle lists during advection. Defaults to `false` so direct position writes to `particleBuffer` take effect. When enabled, use `reset` for external position changes. |
| `gravity` | Constant acceleration, default `[0, -9.81, 0]`. |
| `solverIterations` | Full pressure sweeps per substep, default 100. Zero bypasses the pressure correction for diagnostics. |

- `step(dt = 1 / 60, { substeps = 1, solverIterations } = {})` submits one command buffer and returns immediately. Each substep advances `dt / substeps`. An iteration override lasts for that call. A zero-duration step performs transfers and projection with fixed positions.
- `setGravity([x, y, z])` changes acceleration for subsequent calls.
- `reset(particles)` uploads a new state with the same count. The next step reconstructs the grid. Create a new simulation to change grid dimensions or marker count.
- `readParticles()` and `readGrid()` return promises for CPU snapshots. They copy GPU data and wait for completion. Keep them out of the frame loop when rendering on the GPU.
- `destroy()` releases simulation buffers, including `particleBuffer`. It is safe to call twice.

### Initial conditions and buffer layout

Pass `{ min, max, spacing, velocity?, affine?, radius? }` directly to `particles` or `reset` to generate a regular lattice on the GPU. Only the three one-dimensional coordinate arrays and initial motion are uploaded. The lattice starts at `min` and excludes `max`. Use `boxParticleCount(box)` to size the buffer or `boxParticles(box)` to materialize the same data on the CPU.

`packParticles([{ position, velocity?, affine?, radius? }, ...])` accepts arbitrary markers. `concatParticles(...arrays)` combines packed regions. All markers have equal mass. Use consistent spacing across regions.

Velocity and affine gradients default to zero. Affine rows are spatial derivatives of each velocity component in world coordinates. For a rotating region, set the velocity of each marker to the local rigid-body velocity and its gradient to the corresponding skew-symmetric matrix. The radius controls wall clearance. It defaults to half the spacing for boxes and zero for individual markers. Use a positive clearance to keep markers off zero-flux faces.

`PARTICLE_STRIDE` is 16 floats, or 64 bytes. `sim.count` records remain in input order. The buffer supports `STORAGE`, `VERTEX`, `COPY_SRC` and `COPY_DST` usage.

| Float offsets | Values |
| --- | --- |
| 0–3 | `x, y, z, radius` |
| 4–7 | `∂vx/∂x, ∂vx/∂y, ∂vx/∂z, vx` |
| 8–11 | `∂vy/∂x, ∂vy/∂y, ∂vy/∂z, vy` |
| 12–15 | `∂vz/∂x, ∂vz/∂y, ∂vz/∂z, vz` |

The GPU uses a separate work order for spatial locality. After eight substeps and every eight thereafter, the transfer pass groups particle IDs by their X-face interpolation stencils. Nearby GPU threads can then reuse grid data. The solver updates bin membership every substep. With `cacheBins: true`, the advection pass inserts markers at their new positions, saving a separate read of every particle on the next substep. The demo enables this optimization. The index changes only the order of work. Neither the public buffer nor snapshots are permuted, and `reset` restarts the indexing schedule.

The [demo renderer](demo/renderer.js) binds this buffer directly for small scenes. At 350,000 particles and above, a [visibility pass](demo/visibility.js) records the closest particle center per screen tile. Each tile is small enough for a particle centered in it to cover it completely. A particle is skipped only if its entire footprint is covered by closer particles or lies outside the viewport. A GPU-generated draw count feeds an indirect draw. This leaves the simulation, marker order and particle diameter unchanged. Overlapping markers at equal depth can trade places in the draw order.

### Numerical method

The implementation follows the [affine particle-in-cell method](https://math.ucdavis.edu/~jteran/papers/JSSTS15.pdf) on a [staggered MAC grid](https://www.cs.ucr.edu/~shinar/papers/2019-mac-apic.pdf).

1. Each marker contributes a trilinearly weighted local velocity `v + C (x_face − x_particle)` on the three staggered face lattices. Integer atomics split each stencil bin into four lists. Four lanes accumulate and reduce their eight mass and momentum contributions in float32, then faces gather neighboring partial sums. Floating-point summation order can vary between runs.
2. The solver normalizes face momentum, applies gravity and enforces stationary free-slip walls. Cells containing markers are liquid. Air pressure is zero, and solid neighbors are removed from the pressure diagonal.
3. Red-black successive over-relaxation solves a weighted Poisson equation. Each color uses a separate dispatch for global synchronization. Both the pressure equation and the velocity correction use the same inverse face masses. This avoids giving a dense cluster the same velocity correction as a nearly empty face for a given pressure difference. An occupancy bitset lets each sweep skip air before loading the coefficients. The solver stores the six coefficients per liquid cell in binary16 and performs the solve in float32. It needs no optional WebGPU features. When `particleVolume` is set, the solver also estimates density from the six face masses and requests a small divergence to correct drift.
4. Four layers of extrapolation supply velocities near the free surface. Only faces touching liquid seed the extension. Each marker samples the projected field and its analytical trilinear derivatives at the start of the substep. Midpoint integration advances the position, respecting the wall clearance. Fast markers take up to eight shorter segments on this grid, targeting at most two cells of travel per segment. When a longer path leaves the liquid, the marker carries its last sampled velocity through the remaining flight. Only the path is subdivided. The solver applies gravity and transfers APIC velocity and gradients once per substep.

`readGrid()` describes the most recent substep's grid **before** particle advection. For zero-based cell `[x, y, z]` compute `i = x + 1 + (y + 1) * stride[1] + (z + 1) * stride[2]`. The extra cell on each side is a halo. `fluid[i]` is the occupancy flag. `pressure[i]` is the pressure impulse scaled by inverse density and cell width, `p * dt / (ρ h)`. The reference density `ρ` is one marker mass per `particleVolume`, or one per grid cell if no rest volume is set. `velocity[4*i + a]` is component `a` on the cell's lower face and `velocity[4*(i + stride[a]) + a]` is its upper face. The fourth float holds the three-bit validity mask for extrapolation.

### Accuracy and resource limits

The solver models one incompressible liquid in a rectangular tank. It uses a fixed number of pressure sweeps and a particle-based free surface. Some divergence, volume drift and energy dissipation are expected. Increase the sweep count for deep or high-resolution grids. Use additional `substeps` for extreme speeds or when the grid itself must change during a step. Each full substep repeats the transfers and pressure solve. The solver never reseeds particles.

To keep the pressure correction finite on barely sampled faces, the solver uses a minimum face mass of one quarter of a marker. It bounds the relative mass between 0.001 and 16,384 before taking the reciprocal. This regularization and the finite sweep count make the projection approximate. Individual spray particles can still move quickly near impacts.

Density correction is intended for well-sampled free-surface liquids with a known rest volume. The demo seeds about 32 markers per full cell. The correction tolerates 4% sampling variation, relaxes larger errors over roughly 0.25 seconds and caps the requested volume change at 6% per substep. Near air, only excess density is corrected so partly filled cells and spray can separate. This feedback can do work and does not enforce exact volume or energy conservation. Zero-duration projections omit the correction. The configured rest volume persists across `reset`.

For `N` particles and `V = (nx+2)(ny+2)(nz+2)` padded cells, persistent GPU storage is approximately `80N + 284V + 4 ceil(V/32)` bytes plus uniforms. This excludes the input array, staging copies and renderer. Setup checks buffer and dispatch limits. The largest individual buffers are `64N` and `192V` bytes. Request sufficient `maxStorageBufferBindingSize` and `maxBufferSize` when creating a device for large scenes. The [demo](demo/calibration.js) filters tiers against the adapter limits before requesting a device. At its maximum density the demo needs about 1.55 GiB for the solver and visible-instance buffer, plus screen-sized resources.

## Tests and benchmarking

Use Node 22.14 or later and a GPU supported by the native Dawn development dependency.

```sh
npm ci
npm test
npm run bench -- 100000 300000 600000 1000000
```

Tests compare GPU transfers, gradients and midpoint updates to a scalar reference, exercise rigid rotation, check pressure and energy on unevenly sampled cells, measure divergence and wall flux, and check symmetry, ceiling release, fast droplets, spatial indexing across resets, resting lattices, both signs of density error, dam-break volume, input validation, independent simulations and calibration. The native binding keeps polling after mapped readbacks. The test runner exits after the tests and GPU teardown hooks complete.

The benchmark warms up the device and reports the median of 12 batches of five steps, waiting for GPU completion at each boundary. Set `ITERATIONS` to vary the number of pressure sweeps. These timings include command submission and GPU simulation work. Use the viewer's frame counter to measure playback with rendering.

