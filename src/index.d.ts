/// <reference types="@webgpu/types" />

export type Vec3 = readonly [number, number, number]
export type Affine = readonly [Vec3, Vec3, Vec3]

export interface Motion {
  velocity?: Vec3
  /** Rows of the velocity gradient in world coordinates, in inverse seconds. */
  affine?: Affine
  /** Clearance of the center from solid walls, in world units. */
  radius?: number
}

export interface Particle extends Motion {
  position: Vec3
}

export interface Box extends Motion {
  min: Vec3
  max: Vec3
  spacing: number
}

export const PARTICLE_STRIDE: 16
export function packParticles(markers: readonly Particle[]): Float32Array
export function boxParticleCount(box: Box): number
export function boxParticles(box: Box): Float32Array
export function concatParticles(...sets: Float32Array[]): Float32Array

export interface SimulationOptions {
  /** Integer cell counts, each at least two. */
  size: Vec3
  origin?: Vec3
  cellSize: number
  particles: Float32Array | Box
  gravity?: Vec3
  /** Rest volume per marker in world units cubed. Zero disables density correction (default). */
  particleVolume?: number
  /** Build the next substep's bins during advection. Use reset() for all external
   * position changes when enabled. Defaults to false for writable GPU buffers. */
  cacheBins?: boolean
  /** Red-black SOR sweeps per substep. Defaults to 100. */
  solverIterations?: number
}

export interface StepOptions {
  substeps?: number
  solverIterations?: number
}

export interface GridSnapshot {
  /** Lower MAC face velocities and a three-bit validity mask, four floats per cell. */
  velocity: Float32Array
  /** Pressure scaled by dt / (referenceDensity * cellSize). */
  pressure: Float32Array
  fluid: Uint8Array
  /** X, Y and Z strides in cells, including a one-cell halo. */
  stride: Vec3
}

export interface Simulation {
  readonly count: number
  readonly size: Vec3
  readonly origin: Vec3
  readonly max: Vec3
  readonly cellSize: number
  readonly particleBuffer: GPUBuffer
  /** Submit dt seconds of simulation to the device queue. Defaults to 1/60. */
  step(dt?: number, options?: StepOptions): void
  setGravity(gravity: Vec3): void
  /** Replace all markers in-place, preserving the particle count. */
  reset(particles: Float32Array | Box): void
  readParticles(): Promise<Float32Array>
  readGrid(): Promise<GridSnapshot>
  destroy(): void
}

export function createSimulation(device: GPUDevice, options: SimulationOptions): Promise<Simulation>

